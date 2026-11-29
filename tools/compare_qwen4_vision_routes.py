"""Compare Qwen4-Exp mlx-vlm and MLX-LM/MiniMLX routes on Apple Silicon.

Run with an already downloaded Qwen4-Exp MLX checkpoint:

    PYTHONPATH=python .venv/bin/python tools/compare_qwen4_vision_routes.py \
      ~/.minimlx/models/<qwen4-checkpoint>

Each route runs in a fresh process. The comparison covers single/two-image and
timestamped-video generation and streaming with greedy decoding. It does not
enable MTP or DFlash, so it isolates the target and vision route.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path


_MARKER = "MINIMLX_QWEN4_VISION_COMPARE="
_ACCELERATION_ENV = (
    "MINIMLX_MTP_DRAFT_MODEL",
    "MINIMLX_DFLASH_DRAFT_MODEL",
    "MINIMLX_DISABLE_EMBEDDED_MTP",
)


def _array_fingerprint(value):
    """Describe an evaluated array so fresh route processes can be compared."""
    import mlx.core as mx
    import numpy as np

    mx.eval(value)
    array = _to_numpy(value, mx, np)
    return {
        "shape": list(array.shape),
        "dtype": str(array.dtype),
        "sha256": hashlib.sha256(array.view(np.uint8)).hexdigest(),
    }


def _to_numpy(value, mx=None, np=None):
    if mx is None:
        import mlx.core as mx
    if np is None:
        import numpy as np
    mx.eval(value)
    try:
        return np.ascontiguousarray(np.asarray(value))
    except (TypeError, ValueError):
        return np.ascontiguousarray(np.asarray(value.astype(mx.float32)))


def _vision_stages(adapter, route, messages, image_parts):
    """Capture processor, vision tower, embedding, and MRoPE stage outputs."""
    import mlx.core as mx

    if route == "legacy":
        prompt, images, input_ids, pixels, attention_mask, extra = (
            adapter._prepare_request(messages, image_parts, None, None)
        )
        vision_model = adapter.model.vision_tower
        grid = extra["image_grid_thw"]
        tower_dtype = vision_model.patch_embed.proj.weight.dtype
        vision_result = vision_model(pixels.astype(tower_dtype), grid)
        features = vision_result[0] if isinstance(vision_result, tuple) else vision_result
        language_model = adapter.model.language_model
        base_embeddings = language_model.model.embed_tokens(input_ids)
        text_embedding_fingerprint = _array_fingerprint(base_embeddings)
        import numpy as np

        mask = mx.broadcast_to(input_ids[..., None] == int(adapter.model.config.image_token_id), base_embeddings.shape)
        positions = mx.array(np.where(np.asarray(mask).reshape(-1))[0], dtype=mx.uint32)
        flat_embeddings = mx.flatten(base_embeddings)
        flat_embeddings[positions] = mx.flatten(features)
        embeddings = mx.reshape(flat_embeddings, base_embeddings.shape)
        position_ids, rope_deltas = language_model.get_rope_index(
            input_ids,
            image_grid_thw=grid,
            attention_mask=attention_mask,
        )
        cache = language_model.make_cache()
        prefill_logits = None
        layer_outputs = []
        model_layers = language_model.model.layers
        attn_norm_weight = model_layers[0].attn_hyper_connection.hc_norm.weight
        original_layer_calls = {}
        layer_indices = {id(layer): index for index, layer in enumerate(model_layers)}
        component_outputs = []
        first_layer = model_layers[0]
        component_ids = {
            id(module): name
            for name in ("attn_hyper_connection", "linear_attn", "self_attn", "mlp_hyper_connection", "mlp")
            if (module := getattr(first_layer, name, None)) is not None
        }
        hyper = first_layer.attn_hyper_connection
        component_ids.update({
            id(module): name
            for name, module in (
                ("attn_norm", hyper.hc_norm),
                ("attn_down", hyper.input_mix_weight_down),
                ("attn_up", hyper.input_mix_weight_up),
                ("attn_inject", getattr(hyper, "block_inject_weight", None)),
            ) if module is not None
        })
        original_component_calls = {}
        selected_modules = [getattr(first_layer, name, None) for name in ("attn_hyper_connection", "linear_attn", "self_attn", "mlp_hyper_connection", "mlp")]
        selected_modules.extend((hyper.hc_norm, hyper.input_mix_weight_down, hyper.input_mix_weight_up, getattr(hyper, "block_inject_weight", None)))
        for module in selected_modules:
            if module is None:
                continue
            module_type = type(module)
            if module_type in original_component_calls:
                continue
            original = module_type.__call__
            original_component_calls[module_type] = original

            def capture_component(this, *args, _original=original, **kwargs):
                output = _original(this, *args, **kwargs)
                if id(this) in component_ids:
                    component_outputs.append((component_ids[id(this)], output))
                return output

            module_type.__call__ = capture_component
        for layer_index, layer in enumerate(model_layers):
            layer_type = type(layer)
            if layer_type not in original_layer_calls:
                original = layer_type.__call__
                original_layer_calls[layer_type] = original

                def capture_legacy(this, *args, _original=original, **kwargs):
                    output = _original(this, *args, **kwargs)
                    index = layer_indices[id(this)]
                    if index < 3:
                        layer_outputs.append((index, output))
                    return output

                layer_type.__call__ = capture_legacy
        try:
            for start in range(0, input_ids.shape[1], 128):
                stop = min(start + 128, input_ids.shape[1])
                target_output = language_model(
                    input_ids[:, start:stop],
                    inputs_embeds=embeddings[:, start:stop],
                    cache=cache,
                    position_ids=position_ids[..., start:stop],
                    rope_deltas=rope_deltas,
                )
                prefill_logits = target_output.logits[:, -1, :]
        finally:
            for layer_type, original in original_layer_calls.items():
                layer_type.__call__ = original
            for module_type, original in original_component_calls.items():
                module_type.__call__ = original
    else:
        backend = adapter._vision_backend
        prompt, images, prepared, _ = backend._multimodal_context(
            messages, image_parts, video_parts=None
        )
        input_ids, pixels = prepared.input_ids, prepared.pixel_values
        grid = prepared.extra["image_grid_thw"]
        vision_model = backend._load_vision_tower(
            adapter.descriptor.model_dir,
            json.loads((Path(adapter.descriptor.model_dir) / "config.json").read_text())["vision_config"],
        )
        object.__setattr__(backend, "_minimlx_vision_tower", vision_model)
        tower_dtype = vision_model.patch_embed.proj.weight.dtype
        vision_result = vision_model(pixels.astype(tower_dtype), grid)
        features = vision_result[0] if isinstance(vision_result, tuple) else vision_result
        text_embeddings = adapter.model.model.embed_tokens(input_ids)
        text_embedding_fingerprint = _array_fingerprint(text_embeddings)
        input_ids, embeddings, position_ids, rope_deltas = (
            backend.prepare_mlx_image_embeddings(prepared, images)
        )
        cache = adapter.model.make_cache()
        prefill_logits = None
        layer_outputs = []
        model_layers = adapter.model.model.upstream.layers
        attn_norm_weight = model_layers[0].attn_hyper_connection.hc_norm.weight
        original_layer_calls = {}
        layer_indices = {id(layer): index for index, layer in enumerate(model_layers)}
        component_outputs = []
        first_layer = model_layers[0]
        component_ids = {
            id(module): name
            for name in ("attn_hyper_connection", "linear_attn", "self_attn", "mlp_hyper_connection", "mlp")
            if (module := getattr(first_layer, name, None)) is not None
        }
        hyper = first_layer.attn_hyper_connection
        component_ids.update({
            id(module): name
            for name, module in (
                ("attn_norm", hyper.hc_norm),
                ("attn_down", hyper.input_mix_weight_down),
                ("attn_up", hyper.input_mix_weight_up),
                ("attn_inject", getattr(hyper, "block_inject_weight", None)),
            ) if module is not None
        })
        original_component_calls = {}
        selected_modules = [getattr(first_layer, name, None) for name in ("attn_hyper_connection", "linear_attn", "self_attn", "mlp_hyper_connection", "mlp")]
        selected_modules.extend((hyper.hc_norm, hyper.input_mix_weight_down, hyper.input_mix_weight_up, getattr(hyper, "block_inject_weight", None)))
        for module in selected_modules:
            if module is None:
                continue
            module_type = type(module)
            if module_type in original_component_calls:
                continue
            original = module_type.__call__
            original_component_calls[module_type] = original

            def capture_component(this, *args, _original=original, **kwargs):
                output = _original(this, *args, **kwargs)
                if id(this) in component_ids:
                    component_outputs.append((component_ids[id(this)], output))
                return output

            module_type.__call__ = capture_component
        for layer_index, layer in enumerate(model_layers):
            layer_type = type(layer)
            if layer_type not in original_layer_calls:
                original = layer_type.__call__
                original_layer_calls[layer_type] = original

                def capture_mlx_lm(this, *args, _original=original, **kwargs):
                    output = _original(this, *args, **kwargs)
                    index = layer_indices[id(this)]
                    if index < 3:
                        layer_outputs.append((index, output))
                    return output

                layer_type.__call__ = capture_mlx_lm
        try:
            for start in range(0, input_ids.shape[1], 128):
                stop = min(start + 128, input_ids.shape[1])
                logits = adapter.model(
                    input_ids[:, start:stop],
                    cache,
                    embeddings[:, start:stop],
                )
                prefill_logits = logits[:, -1, :]
        finally:
            for layer_type, original in original_layer_calls.items():
                layer_type.__call__ = original
            for module_type, original in original_component_calls.items():
                module_type.__call__ = original

    mx.eval(
        input_ids, pixels, grid, features, embeddings, position_ids,
        rope_deltas, prefill_logits,
        *(output for _, output in layer_outputs),
        *(value for _, output in component_outputs for value in (output if isinstance(output, tuple) else (output,))),
    )
    return {
        "prompt": prompt,
        "input_ids": _array_fingerprint(input_ids),
        "pixel_values": _array_fingerprint(pixels),
        "image_grid_thw": _array_fingerprint(grid),
        "vision_features": _array_fingerprint(features),
        "text_embeddings": text_embedding_fingerprint,
        "input_embeddings": _array_fingerprint(embeddings),
        "position_ids": _array_fingerprint(position_ids),
        "rope_deltas": _array_fingerprint(rope_deltas),
        "prefill_logits": _array_fingerprint(prefill_logits),
        "layer_outputs": [
            {"layer": index, "fingerprint": _array_fingerprint(output)}
            for index, output in layer_outputs
        ],
        "component_outputs": [
            {"component": name,
             "fingerprints": [_array_fingerprint(value) for value in (output if isinstance(output, tuple) else (output,))]}
            for name, output in component_outputs
        ],
        "attn_norm_weight": _array_fingerprint(attn_norm_weight),
        "_arrays": {
            "input_ids": input_ids,
            "pixel_values": pixels,
            "image_grid_thw": grid,
            "vision_features": features,
            "text_embeddings": (
                base_embeddings if route == "legacy" else text_embeddings
            ),
            "input_embeddings": embeddings,
            "position_ids": position_ids,
            "rope_deltas": rope_deltas,
            "prefill_logits": prefill_logits,
            "attn_norm_weight": attn_norm_weight,
            **{f"layer_{index:03d}": output for index, output in layer_outputs},
            **{f"component_{name}_{part:02d}": value
               for name, output in component_outputs
               for part, value in enumerate(output if isinstance(output, tuple) else (output,))},
        },
    }


def _save_stage_arrays(stage_record, route_dir: Path):
    import mlx.core as mx
    import numpy as np

    arrays = stage_record.pop("_arrays")
    route_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        route_dir / "stages.npz",
        **{name: _to_numpy(value, mx, np) for name, value in arrays.items()},
    )


def _numeric_comparison(old, new):
    import numpy as np

    if old.shape != new.shape:
        return {"shape_equal": False, "legacy_shape": list(old.shape), "minimlx_shape": list(new.shape)}
    left, right = old.astype(np.float64), new.astype(np.float64)
    difference = np.abs(left - right)
    left_norm = float(np.linalg.norm(left.ravel()))
    right_norm = float(np.linalg.norm(right.ravel()))
    denominator = left_norm * right_norm
    return {
        "shape_equal": True,
        "exact_equal": bool(np.array_equal(old, new)),
        "max_abs_diff": float(difference.max(initial=0.0)),
        "mean_abs_diff": float(difference.mean()) if difference.size else 0.0,
        "cosine_similarity": (
            float(np.sum(left * right) / denominator) if denominator else None
        ),
    }


def _make_images(directory: Path) -> tuple[Path, Path]:
    from PIL import Image, ImageDraw

    red_path, blue_path = directory / "red-square.png", directory / "blue-circle.png"
    red = Image.new("RGB", (224, 224), "white")
    ImageDraw.Draw(red).rectangle((24, 24, 112, 112), fill="red")
    red.save(red_path)
    blue = Image.new("RGB", (336, 224), "white")
    ImageDraw.Draw(blue).ellipse((90, 35, 220, 165), fill="blue")
    blue.save(blue_path)
    return red_path, blue_path


def _worker(model_dir: Path, route: str, repeat: int, max_tokens: int,
            diagnose_stages: bool = False, diagnose_dir: Path | None = None) -> int:
    for name in _ACCELERATION_ENV:
        os.environ.pop(name, None)
    # Qwen4 resolves an embedded MTP head by default unless explicitly
    # disabled; this comparator isolates the target+vision routes only.
    os.environ["MINIMLX_DISABLE_EMBEDDED_MTP"] = "1"
    os.environ.pop("MINIMLX_RAW_COMPLETION", None)

    from minimlx_runtime.registry import describe_model
    from minimlx_runtime.types import ContentPart, ExecutionPlan, Modality, VideoFrame

    descriptor = describe_model(model_dir)
    if descriptor.model_type.lower() != "qwen4_exp" or not descriptor.metadata.get("has_vision"):
        raise ValueError(
            "expected a vision-capable Qwen4-Exp checkpoint, found "
            f"{descriptor.model_type}/{descriptor.architecture}"
        )
    if route == "legacy":
        from tools.legacy_vlm_adapter import MLXVLMAdapter

        adapter_type, backend = MLXVLMAdapter, "mlx-vlm-runtime"
    else:
        from minimlx_runtime.adapters.qwen4_vl import Qwen4VLAdapter

        adapter_type, backend = Qwen4VLAdapter, "qwen4-mlx-lm-vision-runtime"

    plan = ExecutionPlan(
        phase="generation",
        task_adapter=f"qwen4-{route}",
        family_adapter=f"qwen4-{route}",
        backend_adapter=backend,
    )
    adapter = adapter_type().load(descriptor, plan)
    print(_MARKER + json.dumps({"kind": "route", "route": route}), flush=True)
    try:
        with tempfile.TemporaryDirectory(prefix="minimlx-qwen4-vision-") as temp:
            red_path, blue_path = _make_images(Path(temp))
            cases = (
                (
                    "single-image",
                    "Describe the image in one short sentence.",
                    (red_path,),
                ),
                (
                    "two-images",
                    "Describe both images in order, briefly.",
                    (red_path, blue_path),
                ),
            )
            if diagnose_stages:
                case_name, prompt, paths = cases[0]
                messages = [{
                    "role": "user",
                    "content": [{"type": "text", "text": prompt}, {"type": "image"}],
                }]
                image_parts = [ContentPart(Modality.IMAGE, uri=paths[0].as_uri())]
                stages = _vision_stages(adapter, route, messages, image_parts)
                stage_array_path = None
                if diagnose_dir is not None:
                    _save_stage_arrays(stages, diagnose_dir / route)
                    stage_array_path = str(diagnose_dir / route / "stages.npz")
                print(_MARKER + json.dumps({
                    "kind": "stages", "route": route, "case": case_name,
                    "stages": stages, "array_path": stage_array_path,
                }, ensure_ascii=False), flush=True)
                return 0
            for case_name, prompt, paths in cases:
                messages = [{
                    "role": "user",
                    "content": [{"type": "text", "text": prompt}]
                    + [{"type": "image"} for _ in paths],
                }]
                parts = [ContentPart(Modality.IMAGE, uri=path.as_uri()) for path in paths]
                for iteration in range(repeat):
                    result = adapter.generate_multimodal(
                        messages, parts, max_tokens=max_tokens,
                        prefill_step_size=128, temperature=0.0,
                    )
                    print(_MARKER + json.dumps({
                        "kind": "case", "route": route, "case": case_name,
                        "repeat": iteration + 1,
                        "prompt_token_ids": list(result[0]),
                        "generated_token_ids": list(result[1]), "text": result[2],
                        "prefill_ms": result[3], "decode_ms": result[4],
                    }, ensure_ascii=False), flush=True)

            video_messages = [{
                "role": "user",
                "content": [
                    {"type": "text", "text": "Briefly describe what changes in this clip."},
                    {"type": "video"},
                ],
            }]
            video_parts = [ContentPart(
                Modality.VIDEO,
                frames=(
                    VideoFrame(0.0, uri=red_path.as_uri()),
                    VideoFrame(0.5, uri=blue_path.as_uri()),
                    VideoFrame(1.0, uri=red_path.as_uri()),
                    VideoFrame(1.5, uri=blue_path.as_uri()),
                ),
            )]
            for iteration in range(repeat):
                result = adapter.generate_multimodal(
                    video_messages, [], max_tokens=max_tokens,
                    prefill_step_size=128, temperature=0.0,
                    video_parts=video_parts,
                )
                print(_MARKER + json.dumps({
                    "kind": "case", "route": route, "case": "timestamped-video",
                    "repeat": iteration + 1,
                    "prompt_token_ids": list(result[0]),
                    "generated_token_ids": list(result[1]), "text": result[2],
                    "prefill_ms": result[3], "decode_ms": result[4],
                }, ensure_ascii=False), flush=True)

            for case_name, messages, parts, videos in (
                (
                    "single-image-stream",
                    [{"role": "user", "content": [
                        {"type": "text", "text": "Describe the image briefly."},
                        {"type": "image"},
                    ]}],
                    [ContentPart(Modality.IMAGE, uri=red_path.as_uri())],
                    None,
                ),
                ("timestamped-video-stream", video_messages, [], video_parts),
            ):
                for iteration in range(repeat):
                    chunks = adapter.stream_multimodal(
                        messages, parts, max_tokens=max_tokens,
                        prefill_step_size=128, temperature=0.0,
                        video_parts=videos,
                    )
                    token_ids, text = [], []
                    for chunk in chunks:
                        token_ids.extend(int(token) for token in chunk.get("token_ids", ()))
                        text.append(str(chunk.get("text", "")))
                    print(_MARKER + json.dumps({
                        "kind": "stream", "route": route, "case": case_name,
                        "repeat": iteration + 1,
                        "generated_token_ids": token_ids, "text": "".join(text),
                    }, ensure_ascii=False), flush=True)
    finally:
        adapter.unload()
    return 0


def _run_route(script: Path, model_dir: Path, route: str, repeat: int, max_tokens: int,
               diagnose_stages: bool = False, diagnose_dir: Path | None = None):
    env = os.environ.copy()
    env["PYTHONPATH"] = os.pathsep.join(filter(None, (
        str(script.parent.parent),
        str(script.parent.parent / "python"),
        env.get("PYTHONPATH", ""),
    )))
    for name in _ACCELERATION_ENV:
        env.pop(name, None)
    command = [
        sys.executable, str(script), str(model_dir), "--worker-route", route,
        "--repeat", str(repeat), "--max-tokens", str(max_tokens),
    ]
    if diagnose_stages:
        command.append("--diagnose-stages")
    if diagnose_dir is not None:
        command.extend(("--diagnose-dir", str(diagnose_dir)))
    completed = subprocess.run(command, env=env, text=True, capture_output=True)
    if completed.stderr:
        print(completed.stderr, file=sys.stderr, end="")
    records = [
        json.loads(line.removeprefix(_MARKER))
        for line in completed.stdout.splitlines() if line.startswith(_MARKER)
    ]
    if completed.returncode:
        raise RuntimeError(f"{route} route failed with exit code {completed.returncode}")
    return records


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model_dir", type=Path)
    parser.add_argument("--repeat", type=int, default=2)
    parser.add_argument("--max-tokens", type=int, default=24)
    parser.add_argument(
        "--diagnose-stages", action="store_true",
        help="compare one image through processor, vision tower, embeddings, and MRoPE",
    )
    parser.add_argument("--diagnose-dir", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--worker-route", choices=("legacy", "minimlx"), help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.repeat < 1 or args.max_tokens < 1:
        parser.error("--repeat and --max-tokens must be positive")
    model_dir = args.model_dir.expanduser().resolve()
    if not model_dir.is_dir():
        parser.error(f"model directory does not exist: {model_dir}")
    if args.worker_route:
        return _worker(
            model_dir, args.worker_route, args.repeat, args.max_tokens,
            diagnose_stages=args.diagnose_stages,
            diagnose_dir=args.diagnose_dir,
        )

    script = Path(__file__).resolve()
    if args.diagnose_stages:
        import numpy as np

        with tempfile.TemporaryDirectory(prefix="minimlx-qwen4-stages-") as temp:
            diagnose_dir = Path(temp)
            records = {
                route: _run_route(
                    script, model_dir, route, args.repeat, args.max_tokens,
                    diagnose_stages=True, diagnose_dir=diagnose_dir,
                )
                for route in ("legacy", "minimlx")
            }
            by_route = {
                route: next(item for item in items if item.get("kind") == "stages")
                for route, items in records.items()
            }
            old = by_route["legacy"]["stages"]
            new = by_route["minimlx"]["stages"]
            stage_names = (
                "input_ids", "pixel_values", "image_grid_thw", "vision_features",
                "text_embeddings", "input_embeddings", "position_ids", "rope_deltas",
                "prefill_logits",
            )
            old_arrays = np.load(by_route["legacy"]["array_path"])
            new_arrays = np.load(by_route["minimlx"]["array_path"])
            legacy_norm_weight = old_arrays["attn_norm_weight"].astype(np.float32)
            mlx_norm_weight = new_arrays["attn_norm_weight"].astype(np.float32)
            comparisons = []
            for name in stage_names:
                comparison = {
                    "stage": name,
                    "equal": old[name] == new[name],
                    "legacy": old[name],
                    "minimlx": new[name],
                }
                if old[name]["shape"] == new[name]["shape"]:
                    comparison["numeric_difference"] = _numeric_comparison(
                        old_arrays[name], new_arrays[name]
                    )
                comparisons.append(comparison)
            layer_count = min(len(old["layer_outputs"]), len(new["layer_outputs"]))
            layer_comparisons = []
            for layer_index in range(layer_count):
                name = f"layer_{layer_index:03d}"
                layer_comparisons.append({
                    "layer": layer_index,
                    "legacy": old["layer_outputs"][layer_index]["fingerprint"],
                    "minimlx": new["layer_outputs"][layer_index]["fingerprint"],
                    "numeric_difference": _numeric_comparison(
                        old_arrays[name], new_arrays[name]
                    ),
                })
            old_components = {item["component"]: item for item in old["component_outputs"]}
            new_components = {item["component"]: item for item in new["component_outputs"]}
            component_comparisons = []
            for name in old_components.keys() & new_components.keys():
                old_parts = old_components[name]["fingerprints"]
                new_parts = new_components[name]["fingerprints"]
                for part_index, (old_part, new_part) in enumerate(zip(old_parts, new_parts)):
                    array_name = f"component_{name}_{part_index:02d}"
                    component_comparisons.append({
                        "component": name,
                        "part": part_index,
                        "legacy": old_part,
                        "minimlx": new_part,
                        "numeric_difference": _numeric_comparison(
                            old_arrays[array_name], new_arrays[array_name]
                        ),
                    })
            output = {
                "model_dir": str(model_dir),
                "prompt_equal": old["prompt"] == new["prompt"],
                "legacy_prompt": old["prompt"],
                "minimlx_prompt": new["prompt"],
                "comparisons": comparisons,
                "layer_comparisons": layer_comparisons,
                "component_comparisons": component_comparisons,
                "attn_norm_weight_raw_diff": _numeric_comparison(
                    legacy_norm_weight, mlx_norm_weight
                ),
                "attn_norm_weight_folded_diff": _numeric_comparison(
                    legacy_norm_weight + 1.0, mlx_norm_weight
                ),
                "first_divergent_component": next(
                    (item["component"] for item in component_comparisons
                     if item["legacy"] != item["minimlx"]), None
                ),
                "first_divergent_layer": next(
                    (item["layer"] for item in layer_comparisons
                     if item["legacy"] != item["minimlx"]), None
                ),
                "first_divergence": next(
                    (item["stage"] for item in comparisons if not item["equal"]), None
                ),
            }
            print(json.dumps(output, ensure_ascii=False, indent=2))
            return 0 if all(item["equal"] for item in comparisons) and old["prompt"] == new["prompt"] else 1
    records = {
        route: _run_route(script, model_dir, route, args.repeat, args.max_tokens)
        for route in ("legacy", "minimlx")
    }
    indexed = {
        route: {
            (item["kind"], item["case"], item["repeat"]): item
            for item in route_records if item.get("kind") in {"case", "stream"}
        }
        for route, route_records in records.items()
    }
    comparisons = []
    for key in sorted(set(indexed["legacy"]) & set(indexed["minimlx"])):
        old, new = indexed["legacy"][key], indexed["minimlx"][key]
        comparisons.append({
            "kind": key[0], "case": key[1], "repeat": key[2],
            "prompt_tokens_equal": (
                None if key[0] == "stream"
                else old["prompt_token_ids"] == new["prompt_token_ids"]
            ),
            "generated_tokens_equal": old["generated_token_ids"] == new["generated_token_ids"],
            "text_equal": old["text"] == new["text"],
        })
    expected = 5 * args.repeat
    passed = len(comparisons) == expected and all(
        (item["prompt_tokens_equal"] is None or item["prompt_tokens_equal"])
        and item["generated_tokens_equal"] and item["text_equal"]
        for item in comparisons
    )
    print(json.dumps({"model_dir": str(model_dir), "comparisons": comparisons,
                      "passed": passed}, ensure_ascii=False, indent=2))
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
