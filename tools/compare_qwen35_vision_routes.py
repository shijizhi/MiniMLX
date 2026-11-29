"""Compare legacy mlx-vlm and MiniMLX/MLX-LM Qwen3.5 image/video routes.

Run on Apple Silicon with the target checkpoint already downloaded:

    PYTHONPATH=python .venv/bin/python tools/compare_qwen35_vision_routes.py \
      ~/.minimlx/models/mlx-community--Qwen3.5-9B-4bit

Each route runs in a fresh process so model patches, Metal allocations, and
provider state cannot leak from one implementation into the other.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any


_MARKER = "MINIMLX_QWEN35_VISION_COMPARE="
_ACCELERATION_ENV = (
    "MINIMLX_MTP_DRAFT_MODEL",
    "MINIMLX_DFLASH_DRAFT_MODEL",
)


def _require_native_mlx_checkpoint(model_dir: Path) -> None:
    """Refuse model comparisons unless every local weight shard is MLX format."""
    shards = sorted(model_dir.glob("*.safetensors"))
    if not shards:
        raise ValueError(f"no local safetensors checkpoint shards found in {model_dir}")
    for shard in shards:
        with shard.open("rb") as stream:
            prefix = stream.read(8)
            if len(prefix) != 8:
                raise ValueError(f"invalid safetensors header in {shard.name}")
            header_size = int.from_bytes(prefix, "little")
            if header_size <= 0 or header_size > 128 * 1024 * 1024:
                raise ValueError(f"invalid safetensors header size in {shard.name}")
            header = json.loads(stream.read(header_size))
        checkpoint_format = (header.get("__metadata__") or {}).get("format")
        if checkpoint_format != "mlx":
            raise ValueError(
                f"{shard.name} has safetensors format={checkpoint_format!r}; "
                "this comparison requires native MLX weights (format='mlx')"
            )


def _worker(model_dir: Path, route: str, repeat: int, selected_case: str | None) -> int:
    # Select the implementations explicitly. A route environment flag no
    # longer switches the provider; acceleration drafts are excluded here.
    for key in _ACCELERATION_ENV:
        os.environ.pop(key, None)

    from tools.legacy_vlm_adapter import MLXVLMAdapter
    from minimlx_runtime.adapters.qwen35 import Qwen35Adapter
    from minimlx_runtime.registry import describe_model
    from minimlx_runtime.runtime import Runtime
    from minimlx_runtime.types import ContentPart, ExecutionPlan, Modality, VideoFrame
    from evaluate_vlm_correctness import _cases, _normalize, _request

    descriptor = describe_model(model_dir)
    family = f"{descriptor.model_type} {descriptor.architecture}".lower()
    if "qwen3_5" not in family and "qwen3.5" not in family:
        raise ValueError(
            "this comparison accepts Qwen3.5/Qwen3.8 checkpoints with the qwen3_5 architecture; found "
            f"{descriptor.model_type}/{descriptor.architecture}"
        )

    cases = [case for case in _cases() if case["name"] != "text_only_control"]
    if selected_case not in (None, "timestamped_video"):
        cases = [case for case in cases if case["name"] == selected_case]
        if not cases:
            known = ", ".join(case["name"] for case in _cases())
            raise ValueError(
                f"unknown comparison case {selected_case!r}; available: "
                f"{known}, timestamped_video"
            )
    elif selected_case == "timestamped_video":
        cases = []

    if route == "minimlx":
        plan = ExecutionPlan(
            phase="generation",
            task_adapter="qwen35-minimlx-vision",
            family_adapter="qwen35-minimlx-vision",
            backend_adapter="qwen35-minimlx-vision-runtime",
            baseline_provider="qwen35-mlx-lm",
            # Match the default resolver plan: the Qwen3.5 optimization
            # overlay owns the model-local projected vision feature cache.
            optimization_providers=("qwen35-performance-overlay",),
        )
        adapter = Qwen35Adapter().load(descriptor, plan)
        if not adapter._minimlx_vision_active:
            raise RuntimeError("requested MLX-LM route, but MiniMLX vision is inactive")
        provider = "minimlx-mlx-lm"
    else:
        plan = ExecutionPlan(
            phase="generation",
            task_adapter="mlx-vlm-generation",
            family_adapter="mlx-vlm-generation",
            backend_adapter="mlx-vlm-runtime",
        )
        adapter = MLXVLMAdapter().load(descriptor, plan)
        provider = "mlx-vlm"
    print(
        _MARKER
        + json.dumps(
            {"kind": "route", "route": route, "provider": provider},
            ensure_ascii=False,
        ),
        flush=True,
    )

    records: list[dict[str, Any]] = []
    failures: list[dict[str, Any]] = []
    try:
        for case in cases:
            request = _request(case["messages"])
            messages = Runtime._multimodal_messages(request)
            image_parts = [
                part
                for message in request.messages
                for part in message.content
                if part.modality is Modality.IMAGE
            ]
            outputs = []
            for index in range(repeat):
                prompt_ids, generated_ids, text, prefill_ms, decode_ms = adapter.generate_multimodal(
                    messages,
                    image_parts,
                    max_tokens=int(case.get("max_tokens", 48)),
                    prefill_step_size=2048,
                    temperature=0.0,
                    chat_template_kwargs={"enable_thinking": False},
                )
                normalized = _normalize(text)
                outputs.append(normalized)
                if "exact_normalized" in case:
                    passed = normalized == case["exact_normalized"]
                else:
                    found = [
                        expected
                        for expected in case.get("needles", ())
                        if expected in normalized
                    ]
                    passed = (
                        bool(found)
                        if case.get("any_needles")
                        else len(found) == len(case.get("needles", ()))
                    )
                record = {
                    "kind": "case",
                    "route": route,
                    "case": case["name"],
                    "repeat": index + 1,
                    "prompt_token_ids": list(prompt_ids),
                    "generated_token_ids": list(generated_ids),
                    "text": text,
                    "normalized": normalized,
                    "passed": passed,
                    "prefill_ms": prefill_ms,
                    "decode_ms": decode_ms,
                }
                if route == "minimlx":
                    record["vision_feature_cache"] = (
                        adapter.vision_feature_cache_metrics()
                    )
                records.append(record)
                if not passed:
                    failures.append(record)
                print(_MARKER + json.dumps(record, ensure_ascii=False), flush=True)

            if route == "minimlx" and case["name"] == "two_line_ocr" and repeat > 1:
                cache_metrics = adapter.vision_feature_cache_metrics()
                if (
                    cache_metrics["misses"] < 1
                    or cache_metrics["stores"] < 1
                    or cache_metrics["hits"] < repeat - 1
                ):
                    raise RuntimeError(
                        "Qwen3.5 MLX-LM vision cache did not record the expected "
                        f"miss/store/hits across repeated OCR requests: {cache_metrics}"
                    )
                cache_record = {
                    "kind": "vision_feature_cache",
                    "route": route,
                    "case": case["name"],
                    **cache_metrics,
                }
                records.append(cache_record)
                print(_MARKER + json.dumps(cache_record, ensure_ascii=False), flush=True)

            stable = len(set(outputs)) == 1
            stability = {
                "kind": "stability",
                "route": route,
                "case": case["name"],
                "stable": stable,
            }
            records.append(stability)
            print(_MARKER + json.dumps(stability, ensure_ascii=False), flush=True)
            if not stable:
                failures.append(stability)

        if selected_case in (None, "two_line_ocr"):
            stream_case = next(
                case for case in _cases() if case["name"] == "two_line_ocr"
            )
            stream_request = _request(stream_case["messages"], stream=True)
            stream_messages = Runtime._multimodal_messages(stream_request)
            stream_images = [
                part
                for message in stream_request.messages
                for part in message.content
                if part.modality is Modality.IMAGE
            ]
            chunks = adapter.stream_multimodal(
                stream_messages,
                stream_images,
                max_tokens=48,
                prefill_step_size=2048,
                temperature=0.0,
                chat_template_kwargs={"enable_thinking": False},
            )
            stream_text = "".join(str(chunk.get("text", "")) for chunk in chunks)
            stream_normalized = _normalize(stream_text)
            stream_passed = all(
                item in stream_normalized for item in stream_case["needles"]
            )
            stream_record = {
                "kind": "stream",
                "route": route,
                "case": "two_line_ocr_stream",
                "text": stream_text,
                "passed": stream_passed,
            }
            records.append(stream_record)
            print(_MARKER + json.dumps(stream_record, ensure_ascii=False), flush=True)
            if not stream_passed:
                failures.append(stream_record)

        from PIL import Image
        from tempfile import TemporaryDirectory

        if selected_case in (None, "timestamped_video"):
            with TemporaryDirectory(prefix="minimlx-qwen35-video-") as temp_dir:
                root = Path(temp_dir)
                red_path, blue_path = root / "red.png", root / "blue.png"
                Image.new("RGB", (128, 128), (255, 0, 0)).save(red_path)
                Image.new("RGB", (128, 128), (0, 0, 255)).save(blue_path)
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
                for index in range(repeat):
                    prompt_ids, token_ids, text, prefill_ms, decode_ms = adapter.generate_multimodal(
                        video_messages,
                        [],
                        max_tokens=48,
                        prefill_step_size=2048,
                        temperature=0.0,
                        video_parts=video_parts,
                        chat_template_kwargs={"enable_thinking": False},
                    )
                    normalized = _normalize(text)
                    record = {
                        "kind": "case",
                        "route": route,
                        "case": "timestamped_video",
                        "repeat": index + 1,
                        "prompt_token_ids": list(prompt_ids),
                        "generated_token_ids": list(token_ids),
                        "text": text,
                        "normalized": normalized,
                        "passed": bool(normalized),
                        "prefill_ms": prefill_ms,
                        "decode_ms": decode_ms,
                    }
                    records.append(record)
                    if not record["passed"]:
                        failures.append(record)
                    print(_MARKER + json.dumps(record, ensure_ascii=False), flush=True)

                video_chunks = adapter.stream_multimodal(
                    video_messages,
                    [],
                    max_tokens=48,
                    prefill_step_size=2048,
                    temperature=0.0,
                    video_parts=video_parts,
                    chat_template_kwargs={"enable_thinking": False},
                )
                video_stream_text = "".join(
                    str(chunk.get("text", "")) for chunk in video_chunks
                )
                video_stream_record = {
                    "kind": "stream",
                    "route": route,
                    "case": "timestamped_video_stream",
                    "text": video_stream_text,
                    "passed": bool(_normalize(video_stream_text)),
                }
                records.append(video_stream_record)
                print(_MARKER + json.dumps(video_stream_record, ensure_ascii=False), flush=True)
                if not video_stream_record["passed"]:
                    failures.append(video_stream_record)
    finally:
        adapter.unload()

    summary = {
        "kind": "summary",
        "route": route,
        "cases": len([item for item in records if item.get("kind") == "case"]),
        "failures": len(failures),
    }
    print(_MARKER + json.dumps(summary, ensure_ascii=False), flush=True)
    return 1 if failures else 0


def _run_route(
    script: Path, model_dir: Path, route: str, repeat: int, selected_case: str | None
) -> list[dict[str, Any]]:
    env = os.environ.copy()
    env["PYTHONPATH"] = os.pathsep.join(
        item
        for item in (
            str(script.parent.parent),
            str(script.parent.parent / "python"),
            env.get("PYTHONPATH", ""),
        )
        if item
    )
    for key in _ACCELERATION_ENV:
        env.pop(key, None)
    env.pop("MINIMLX_QWEN35_MINIMLX_VISION", None)
    command = [
        sys.executable,
        str(script),
        str(model_dir),
        "--worker-route",
        route,
        "--repeat",
        str(repeat),
    ]
    if selected_case:
        command.extend(("--case", selected_case))
    completed = subprocess.run(command, env=env, text=True, capture_output=True)
    for line in completed.stdout.splitlines():
        if line.startswith(_MARKER):
            print(line.removeprefix(_MARKER))
    if completed.stderr:
        print(completed.stderr, file=sys.stderr, end="")
    if completed.returncode:
        raise RuntimeError(f"{route} route failed with exit code {completed.returncode}")
    return [
        json.loads(line.removeprefix(_MARKER))
        for line in completed.stdout.splitlines()
        if line.startswith(_MARKER)
    ]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model_dir", type=Path)
    parser.add_argument("--repeat", type=int, default=2)
    parser.add_argument(
        "--case",
        help="run only one case (for example: timestamped_video or two_line_ocr)",
    )
    parser.add_argument("--worker-route", choices=("legacy", "minimlx"), help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.repeat < 1:
        parser.error("--repeat must be positive")
    model_dir = args.model_dir.expanduser().resolve()
    if not model_dir.is_dir():
        parser.error(f"model directory does not exist: {model_dir}")
    try:
        _require_native_mlx_checkpoint(model_dir)
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        parser.error(str(exc))
    if args.worker_route:
        return _worker(model_dir, args.worker_route, args.repeat, args.case)

    script = Path(__file__).resolve()
    results = {
        route: _run_route(script, model_dir, route, args.repeat, args.case)
        for route in ("legacy", "minimlx")
    }
    by_route = {
        route: {
            (record.get("case"), record.get("repeat")): record
            for record in records
            if record.get("kind") == "case"
        }
        for route, records in results.items()
    }
    comparisons = []
    keys = sorted(set(by_route["legacy"]) & set(by_route["minimlx"]))
    for key in keys:
        old = by_route["legacy"][key]
        new = by_route["minimlx"][key]
        comparisons.append(
            {
                "case": key[0],
                "repeat": key[1],
                "legacy_passed": old["passed"],
                "minimlx_passed": new["passed"],
                "normalized_output_equal": old["normalized"] == new["normalized"],
                "prompt_token_ids_equal": old.get("prompt_token_ids") == new.get("prompt_token_ids"),
                "generated_token_ids_equal": old.get("generated_token_ids") == new.get("generated_token_ids"),
                "legacy_prefill_ms": old["prefill_ms"],
                "minimlx_prefill_ms": new["prefill_ms"],
                "legacy_decode_ms": old["decode_ms"],
                "minimlx_decode_ms": new["decode_ms"],
            }
        )
    report = {
        "kind": "comparison",
        "model_dir": str(model_dir),
        "comparisons": comparisons,
        "output": "Each route must pass its correctness and stability checks; "
        "different valid wording is reported, not treated as a failure.",
    }
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
