"""Compare Qwen2.5-VL legacy and MiniMLX/MLX-LM image routes on Apple Silicon.

Example:

    PYTHONPATH=python .venv/bin/python tools/compare_qwen25_vision_routes.py \
      ~/.minimlx/models/mlx-community--Qwen2.5-VL-7B-Instruct-4bit

Each route runs in its own process. The tool compares prompt token IDs,
greedy generated token IDs, streaming token IDs/text, output stability, and
basic timing for image, video, and mixed image/video requests.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path


_MARKER = "MINIMLX_QWEN25_VISION_COMPARE="
_ACCELERATION_ENV = (
    "MINIMLX_MTP_DRAFT_MODEL",
    "MINIMLX_DFLASH_DRAFT_MODEL",
    "MINIMLX_ENABLE_PREFIX_APC",
    "MINIMLX_ENABLE_VLM_APC",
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


def _worker(model_dir: Path, route: str, repeat: int, max_tokens: int) -> int:
    for name in _ACCELERATION_ENV:
        os.environ.pop(name, None)
    os.environ.pop("MINIMLX_RAW_COMPLETION", None)

    from minimlx_runtime.registry import describe_model
    from minimlx_runtime.types import ContentPart, ExecutionPlan, Modality, VideoFrame

    descriptor = describe_model(model_dir)
    if descriptor.model_type.lower() != "qwen2_5_vl":
        raise ValueError(
            "expected a Qwen2.5-VL checkpoint, found "
            f"{descriptor.model_type}/{descriptor.architecture}"
        )
    if route == "legacy":
        from tools.legacy_vlm_adapter import MLXVLMAdapter

        adapter_type = MLXVLMAdapter
        backend = "mlx-vlm-runtime"
    else:
        from minimlx_runtime.adapters.qwen25_vl import Qwen25VLAdapter

        adapter_type = Qwen25VLAdapter
        backend = "qwen25-mlx-lm-runtime"

    plan = ExecutionPlan(
        phase="generation",
        task_adapter=f"qwen25-{route}",
        family_adapter=f"qwen25-{route}",
        backend_adapter=backend,
    )
    adapter = adapter_type().load(descriptor, plan)
    print(_MARKER + json.dumps({"kind": "route", "route": route}), flush=True)
    try:
        with tempfile.TemporaryDirectory(prefix="minimlx-qwen25-vision-") as temp:
            red_path, blue_path = _make_images(Path(temp))
            video_frames = (
                VideoFrame(0.0, uri=red_path.as_uri()),
                VideoFrame(0.5, uri=blue_path.as_uri()),
                VideoFrame(1.0, uri=red_path.as_uri()),
                VideoFrame(1.5, uri=blue_path.as_uri()),
            )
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
            for case_name, prompt, paths in cases:
                messages = [
                    {
                        "role": "user",
                        "content": [{"type": "text", "text": prompt}]
                        + [{"type": "image"} for _ in paths],
                    }
                ]
                parts = [
                    ContentPart(Modality.IMAGE, uri=path.as_uri()) for path in paths
                ]
                for iteration in range(repeat):
                    result = adapter.generate_multimodal(
                        messages,
                        parts,
                        max_tokens=max_tokens,
                        prefill_step_size=128,
                        temperature=0.0,
                    )
                    record = {
                        "kind": "case",
                        "route": route,
                        "case": case_name,
                        "repeat": iteration + 1,
                        "prompt_token_ids": list(result[0]),
                        "generated_token_ids": list(result[1]),
                        "text": result[2],
                        "prefill_ms": result[3],
                        "decode_ms": result[4],
                    }
                    print(_MARKER + json.dumps(record, ensure_ascii=False), flush=True)

            video_messages = [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "Briefly describe what changes in this clip."},
                        {"type": "video"},
                    ],
                }
            ]
            video_parts = [ContentPart(Modality.VIDEO, frames=video_frames)]
            for iteration in range(repeat):
                result = adapter.generate_multimodal(
                    video_messages,
                    [],
                    max_tokens=max_tokens,
                    prefill_step_size=128,
                    temperature=0.0,
                    video_parts=video_parts,
                )
                record = {
                    "kind": "case",
                    "route": route,
                    "case": "timestamped-video",
                    "repeat": iteration + 1,
                    "prompt_token_ids": list(result[0]),
                    "generated_token_ids": list(result[1]),
                    "text": result[2],
                    "prefill_ms": result[3],
                    "decode_ms": result[4],
                }
                print(_MARKER + json.dumps(record, ensure_ascii=False), flush=True)

            mixed_messages = [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "Compare the image with this clip: "},
                        {"type": "image"},
                        {"type": "text", "text": " What changes? "},
                        {"type": "video"},
                    ],
                }
            ]
            mixed_parts = [ContentPart(Modality.IMAGE, uri=blue_path.as_uri())]
            for iteration in range(repeat):
                result = adapter.generate_multimodal(
                    mixed_messages,
                    mixed_parts,
                    max_tokens=max_tokens,
                    prefill_step_size=128,
                    temperature=0.0,
                    video_parts=video_parts,
                )
                record = {
                    "kind": "case",
                    "route": route,
                    "case": "mixed-image-video",
                    "repeat": iteration + 1,
                    "prompt_token_ids": list(result[0]),
                    "generated_token_ids": list(result[1]),
                    "text": result[2],
                    "prefill_ms": result[3],
                    "decode_ms": result[4],
                }
                print(_MARKER + json.dumps(record, ensure_ascii=False), flush=True)

            stream_messages = [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "Read the label in the image exactly."},
                        {"type": "image"},
                    ],
                }
            ]
            stream_parts = [ContentPart(Modality.IMAGE, uri=red_path.as_uri())]
            for iteration in range(repeat):
                chunks = adapter.stream_multimodal(
                    stream_messages,
                    stream_parts,
                    max_tokens=max_tokens,
                    prefill_step_size=128,
                    temperature=0.0,
                )
                token_ids: list[int] = []
                text_parts: list[str] = []
                for chunk in chunks:
                    token_ids.extend(int(token) for token in chunk.get("token_ids", ()))
                    text_parts.append(str(chunk.get("text", "")))
                record = {
                    "kind": "stream",
                    "route": route,
                    "case": "single-image-stream",
                    "repeat": iteration + 1,
                    "generated_token_ids": token_ids,
                    "text": "".join(text_parts),
                }
                print(_MARKER + json.dumps(record, ensure_ascii=False), flush=True)

            for iteration in range(repeat):
                chunks = adapter.stream_multimodal(
                    video_messages,
                    [],
                    max_tokens=max_tokens,
                    prefill_step_size=128,
                    temperature=0.0,
                    video_parts=video_parts,
                )
                token_ids = []
                text_parts = []
                for chunk in chunks:
                    token_ids.extend(int(token) for token in chunk.get("token_ids", ()))
                    text_parts.append(str(chunk.get("text", "")))
                record = {
                    "kind": "stream",
                    "route": route,
                    "case": "timestamped-video-stream",
                    "repeat": iteration + 1,
                    "generated_token_ids": token_ids,
                    "text": "".join(text_parts),
                }
                print(_MARKER + json.dumps(record, ensure_ascii=False), flush=True)
            for iteration in range(repeat):
                chunks = adapter.stream_multimodal(
                    mixed_messages,
                    mixed_parts,
                    max_tokens=max_tokens,
                    prefill_step_size=128,
                    temperature=0.0,
                    video_parts=video_parts,
                )
                token_ids = []
                text_parts = []
                for chunk in chunks:
                    token_ids.extend(int(token) for token in chunk.get("token_ids", ()))
                    text_parts.append(str(chunk.get("text", "")))
                record = {
                    "kind": "stream",
                    "route": route,
                    "case": "mixed-image-video-stream",
                    "repeat": iteration + 1,
                    "generated_token_ids": token_ids,
                    "text": "".join(text_parts),
                }
                print(_MARKER + json.dumps(record, ensure_ascii=False), flush=True)
    finally:
        adapter.unload()
    return 0


def _run_route(script: Path, model_dir: Path, route: str, repeat: int, max_tokens: int):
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
    command = [
        sys.executable,
        str(script),
        str(model_dir),
        "--worker-route",
        route,
        "--repeat",
        str(repeat),
        "--max-tokens",
        str(max_tokens),
    ]
    completed = subprocess.run(command, env=env, text=True, capture_output=True)
    if completed.stderr:
        print(completed.stderr, file=sys.stderr, end="")
    records = [
        json.loads(line.removeprefix(_MARKER))
        for line in completed.stdout.splitlines()
        if line.startswith(_MARKER)
    ]
    if completed.returncode:
        raise RuntimeError(f"{route} route failed with exit code {completed.returncode}")
    for record in records:
        if record.get("kind") in {"case", "stream"}:
            timing = (
                f" (prefill {record['prefill_ms']:.1f} ms, "
                f"decode {record['decode_ms']:.1f} ms)"
                if record.get("kind") == "case"
                else " (stream)"
            )
            print(
                f"{route} {record['case']} #{record['repeat']}: "
                f"{record['text']!r}{timing}"
            )
    return records


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model_dir", type=Path)
    parser.add_argument("--repeat", type=int, default=2)
    parser.add_argument("--max-tokens", type=int, default=24)
    parser.add_argument("--worker-route", choices=("legacy", "minimlx"), help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.repeat < 1 or args.max_tokens < 1:
        parser.error("--repeat and --max-tokens must be positive")
    model_dir = args.model_dir.expanduser().resolve()
    if not model_dir.is_dir():
        parser.error(f"model directory does not exist: {model_dir}")
    try:
        _require_native_mlx_checkpoint(model_dir)
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        parser.error(str(exc))
    if args.worker_route:
        return _worker(model_dir, args.worker_route, args.repeat, args.max_tokens)

    script = Path(__file__).resolve()
    records = {
        route: _run_route(script, model_dir, route, args.repeat, args.max_tokens)
        for route in ("legacy", "minimlx")
    }
    by_route = {
        route: {
            (record["case"], record["repeat"]): record
            for record in route_records
            if record.get("kind") in {"case", "stream"}
        }
        for route, route_records in records.items()
    }
    comparisons = []
    accepted_migration_cases = []
    for key in sorted(set(by_route["legacy"]) & set(by_route["minimlx"])):
        old, new = by_route["legacy"][key], by_route["minimlx"][key]
        is_stream = old.get("kind") == "stream"
        prompt_equal = (
            None if is_stream else old["prompt_token_ids"] == new["prompt_token_ids"]
        )
        tokens_equal = old["generated_token_ids"] == new["generated_token_ids"]
        text_equal = old["text"] == new["text"]
        mixed_media = key[0].startswith("mixed-image-video")
        legacy_stopped_empty = mixed_media and not old["text"].strip()
        minimlx_returned_output = bool(new["text"].strip())
        migration_case_passed = (
            (prompt_equal is None or prompt_equal)
            and (
                (tokens_equal and text_equal)
                or (legacy_stopped_empty and minimlx_returned_output)
            )
        )
        comparisons.append({
            "case": key[0],
            "repeat": key[1],
            "prompt_tokens_equal": prompt_equal,
            "generated_tokens_equal": tokens_equal,
            "text_equal": text_equal,
            "known_legacy_empty_output": legacy_stopped_empty,
            "minimlx_returned_output": minimlx_returned_output,
            "migration_case_passed": migration_case_passed,
        })
        if migration_case_passed and (not tokens_equal or not text_equal):
            accepted_migration_cases.append(key[0])
    complete = len(comparisons) == 7 * args.repeat
    passed = complete and all(item["migration_case_passed"] for item in comparisons)
    strict_parity = complete and all(
        (item["prompt_tokens_equal"] is None or item["prompt_tokens_equal"])
        and item["generated_tokens_equal"]
        and item["text_equal"]
        for item in comparisons
    )
    print(
        json.dumps(
            {
                "model_dir": str(model_dir),
                "comparisons": comparisons,
                "strict_parity": strict_parity,
                "known_legacy_behavior_divergences": sorted(set(accepted_migration_cases)),
                "passed": passed,
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
