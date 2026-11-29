"""Compare legacy mlx-vlm and MiniMLX/MLX-LM Gemma4 image/video routes.

Run on Apple Silicon with the Gemma4 checkpoint already downloaded:

    PYTHONPATH=python .venv/bin/python tools/compare_gemma4_vision_routes.py \
      ~/.minimlx/models/mlx-community--gemma-4-12B-it-4bit

Each provider runs in a fresh process so model patches, Metal allocations, and
provider state cannot leak between implementations. This checks correctness
and repeatability; it does not change the default route or claim a speedup.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any


_MARKER = "MINIMLX_GEMMA4_VISION_COMPARE="
_ACCELERATION_ENV = ("MINIMLX_MTP_DRAFT_MODEL", "MINIMLX_DFLASH_DRAFT_MODEL")


def _worker(model_dir: Path, route: str, repeat: int) -> int:
    for key in _ACCELERATION_ENV:
        os.environ.pop(key, None)

    from minimlx_runtime.adapters.gemma4_unified import Gemma4UnifiedAdapter
    from tools.legacy_vlm_adapter import MLXVLMAdapter
    from minimlx_runtime.registry import describe_model
    from minimlx_runtime.runtime import Runtime
    from minimlx_runtime.types import ContentPart, ExecutionPlan, Modality, VideoFrame
    from evaluate_vlm_correctness import _cases, _normalize, _request

    descriptor = describe_model(model_dir)
    if descriptor.model_type.lower() != "gemma4_unified":
        raise ValueError(
            "expected a Gemma4 unified checkpoint; found "
            f"{descriptor.model_type}/{descriptor.architecture}"
        )

    if route == "minimlx":
        plan = ExecutionPlan(
            phase="generation",
            task_adapter="gemma4-minimlx-vision",
            family_adapter="gemma4-minimlx-vision",
            backend_adapter="gemma4-mlx-lm-vision-runtime",
            baseline_provider="gemma4-mlx-lm-vision",
        )
        adapter = Gemma4UnifiedAdapter().load(descriptor, plan)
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
        + json.dumps({"kind": "route", "route": route, "provider": provider}),
        flush=True,
    )
    records: list[dict[str, Any]] = []
    failures: list[dict[str, Any]] = []
    try:
        # Reuse the project's deterministic image probes, excluding only the
        # text-only control (covered by the Gemma4 adapter unit test).
        for case in _cases():
            if case["name"] == "text_only_control":
                continue
            request = _request(case["messages"])
            messages = Runtime._multimodal_messages(request)
            images = [
                part
                for message in request.messages
                for part in message.content
                if part.modality is Modality.IMAGE
            ]
            outputs = []
            for index in range(repeat):
                prompt_ids, token_ids, text, prefill_ms, decode_ms = adapter.generate_multimodal(
                    messages,
                    images,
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
                    found = [value for value in case.get("needles", ()) if value in normalized]
                    passed = bool(found) if case.get("any_needles") else len(found) == len(case.get("needles", ()))
                record = {
                    "kind": "case",
                    "route": route,
                    "case": case["name"],
                    "repeat": index + 1,
                    "prompt_token_ids": list(prompt_ids),
                    "generated_token_ids": list(token_ids),
                    "text": text,
                    "normalized": normalized,
                    "passed": passed,
                    "prefill_ms": prefill_ms,
                    "decode_ms": decode_ms,
                }
                records.append(record)
                if not passed:
                    failures.append(record)
                print(_MARKER + json.dumps(record, ensure_ascii=False), flush=True)

            stable = len(set(outputs)) == 1
            record = {"kind": "stability", "route": route, "case": case["name"], "stable": stable}
            records.append(record)
            if not stable:
                failures.append(record)
            print(_MARKER + json.dumps(record, ensure_ascii=False), flush=True)

        stream_case = next(case for case in _cases() if case["name"] == "two_line_ocr")
        stream_request = _request(stream_case["messages"], stream=True)
        stream_images = [
            part
            for message in stream_request.messages
            for part in message.content
            if part.modality is Modality.IMAGE
        ]
        chunks = adapter.stream_multimodal(
            Runtime._multimodal_messages(stream_request),
            stream_images,
            max_tokens=48,
            prefill_step_size=2048,
            temperature=0.0,
            chat_template_kwargs={"enable_thinking": False},
        )
        stream_text = "".join(str(chunk.get("text", "")) for chunk in chunks)
        stream_record = {
            "kind": "stream",
            "route": route,
            "case": "two_line_ocr_stream",
            "text": stream_text,
            "passed": all(value in _normalize(stream_text) for value in stream_case["needles"]),
        }
        records.append(stream_record)
        if not stream_record["passed"]:
            failures.append(stream_record)
        print(_MARKER + json.dumps(stream_record, ensure_ascii=False), flush=True)

        from PIL import Image
        from tempfile import TemporaryDirectory

        with TemporaryDirectory(prefix="minimlx-gemma4-video-") as temp_dir:
            root = Path(temp_dir)
            red, blue = root / "red.png", root / "blue.png"
            Image.new("RGB", (128, 128), (255, 0, 0)).save(red)
            Image.new("RGB", (128, 128), (0, 0, 255)).save(blue)
            messages = [{"role": "user", "content": [
                {"type": "text", "text": "Briefly describe what changes in this clip."},
                {"type": "video"},
            ]}]
            video_parts = [ContentPart(
                Modality.VIDEO,
                frames=tuple(VideoFrame(t, uri=(red if i % 2 == 0 else blue).as_uri())
                             for i, t in enumerate((0.0, 0.5, 1.0, 1.5))),
            )]
            prompt_ids, token_ids, text, prefill_ms, decode_ms = adapter.generate_multimodal(
                messages, [], max_tokens=48, prefill_step_size=2048,
                temperature=0.0, video_parts=video_parts,
                chat_template_kwargs={"enable_thinking": False},
            )
            video_record = {
                "kind": "case", "route": route, "case": "timestamped_video",
                "prompt_token_ids": list(prompt_ids), "generated_token_ids": list(token_ids),
                "text": text, "passed": bool(_normalize(text)),
                "prefill_ms": prefill_ms, "decode_ms": decode_ms,
            }
            records.append(video_record)
            if not video_record["passed"]:
                failures.append(video_record)
            print(_MARKER + json.dumps(video_record, ensure_ascii=False), flush=True)

            chunks = adapter.stream_multimodal(
                messages, [], max_tokens=48, prefill_step_size=2048,
                temperature=0.0, video_parts=video_parts,
                chat_template_kwargs={"enable_thinking": False},
            )
            streamed = "".join(str(chunk.get("text", "")) for chunk in chunks)
            video_stream = {
                "kind": "stream", "route": route,
                "case": "timestamped_video_stream", "text": streamed,
                "passed": bool(_normalize(streamed)),
            }
            records.append(video_stream)
            if not video_stream["passed"]:
                failures.append(video_stream)
            print(_MARKER + json.dumps(video_stream, ensure_ascii=False), flush=True)
    finally:
        adapter.unload()

    summary = {"kind": "summary", "route": route, "failures": len(failures)}
    print(_MARKER + json.dumps(summary), flush=True)
    return 1 if failures else 0


def _run_route(script: Path, model_dir: Path, route: str, repeat: int):
    env = os.environ.copy()
    env["PYTHONPATH"] = os.pathsep.join(
        item for item in (
            str(script.parent.parent),
            str(script.parent.parent / "python"),
            env.get("PYTHONPATH", ""),
        ) if item
    )
    for key in _ACCELERATION_ENV:
        env.pop(key, None)
    completed = subprocess.run(
        [sys.executable, str(script), str(model_dir), "--worker-route", route, "--repeat", str(repeat)],
        env=env, text=True, capture_output=True,
    )
    for line in completed.stdout.splitlines():
        if line.startswith(_MARKER):
            print(line.removeprefix(_MARKER))
    if completed.stderr:
        print(completed.stderr, file=sys.stderr, end="")
    rows = [
        json.loads(line.removeprefix(_MARKER))
        for line in completed.stdout.splitlines()
        if line.startswith(_MARKER)
    ]
    # Preserve completed output even when a golden-answer probe fails. The
    # comparison still needs to report whether both routes behaved identically.
    if completed.returncode and not any(row.get("kind") == "summary" for row in rows):
        raise RuntimeError(f"{route} route failed with exit code {completed.returncode}")
    return rows


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model_dir", type=Path)
    parser.add_argument("--repeat", type=int, default=2)
    parser.add_argument("--worker-route", choices=("legacy", "minimlx"), help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.repeat < 1:
        parser.error("--repeat must be positive")
    model_dir = args.model_dir.expanduser().resolve()
    if not model_dir.is_dir():
        parser.error(f"model directory does not exist: {model_dir}")
    if args.worker_route:
        return _worker(model_dir, args.worker_route, args.repeat)
    script = Path(__file__).resolve()
    results = {route: _run_route(script, model_dir, route, args.repeat) for route in ("legacy", "minimlx")}
    by_route = {
        route: {(r.get("case"), r.get("repeat")): r for r in rows if r.get("kind") == "case"}
        for route, rows in results.items()
    }
    comparisons = []
    for key in sorted(set(by_route["legacy"]) & set(by_route["minimlx"])):
        old, new = by_route["legacy"][key], by_route["minimlx"][key]
        comparisons.append({
            "case": key[0], "repeat": key[1],
            "legacy_passed": old["passed"], "minimlx_passed": new["passed"],
            "prompt_token_ids_equal": old.get("prompt_token_ids") == new.get("prompt_token_ids"),
            "normalized_output_equal": old.get("normalized", _normalize_safe(old["text"]))
                == new.get("normalized", _normalize_safe(new["text"])),
            "generated_token_ids_equal": old.get("generated_token_ids") == new.get("generated_token_ids"),
            "legacy_prefill_ms": old["prefill_ms"], "minimlx_prefill_ms": new["prefill_ms"],
            "legacy_decode_ms": old["decode_ms"], "minimlx_decode_ms": new["decode_ms"],
        })
    stream_by_route = {
        route: {r.get("case"): r for r in rows if r.get("kind") == "stream"}
        for route, rows in results.items()
    }
    stream_comparisons = []
    for case in sorted(set(stream_by_route["legacy"]) & set(stream_by_route["minimlx"])):
        old, new = stream_by_route["legacy"][case], stream_by_route["minimlx"][case]
        stream_comparisons.append({
            "case": case,
            "legacy_passed": old["passed"],
            "minimlx_passed": new["passed"],
            "normalized_output_equal": _normalize_safe(old["text"]) == _normalize_safe(new["text"]),
        })
    print(json.dumps({
        "kind": "comparison", "model_dir": str(model_dir),
        "route_summaries": {
            route: next((row for row in rows if row.get("kind") == "summary"), None)
            for route, rows in results.items()
        },
        "generation_comparisons": comparisons, "stream_comparisons": stream_comparisons,
        "note": "Correctness misses are reported per route; exact token and normalized text parity are reported independently.",
    }, ensure_ascii=False, indent=2))
    return 0


def _normalize_safe(text: str) -> str:
    from evaluate_vlm_correctness import _normalize
    return _normalize(text)


if __name__ == "__main__":
    raise SystemExit(main())
