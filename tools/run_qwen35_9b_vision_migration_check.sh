#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
PYTHON="${MINIMLX_PYTHON:-$ROOT/.venv/bin/python}"
MODEL_DIR="${1:-$HOME/.minimlx/models/mlx-community--Qwen3.5-9B-4bit}"
LOG_DIR="${MINIMLX_MIGRATION_LOG_DIR:-$ROOT/dist/migration-checks}"
STAMP="$(date '+%Y%m%d-%H%M%S')"
LOG_FILE="$LOG_DIR/qwen35-9b-vision-$STAMP.log"

if [[ "${1:-}" == "-h" || "${1:-}" == "--help" ]]; then
    cat <<'HELP'
Usage: tools/run_qwen35_9b_vision_migration_check.sh [MODEL_DIR]

Checks that MODEL_DIR is a native MLX Qwen3.5 checkpoint, verifies that MLX
can initialize on Apple Metal, then compares legacy mlx-vlm with the
MiniMLX/MLX-LM vision route on two repeated OCR requests and one streaming
request. Results are saved under dist/migration-checks/ by default.

Environment overrides:
  MINIMLX_PYTHON           Python executable (default: repo .venv/bin/python)
  MINIMLX_MIGRATION_LOG_DIR  Log directory (default: repo dist/migration-checks)
HELP
    exit 0
fi

if [[ ! -x "$PYTHON" ]]; then
    echo "Python environment not found: $PYTHON" >&2
    echo "Set MINIMLX_PYTHON to the project's Python 3.13 executable." >&2
    exit 2
fi
if [[ ! -d "$MODEL_DIR" ]]; then
    echo "Qwen3.5 MLX checkpoint not found: $MODEL_DIR" >&2
    exit 2
fi

mkdir -p "$LOG_DIR"
export PYTHONPATH="$ROOT/python${PYTHONPATH:+:$PYTHONPATH}"

"$PYTHON" - "$MODEL_DIR" <<'PY'
import importlib.util
import json
import pathlib
import sys

model_dir = pathlib.Path(sys.argv[1]).expanduser().resolve()
config_path = model_dir / "config.json"
if not config_path.is_file():
    raise SystemExit(f"Missing config.json: {config_path}")
config = json.loads(config_path.read_text(encoding="utf-8"))
model_type = str(config.get("model_type", "")).lower()
architectures = " ".join(config.get("architectures", ())).lower()
if model_type != "qwen3_5" and "qwen3_5" not in architectures:
    raise SystemExit(
        f"Expected a Qwen3.5 checkpoint; found model_type={model_type!r}, "
        f"architectures={architectures!r}"
    )

shards = sorted(model_dir.glob("*.safetensors"))
if not shards:
    raise SystemExit(f"No safetensors shards found in {model_dir}")
for shard in shards:
    with shard.open("rb") as stream:
        prefix = stream.read(8)
        if len(prefix) != 8:
            raise SystemExit(f"Invalid safetensors header: {shard}")
        header_size = int.from_bytes(prefix, "little")
        if not 0 < header_size <= 128 * 1024 * 1024:
            raise SystemExit(f"Invalid safetensors header length: {shard}")
        header = json.loads(stream.read(header_size))
    checkpoint_format = (header.get("__metadata__") or {}).get("format")
    if checkpoint_format != "mlx":
        raise SystemExit(
            f"{shard.name}: expected native MLX format, found {checkpoint_format!r}"
        )

if importlib.util.find_spec("mlx_vlm") is None:
    raise SystemExit(
        "The development environment needs mlx-vlm installed for the legacy "
        "comparison route. This is only a test reference; MiniMLX runtime does "
        "not require or package it."
    )

try:
    import mlx.core  # noqa: F401
except Exception as exc:
    raise SystemExit(
        "MLX could not initialize Apple Metal in this session; run this script "
        f"from an interactive Apple Silicon macOS terminal. Details: {exc}"
    ) from exc

print(f"Checkpoint: {model_dir}")
print(f"Architecture: {config.get('architectures', model_type)}")
print(f"Native MLX shards: {len(shards)}")
PY

echo "Running legacy vs MiniMLX vision route comparison (2 OCR passes + streaming)."
echo "Log file: $LOG_FILE"
"$PYTHON" "$ROOT/tools/compare_qwen35_vision_routes.py" \
    --case two_line_ocr \
    --repeat 2 \
    "$MODEL_DIR" | tee "$LOG_FILE"

echo "\nMigration check finished. Review the summary/failure records above."
