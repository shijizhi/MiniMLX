"""Memory-based admission and residency selection for checkpoint MoE paging."""

from __future__ import annotations

import json
import logging
import re
import struct
from dataclasses import dataclass
from pathlib import Path
from typing import Callable


logger = logging.getLogger(__name__)
_PROJECTIONS = ("gate_proj", "up_proj", "down_proj")
_PER_EXPERT_PROJECTION = re.compile(
    r"^(?P<parent>.+)\.experts\.(?P<idx>\d+)\."
    r"(?P<proj>gate_proj|up_proj|down_proj)\.(?P<field>weight|scales|biases)$"
)


def _resolve_checkpoint_dir(model_path: str | Path) -> Path | None:
    path = Path(model_path).expanduser()
    if path.is_dir():
        return path
    try:
        from huggingface_hub import snapshot_download

        return Path(
            snapshot_download(
                str(model_path),
                allow_patterns=["*.safetensors"],
                local_files_only=True,
            )
        )
    except Exception:
        logger.debug("Cannot resolve %r to a local checkpoint", str(model_path), exc_info=True)
        return None


def _minimum_routed_experts(model_dir: Path) -> int:
    config_path = model_dir / "config.json"
    if not config_path.is_file():
        return 8
    config = json.loads(config_path.read_text())
    text = config.get("text_config", config)
    return max(
        8,
        *(
            int(text.get(key) or 0)
            for key in (
                "num_experts_per_tok",
                "num_experts_per_token",
                "n_activated_experts",
            )
        ),
    )


def _is_mtp_tensor(name: str) -> bool:
    return "mtp" in name.split(".")


def estimate_offload_admission_bytes(
    model_path: str | Path,
    full_size: int,
    resident_fraction: float = 0.25,
    *,
    mtp_resident: bool = False,
) -> int:
    """Estimate pager residency from safetensors headers without importing MLX.

    The estimate follows the same full-coverage rules as the runtime wrapper:
    only complete quantized gate/up/down projection sets count as pageable.
    Any unreadable or unsupported layout falls back to ``full_size`` so a
    failed estimate cannot make admission more permissive.
    """
    try:
        model_dir = _resolve_checkpoint_dir(model_path)
        if model_dir is None:
            return full_size
        minimum = _minimum_routed_experts(model_dir)
        stacked: dict[str, dict] = {}
        per_expert: dict[str, dict] = {}
        nvfp4: set[str] = set()
        shard_paths = list(model_dir.glob("*.safetensors"))
        shard_paths.extend((model_dir / "experts").glob("*.safetensors"))
        for shard in sorted(shard_paths):
            if shard.is_symlink() or not shard.is_file():
                continue
            with shard.open("rb") as stream:
                raw_size = stream.read(8)
                if len(raw_size) != 8:
                    return full_size
                header_len = struct.unpack("<Q", raw_size)[0]
                if header_len <= 0 or header_len > 128 * 1024 * 1024:
                    return full_size
                header = json.loads(stream.read(header_len))
            for name, spec in header.items():
                if name == "__metadata__":
                    continue
                if mtp_resident and _is_mtp_tensor(name):
                    continue
                b0, b1 = spec["data_offsets"]
                match = _PER_EXPERT_PROJECTION.fullmatch(name)
                if match:
                    bucket = per_expert.setdefault(
                        match["parent"], {"bytes": 0, "per_e": {}}
                    )
                    bucket["bytes"] += b1 - b0
                    bucket["per_e"].setdefault(int(match["idx"]), set()).add(
                        (match["proj"], match["field"])
                    )
                    continue
                shape = spec.get("shape", ())
                if name.endswith(".global_scale"):
                    nvfp4.add(name.rsplit(".", 2)[0])
                elif len(shape) == 3:
                    parts = name.rsplit(".", 2)
                    if len(parts) == 3 and parts[1] in _PROJECTIONS and parts[2] in (
                        "weight", "scales", "biases"
                    ):
                        bucket = stacked.setdefault(
                            parts[0], {"bytes": 0, "fields": set(), "e": set()}
                        )
                        bucket["bytes"] += b1 - b0
                        bucket["fields"].add((parts[1], parts[2]))
                        bucket["e"].add(int(shape[0]))

        required = {
            (projection, field)
            for projection in _PROJECTIONS
            for field in ("weight", "scales")
        }
        saved = 0.0
        for container, bucket in stacked.items():
            if not required <= bucket["fields"] or container in nvfp4:
                continue
            if len(bucket["e"]) != 1:
                continue
            experts = next(iter(bucket["e"]))
            if experts <= 0:
                continue
            capacity = min(experts, max(minimum, round(experts * resident_fraction)))
            saved += bucket["bytes"] * (1.0 - capacity / experts)
        for bucket in per_expert.values():
            per_e = bucket["per_e"]
            if not per_e or any(not required <= fields for fields in per_e.values()):
                continue
            experts = len(per_e)
            capacity = min(experts, max(minimum, round(experts * resident_fraction)))
            saved += bucket["bytes"] * (1.0 - capacity / experts)
        if saved <= 0:
            return full_size
        return full_size - int(saved)
    except Exception:
        logger.debug("Offload admission estimate failed", exc_info=True)
        return full_size


@dataclass(frozen=True)
class MoEOffloadDecision:
    use_offload: bool
    resident_fraction: float
    estimated_peak_bytes: int
    reason: str


def choose_resident_fraction(
    *,
    full_weight_bytes: int,
    draft_weight_bytes: int,
    safe_available_bytes: int | None,
    expert_cache_bytes: int,
    estimate_model_bytes: Callable[[float], int],
    peak_multiplier: float = 1.25,
    force_offload: bool = False,
) -> MoEOffloadDecision:
    """Keep the full model resident when safe; otherwise fit the MoE pager.

    ``estimate_model_bytes(fraction)`` must use the same layout and minimum
    routing residency as the pager itself. Expert cache capacity is treated as
    an upper bound above the minimum active-expert floor.
    """
    if full_weight_bytes <= 0 or min(draft_weight_bytes, expert_cache_bytes) < 0:
        raise ValueError("model weight size must be positive and other sizes non-negative")
    if peak_multiplier < 1.0:
        raise ValueError("peak multiplier must be at least 1")

    full_peak = int((full_weight_bytes + draft_weight_bytes) * peak_multiplier)
    if (
        not force_offload
        and safe_available_bytes is not None
        and full_peak <= safe_available_bytes
    ):
        return MoEOffloadDecision(
            False, 1.0, full_peak, "full model fits the safe memory budget"
        )
    if safe_available_bytes is None:
        raise MemoryError("available memory could not be verified for MoE paging")

    model_budget = safe_available_bytes // peak_multiplier - draft_weight_bytes
    minimum_model_bytes = int(estimate_model_bytes(0.0))
    cache_limited_bytes = minimum_model_bytes + expert_cache_bytes
    target_model_bytes = min(model_budget, cache_limited_bytes)
    if target_model_bytes < minimum_model_bytes:
        raise MemoryError(
            "the minimum resident MoE set plus the draft model exceeds the safe "
            "memory budget"
        )

    # Find the largest residency fraction that satisfies both the system
    # budget and the configured expert-cache ceiling.
    low, high = 0.0, 1.0
    for _ in range(18):
        fraction = (low + high) / 2.0
        estimate = int(estimate_model_bytes(fraction))
        if estimate <= target_model_bytes:
            low = fraction
        else:
            high = fraction

    projected_peak = int(
        (int(estimate_model_bytes(low)) + draft_weight_bytes) * peak_multiplier
    )
    return MoEOffloadDecision(
        True,
        low,
        projected_peak,
        "full model exceeds safe memory; expert residency is bounded",
    )
