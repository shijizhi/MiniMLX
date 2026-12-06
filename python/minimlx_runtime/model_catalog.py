"""Declarative family names routed through MLX-LM's standard text path."""

from importlib import metadata
from pathlib import PurePosixPath

# This is a family catalog, not a list of checkpoint IDs. Adding another
# checkpoint from one of these families does not require a new adapter.
# Qwen3.5/Qwen3.8 may share an upstream config architecture. Both retain a
# generic baseline entry; version-specific providers may overlay it separately.
STANDARD_MLX_LM_TEXT_FAMILIES = (
    "apertus",
    "cohere",
    "cohere2",
    "deepseek",
    "deepseek_v2",
    "deepseek_v3",
    "deepseek_v32",
    "deepseek_v41",
    "deepseek_v41_text",
    "exaone",
    "exaone4",
    "gemma",
    "gemma2",
    "gemma3_text",
    "gemma4_text",
    "glm",
    "glm4",
    "glm4_moe",
    "gpt2",
    "gpt_bigcode",
    "gpt_neox",
    "gpt_oss",
    "granite",
    "granitemoe",
    "helium",
    "internlm2",
    "internlm3",
    "inkling2_loop",
    "llama",
    "llama4_text",
    "mamba",
    "mamba2",
    "minicpm3",
    "minimax",
    "mistral",
    "mixtral",
    "olmo",
    "olmo2",
    "olmo3",
    "olmoe",
    "phi",
    "phi3",
    "phimoe",
    "qwen",
    "qwen2",
    "qwen2_moe",
    "qwen3",
    "qwen3_moe",
    "qwen3_next",
    "qwen3_5",
    "qwen3_5_moe",
    "qwen4_exp",
    "qwen4_moe",
    "rwkv7",
    "smollm3",
    "stablelm",
    "starcoder2",
    "telechat3",
)


def installed_mlx_lm_text_families() -> tuple[str, ...]:
    """Discover MLX-LM model packages without importing its Metal runtime.

    The static catalog covers MiniMLX's named/versioned routes. This adds
    upstream model packages that expose both ``model.py`` and ``config.py``;
    callers still constrain the generic route to causal-LM architectures, and
    the adapter remains responsible for checking the actual loader contract.
    """
    families = set(STANDARD_MLX_LM_TEXT_FAMILIES)
    try:
        package_files = metadata.distribution("mlx-lm").files or ()
    except metadata.PackageNotFoundError:
        return tuple(sorted(families))

    model_files: set[str] = set()
    config_files: set[str] = set()
    for item in package_files:
        path = PurePosixPath(str(item).replace("\\", "/"))
        if len(path.parts) != 4 or path.parts[:2] != ("mlx_lm", "models"):
            continue
        family, filename = path.parts[2], path.parts[3]
        if filename == "model.py":
            model_files.add(family)
        elif filename == "config.py":
            config_files.add(family)
    families.update(model_files & config_files)
    return tuple(sorted(families))
