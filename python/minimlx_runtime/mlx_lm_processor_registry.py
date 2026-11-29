"""Read MLX-LM's installed processor registry without importing MLX."""

from __future__ import annotations

import ast
import importlib.metadata
from functools import lru_cache
from pathlib import Path


def processor_model_facts(
    processor_names: set[str] | frozenset[str],
    model_remapping: dict[str, str],
    architecture_remapping: dict[tuple[str, str], str],
) -> tuple[str, ...]:
    """Return model/config identities whose mapped processor is installed."""
    facts: set[str] = set()
    installed = set(processor_names)
    facts.update(installed)
    for model_type, processor in model_remapping.items():
        if processor in installed:
            facts.update((model_type, processor))
    for (model_type, architecture), processor in architecture_remapping.items():
        if processor in installed:
            facts.update((model_type, architecture, processor))
    return tuple(sorted(facts))


@lru_cache(maxsize=1)
def read_mlx_lm_processor_registry() -> tuple[
    frozenset[str], dict[str, str], dict[tuple[str, str], str]
]:
    """Read processor declarations and filter them to installed model modules."""
    distribution = importlib.metadata.distribution("mlx-lm")
    processors_path = Path(
        distribution.locate_file("mlx_lm/processors/__init__.py")
    )
    utils_path = Path(distribution.locate_file("mlx_lm/utils.py"))

    def assigned_literal(path: Path, name: str):
        tree = ast.parse(path.read_text())
        for node in tree.body:
            if isinstance(node, ast.Assign) and any(
                isinstance(target, ast.Name) and target.id == name
                for target in node.targets
            ):
                return ast.literal_eval(node.value)
        raise RuntimeError(f"could not read MLX-LM {name} registry")

    processor_names = frozenset(
        assigned_literal(processors_path, "PROCESSORS")
    )
    model_remapping = assigned_literal(utils_path, "MODEL_REMAPPING")
    architecture_remapping = assigned_literal(
        utils_path, "MODEL_ARCHITECTURE_REMAPPING"
    )
    available_packages = {
        path.parent.name
        for path in (distribution.files or ())
        if str(path).replace("\\", "/").startswith("mlx_lm/models/")
        and str(path).replace("\\", "/").endswith("/processor.py")
    }
    return (
        processor_names & available_packages,
        model_remapping,
        architecture_remapping,
    )


def installed_mlx_lm_vision_families() -> tuple[str, ...]:
    """Return registry match tokens for currently usable MLX-LM processors."""
    try:
        processor_names, model_remapping, architecture_remapping = (
            read_mlx_lm_processor_registry()
        )
    except importlib.metadata.PackageNotFoundError:
        return ()
    return processor_model_facts(
        processor_names, model_remapping, architecture_remapping
    )


__all__ = [
    "installed_mlx_lm_vision_families",
    "processor_model_facts",
    "read_mlx_lm_processor_registry",
]
