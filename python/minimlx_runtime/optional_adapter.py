"""Invocation helpers for deployment-specific adapter extensions."""

from __future__ import annotations

import importlib


def run_optional_adapter(module_name: str, function_name: str, *args, **kwargs) -> int:
    """Run an optional module adapter, returning zero when it is not installed.

    Only absence of the requested module or one of its package parents is
    treated as optional. Missing imports inside an installed adapter remain
    visible so a broken deployment cannot silently skip expert paging.
    """
    try:
        module = importlib.import_module(module_name)
    except ModuleNotFoundError as exc:
        if exc.name == module_name or module_name.startswith(f"{exc.name}."):
            return 0
        raise
    apply = getattr(module, function_name)
    return int(apply(*args, **kwargs) or 0)
