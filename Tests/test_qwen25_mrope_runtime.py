import asyncio
import importlib.util
import sys
import threading
import types
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import patch


def _load_runtime_module():
    mlx = types.ModuleType("mlx")
    mlx.__path__ = []
    core = types.ModuleType("mlx.core")
    core.array = lambda value: value
    nn = types.ModuleType("mlx.nn")

    class Module:
        def __init__(self):
            pass

    nn.Module = Module
    mlx.core = core
    mlx.nn = nn

    mlx_lm = types.ModuleType("mlx_lm")
    mlx_lm.__path__ = []
    layers = types.ModuleType("mlx_lm.layers")
    layers.__path__ = []
    attention = types.ModuleType("mlx_lm.layers.attention")
    attention.create_attention_mask = lambda *_args: None
    attention.scaled_dot_product_attention = lambda *_args, **_kwargs: None

    module_name = "minimlx_runtime._test_qwen25_mrope_runtime"
    module_path = Path(__file__).parents[1] / "python/minimlx_runtime/qwen25_mrope_runtime.py"
    spec = importlib.util.spec_from_file_location(module_name, module_path)
    module = importlib.util.module_from_spec(spec)
    with patch.dict(
        sys.modules,
        {
            "mlx": mlx,
            "mlx.core": core,
            "mlx.nn": nn,
            "mlx_lm": mlx_lm,
            "mlx_lm.layers": layers,
            "mlx_lm.layers.attention": attention,
            module_name: module,
        },
    ):
        spec.loader.exec_module(module)
    return module


class Qwen25PositionContextTests(unittest.TestCase):
    def test_concurrent_requests_keep_independent_mrope_state(self):
        module = _load_runtime_module()

        class Positions:
            shape = (3, 1, 2)
            ndim = 3

            def __init__(self, name):
                self.name = name

            def __getitem__(self, key):
                return self.name, key

        upstream = types.SimpleNamespace(layers=[], embed_tokens=object())
        target = module.Qwen25PositionAwareTextModel(upstream, text_args=None)
        main_positions = Positions("main")
        main_delta = object()
        target.set_multimodal_positions(main_positions, main_delta)
        main_state = target._position_state.get()
        barrier = threading.Barrier(2)

        def request(name):
            positions = Positions(name)
            delta = object()
            target.set_multimodal_positions(positions, delta)
            barrier.wait(timeout=5)
            first_position = target._positions_for_call(
                batch=1, length=1, cache=None, has_embeddings=True
            )
            state = target._position_state.get()
            result = (
                first_position[0],
                state.cursor,
                state.rope_deltas is delta,
            )
            target.clear_multimodal_positions()
            return result

        with ThreadPoolExecutor(max_workers=2) as executor:
            results = list(executor.map(request, ("request-a", "request-b")))

        self.assertCountEqual(
            results,
            [("request-a", 1, True), ("request-b", 1, True)],
        )
        self.assertIs(target._position_state.get(), main_state)
        self.assertIs(target._position_state.get().positions, main_positions)
        self.assertIs(target._position_state.get().rope_deltas, main_delta)
        target.clear_multimodal_positions()
        self.assertIsNone(target._position_state.get())

    def test_async_requests_keep_independent_mrope_state(self):
        module = _load_runtime_module()

        class Positions:
            shape = (3, 1, 2)
            ndim = 3

            def __init__(self, name):
                self.name = name

            def __getitem__(self, key):
                return self.name, key

        target = module.Qwen25PositionAwareTextModel(
            types.SimpleNamespace(layers=[], embed_tokens=object()), text_args=None
        )
        barrier = asyncio.Event()
        ready = 0

        async def request(name):
            nonlocal ready
            delta = object()
            target.set_multimodal_positions(Positions(name), delta)
            ready += 1
            if ready == 2:
                barrier.set()
            await barrier.wait()
            positions = target._positions_for_call(
                batch=1, length=1, cache=None, has_embeddings=True
            )
            state = target._position_state.get()
            target.clear_multimodal_positions()
            return positions[0], state.cursor, state.rope_deltas is delta

        results = asyncio.run(_gather_requests(request))
        self.assertCountEqual(results, [("task-a", 1, True), ("task-b", 1, True)])
        self.assertIsNone(target._position_state.get())


async def _gather_requests(request):
    return await asyncio.gather(request("task-a"), request("task-b"))


if __name__ == "__main__":
    unittest.main()
