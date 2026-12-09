"""MLX-facing lazy expert layers for the Qwen3-Next offload path.

The module imports MLX only when a layer is instantiated.  This keeps model
discovery and all headless tests independent from Metal.
"""

from __future__ import annotations

import glob
import json
import os
import threading
from typing import Any

from .offload import Qwen38OffloadSession


_QWEN38_LOAD_LOCK = threading.RLock()

_QWEN4_FOLDED_NORM_SUFFIXES = (
    "q_layernorm.weight",
    "k_layernorm.weight",
    "q_norm.weight",
    "k_norm.weight",
    "hc_norm.weight",
    "norm_key.weight",
    "norm_query.weight",
    "norm_conv.weight",
)


def _fold_paged_qwen4_norm_weights(weights: dict[str, Any], *, enabled: bool) -> None:
    """Apply MLX-LM's Qwen4 ``1 + w`` norm conversion after PLE paging.

    The upstream checkpoint sanitizer infers whether norms are centered by
    seeing n-gram shard tensors in the same weight dictionary. The paged
    loader intentionally removes those tensors before sanitization, so that
    inference becomes false even though the remaining HF tensors still store
    centered ``w`` values. Fold the resident norm weights explicitly here.
    """
    if not enabled:
        return
    for name, value in tuple(weights.items()):
        if name.endswith(_QWEN4_FOLDED_NORM_SUFFIXES):
            weights[name] = value + 1.0


def _should_fold_paged_qwen4_norm_weights(
    config: dict[str, Any], ple_storage: Any, weights: dict[str, Any]
) -> bool:
    """Mirror the locked MLX-LM sanitizer predicate after paged tensors drop."""
    if not ple_storage or config.get("model_type") != "qwen4_exp":
        return False
    if not any(
        name.startswith(("language_model.", "model.language_model."))
        for name in weights
    ):
        return False
    # mlx-lm folds these norms itself when the HF prefix is model.language_model,
    # or when the older language_model prefix still includes PLE shard keys.
    # Only compensate when PLE paging removed that second signal.
    sanitizer_will_fold = any(
        name.startswith("model.language_model.")
        or (
            name.startswith("language_model.")
            and ".ngram_embedding.shards." in name
        )
        for name in weights
    )
    return not sanitizer_will_fold


def _load_safetensors_tensor_mx(mx: Any, fd: int, name: str, spec: dict, data_base: int):
    """Read one safetensors tensor without NumPy's unsupported BF16 dtype.

    The Qwen4-Exp pager must omit routed experts and PLE arrays while loading
    resident tensors. ``mlx_lm.load_model`` can use ``mx.load`` on a complete
    shard, but doing that here would materialize the tensors intentionally kept
    on SSD. Reading the selected byte range preserves that paging boundary and
    mirrors MLX-LM's safetensors dtype interpretation, including BF16.
    """
    import numpy as np

    dtypes = {
        "BOOL": np.bool_,
        "U8": np.uint8,
        "I8": np.int8,
        "I16": np.int16,
        "I32": np.int32,
        "I64": np.int64,
        "U16": np.uint16,
        "U32": np.uint32,
        "U64": np.uint64,
        "F16": np.float16,
        "BF16": np.uint16,
        "F32": np.float32,
        "F64": np.float64,
    }
    dtype_name = spec.get("dtype")
    np_dtype = dtypes.get(dtype_name)
    if np_dtype is None:
        raise ValueError(f"unsupported safetensors dtype {dtype_name!r} for {name}")
    shape = spec.get("shape")
    offsets = spec.get("data_offsets")
    if (
        not isinstance(shape, list)
        or not all(isinstance(dim, int) and dim >= 0 for dim in shape)
        or not isinstance(offsets, list)
        or len(offsets) != 2
        or not all(isinstance(offset, int) and offset >= 0 for offset in offsets)
        or offsets[1] < offsets[0]
    ):
        raise ValueError(f"invalid safetensors metadata for {name}")
    nbytes = offsets[1] - offsets[0]
    expected = int(np.prod(shape, dtype=np.int64)) * np.dtype(np_dtype).itemsize
    if nbytes != expected:
        raise ValueError(f"safetensors byte length does not match shape for {name}")
    payload = os.pread(fd, nbytes, data_base + offsets[0])
    if len(payload) != nbytes:
        raise OSError(f"short safetensors read for {name}: expected {nbytes}, got {len(payload)}")
    value = mx.array(np.frombuffer(payload, dtype=np_dtype).reshape(shape))
    return value.view(mx.bfloat16) if dtype_name == "BF16" else value


def _offload_array_mx(mx: Any, session: Qwen38OffloadSession, name: str, value: Any):
    """Convert an offload NumPy tensor using its Safetensors dtype metadata."""
    array = mx.array(value)
    if session.store.region(name).dtype == "BF16":
        return array.view(mx.bfloat16)
    return array


class LazySwitchLinear:
    """Load only the experts referenced by one routed token batch."""

    def __init__(
        self,
        session: Qwen38OffloadSession,
        experts_prefix: str,
        projection: str,
        *,
        num_experts: int,
        group_size: int | None = None,
        bits: int | None = None,
        mode: str = "affine",
    ) -> None:
        if num_experts <= 0:
            raise ValueError("num_experts must be positive")
        if projection not in {"gate_proj", "up_proj", "down_proj"}:
            raise ValueError(f"unsupported expert projection: {projection}")
        self.session = session
        self.experts_prefix = experts_prefix.rstrip(".")
        self.projection = projection
        self.num_experts = num_experts
        self.group_size = group_size
        self.bits = bits
        self.mode = mode

    def tensor_name(self, expert: int, parameter: str) -> str:
        if parameter not in {"weight", "scales", "biases"}:
            raise ValueError(f"unsupported expert tensor parameter: {parameter}")
        return f"{self.experts_prefix}.{expert}.{self.projection}.{parameter}"

    def __call__(self, x: Any, indices: Any) -> Any:
        import mlx.core as mx
        import numpy as np

        flat_indices = np.asarray(indices).reshape(-1)
        expert_ids = sorted({int(value) for value in flat_indices.tolist()})
        if any(expert < 0 or expert >= self.num_experts for expert in expert_ids):
            raise ValueError("expert route contains an out-of-range expert id")
        if not expert_ids:
            return mx.zeros_like(x)

        names = [self.tensor_name(expert, "weight") for expert in expert_ids]
        scale_names = [self.tensor_name(expert, "scales") for expert in expert_ids]
        quantized = all(self.session.store.has_region(name) for name in scale_names)
        if quantized and (self.group_size is None or self.bits is None):
            raise ValueError(
                "quantized SSD experts require group_size and bits from model config"
            )
        remap = np.asarray(
            [expert_ids.index(int(value)) for value in flat_indices], dtype=np.int32
        ).reshape(indices.shape)
        routed_indices = mx.array(remap)
        if quantized:
            bias_names = [
                self.tensor_name(expert, "biases")
                for expert in expert_ids
                if self.session.store.has_region(self.tensor_name(expert, "biases"))
            ]
            arrays = self.session.read_arrays_parallel(
                [*names, *scale_names, *bias_names]
            )
            return mx.gather_qmm(
                x,
                mx.stack([_offload_array_mx(mx, self.session, name, arrays[name]) for name in names]),
                mx.stack([_offload_array_mx(mx, self.session, name, arrays[name]) for name in scale_names]),
                mx.stack([_offload_array_mx(mx, self.session, name, arrays[name]) for name in bias_names])
                if len(bias_names) == len(expert_ids)
                else None,
                rhs_indices=routed_indices,
                transpose=True,
                group_size=self.group_size,
                bits=self.bits,
                mode=self.mode,
            )
        arrays = self.session.read_arrays_parallel(names)
        return mx.gather_mm(
            x,
            mx.stack([_offload_array_mx(mx, self.session, name, arrays[name]) for name in names]),
            rhs_indices=routed_indices,
        )


class LazySwitchGLU:
    """Qwen3-Next SwiGLU expert block backed by ``LazySwitchLinear``."""

    def __init__(
        self,
        session: Qwen38OffloadSession,
        tensor_prefix: str,
        *,
        num_experts: int,
        group_size: int | None = None,
        bits: int | None = None,
        mode: str = "affine",
    ) -> None:
        from mlx_lm.layers.common import swiglu

        self.gate_proj = LazySwitchLinear(
            session,
            tensor_prefix,
            "gate_proj",
            num_experts=num_experts,
            group_size=group_size,
            bits=bits,
            mode=mode,
        )
        self.up_proj = LazySwitchLinear(
            session,
            tensor_prefix,
            "up_proj",
            num_experts=num_experts,
            group_size=group_size,
            bits=bits,
            mode=mode,
        )
        self.down_proj = LazySwitchLinear(
            session,
            tensor_prefix,
            "down_proj",
            num_experts=num_experts,
            group_size=group_size,
            bits=bits,
            mode=mode,
        )
        self._activation = swiglu

    def __call__(self, x: Any, indices: Any) -> Any:
        import mlx.core as mx

        x = mx.expand_dims(x, (-2, -3))
        return self.down_proj(
            self._activation(
                self.gate_proj(x, indices),
                self.up_proj(x, indices),
            ),
            indices,
        ).squeeze(-2)


def _is_expert_tensor(name: str) -> bool:
    return ".mlp.experts." in name and name.endswith(
        (".gate_proj.weight", ".up_proj.weight", ".down_proj.weight",
         ".gate_proj.scales", ".up_proj.scales", ".down_proj.scales",
         ".gate_proj.biases", ".up_proj.biases", ".down_proj.biases")
    )


def _install_paged_ple_constructor(manifest_path, qwen4_layers=None):
    """Construct upstream Qwen4 layers without allocating their enormous PLE tables."""
    if qwen4_layers is None:
        from mlx_lm.models.qwen4_exp import layers as qwen4_layers
    from .ple_offload import QuantizedPLEStore, _PagedPLEHead

    mx = __import__("mlx.core", fromlist=["core"])
    store = QuantizedPLEStore(manifest_path)
    original_init = qwen4_layers.NGramEmbedding.__init__

    def paged_init(self, model_args, *, ple_layer_index):
        super(qwen4_layers.NGramEmbedding, self).__init__()
        self.ngram_size = model_args.ngram_size
        self.heads_per_ngram = model_args.heads_per_ngram
        self.ngram_heads = (self.ngram_size - 1) * self.heads_per_ngram
        eos = model_args.eos_token_id
        self.eos_token_id = eos[0] if isinstance(eos, list) else eos
        head_dim = model_args.ple_embed_dim // self.ngram_heads
        layer_count = len(model_args.ple_layer_ids)
        all_sizes = [
            qwen4_layers._nth_prime_after(
                model_args.ngram_vocab_size_base - 1,
                count=layer * self.ngram_heads + head + 1,
            )
            for layer in range(layer_count)
            for head in range(self.ngram_heads)
        ]
        # Safetensors PLE shards may include a small row-alignment tail beyond
        # the hash-table sizes reconstructed from the official MLX-LM config.
        # The model addresses only these configured ranges; reject a truncated
        # store but leave checkpoint padding unreachable at the end.
        if sum(all_sizes) > store.row_count or self.ngram_heads * head_dim != model_args.ple_embed_dim:
            raise ValueError("PLE manifest layout does not match the MLX-LM model config")
        layer_offset = sum(all_sizes[: ple_layer_index * self.ngram_heads])
        sizes = all_sizes[
            ple_layer_index * self.ngram_heads : (ple_layer_index + 1) * self.ngram_heads
        ]
        offsets, total = [], layer_offset
        for size in sizes:
            offsets.append(total)
            total += size
        self.head_vocab_sizes = sizes
        self.ngram_embedding = [
            _PagedPLEHead(store, offsets[i], size) for i, size in enumerate(sizes)
        ]
        multipliers = qwen4_layers._ngram_multipliers(
            vocab_size=model_args.vocab_size,
            ngram_size=self.ngram_size,
            seed=model_args.seed + qwen4_layers._PRIME_1 * ple_layer_index,
        )
        self._mults = mx.array(multipliers, dtype=mx.int64)
        self._sizes = mx.array(sizes, dtype=mx.int64)
        self._offsets = mx.array(offsets, dtype=mx.int64)

    return qwen4_layers.NGramEmbedding, original_init, paged_init, store


def load_qwen38_offload_model(
    model_dir: str,
    session: Qwen38OffloadSession,
    *,
    tokenizer_config: dict | None = None,
) -> tuple[Any, Any]:
    """Load supported paged MoE models while leaving experts on disk.

    This mirrors the small, stable part of ``mlx-lm``'s loader needed for the
    Qwen3.8-Flash-Next and Qwen4-Exp architectures. It intentionally supports
    native MLX safetensors checkpoints and fails closed for unsupported
    quantization layouts.
    """
    import mlx.core as mx
    import mlx.nn as nn
    from mlx_lm.utils import _get_classes, load_config, load_tokenizer

    from pathlib import Path

    root = Path(model_dir).expanduser().resolve()
    config = load_config(root)
    config_text = config.get("text_config") or config
    ple_storage = config_text.get("ple_storage") or config.get("ple_storage")
    qwen4_exp = config.get("model_type") in {"qwen4_exp", "qwen4_moe"}
    expert_module = "switch_mlp" if qwen4_exp else "experts"
    if config.get("model_type") == "qwen4_moe":
        from .qwen4_moe import Model as model_class, ModelArgs as model_args_class
    else:
        model_class, model_args_class = _get_classes(config)
    weights: dict[str, Any] = {}
    resident_files = sorted(glob.glob(str(root / "resident-*.safetensors")))
    weight_files = resident_files or sorted(glob.glob(str(root / "model*.safetensors")))
    for filename in weight_files:
        with open(filename, "rb") as stream:
            header_size_bytes = stream.read(8)
            if len(header_size_bytes) != 8:
                raise ValueError(f"truncated safetensors header: {filename}")
            header_size = int.from_bytes(header_size_bytes, "little")
            header_bytes = stream.read(header_size)
            if len(header_bytes) != header_size:
                raise ValueError(f"truncated safetensors header: {filename}")
            header = json.loads(header_bytes)
        data_base = 8 + header_size
        fd = os.open(filename, os.O_RDONLY)
        try:
            for name, spec in header.items():
                if name == "__metadata__":
                    continue
                if session is not None and (_is_expert_tensor(name) or ".mlp.switch_mlp." in name):
                    continue
                if ple_storage and ".ngram_embedding." in name:
                    # The row store supplies these tensors. Loading even one
                    # resident shard would defeat the PLE paging path.
                    continue
                weights[name] = _load_safetensors_tensor_mx(
                    mx, fd, name, spec, data_base
                )
        finally:
            os.close(fd)

    model_args = model_args_class.from_dict(config)
    text_args = getattr(model_args, "text", model_args)
    num_experts = getattr(text_args, "num_experts", None)
    if num_experts is None:
        raise ValueError("MLX-LM model config does not declare its expert count")
    quantization = config.get("quantization") or {}
    expert_group_size = quantization.get("group_size")
    expert_bits = quantization.get("bits")
    expert_quant_mode = quantization.get("mode", "affine")
    ple_store = None
    if ple_storage:
        manifest_path = (root / ple_storage["manifest"]).resolve(strict=True)
        with _QWEN38_LOAD_LOCK:
            ngram_cls, original_init, paged_init, ple_store = (
                _install_paged_ple_constructor(manifest_path,
                    __import__("minimlx_runtime.qwen4_moe.layers", fromlist=["layers"])
                    if config.get("model_type") == "qwen4_moe" else None)
            )
            ngram_cls.__init__ = paged_init
            try:
                model = model_class(model_args)
                object.__setattr__(model, "_minimlx_ple_store", ple_store)
            except BaseException:
                ple_store.close()
                raise
            finally:
                ngram_cls.__init__ = original_init
    else:
        model = model_class(model_args)
    layers = getattr(getattr(model, "model", model), "layers", ())
    for layer_index, layer in enumerate(layers):
        mlp = getattr(layer, "mlp", None)
        if session is None or mlp is None or not hasattr(mlp, "switch_mlp"):
            continue
        mlp.switch_mlp = LazySwitchGLU(
            session,
            f"model.layers.{layer_index}.mlp.{expert_module}",
            num_experts=int(num_experts),
            group_size=expert_group_size,
            bits=expert_bits,
            mode=expert_quant_mode,
        )

    # Quantize the dense projections using mlx-lm's regular contract. Expert
    # projections are intentionally omitted from this pass and are decoded by
    # LazySwitchLinear when their route is first used.
    # Match mlx-lm's official load order and its per-module quantization
    # inference, while excluding the disk-backed expert/PLE tensors.
    qwen4_paged_ple_norms = _should_fold_paged_qwen4_norm_weights(
        config, ple_storage, weights
    )
    if hasattr(model, "sanitize"):
        weights = model.sanitize(weights)
    _fold_paged_qwen4_norm_weights(weights, enabled=qwen4_paged_ple_norms)

    if quantization:
        from mlx_lm.utils import _takes_global_scale, infer_quant_config

        def class_predicate(path, module):
            if path in config.get("quantization", {}):
                return config["quantization"][path]
            if not hasattr(module, "to_quantized") or f"{path}.scales" not in weights:
                return False
            params = infer_quant_config(path, module, weights)
            if f"{path}.global_scale" in weights and _takes_global_scale(module):
                params["global_scale"] = True
            return params

        nn.quantize(
            model,
            group_size=quantization["group_size"],
            bits=quantization["bits"],
            mode=quantization.get("mode", "affine"),
            class_predicate=class_predicate,
        )
    model.eval()
    model.load_weights(list(weights.items()), strict=config.get("model_type") == "qwen4_moe")
    tokenizer = load_tokenizer(
        root,
        tokenizer_config,
        eos_token_ids=config.get("eos_token_id"),
    )
    return model, tokenizer
