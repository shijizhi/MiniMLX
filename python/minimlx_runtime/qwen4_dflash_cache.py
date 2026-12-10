"""Commit a Qwen4 verification prefix without replaying the target network.

KV and QSA indexer caches trim directly. GDN replays only its recurrent
update over already computed inputs; PLE histories slice recorded windows.
No projections, attention, PLE lookup or MoE is recomputed on rejection.
"""
from __future__ import annotations

import mlx.core as mx
from mlx_lm.layers.recurrent import gated_delta_update


class VerificationState:
    def __init__(self, caches, width):
        self.caches = caches
        self.width = width
        self.gdn = {}
        self.ple = {}
        for cache in caches:
            if hasattr(cache, "caches"):
                continue
            if cache.lengths is not None or cache.left_padding is not None:
                raise ValueError("Qwen4 DFlash verification requires an unpadded single sequence")

    def record_gdn(self, cache, layer, q, k, v, a, b, state, mask, conv_input):
        self.gdn[id(cache)] = (cache, layer, q, k, v, a, b, state, mask, conv_input)

    def record_ple(self, cache, history, conv_input, state_len, ngram_size, eos):
        self.ple[id(cache)] = (cache, history, conv_input, state_len, ngram_size, eos)

    def commit(self, retained):
        if not 1 <= retained <= self.width:
            raise ValueError("Invalid Qwen4 verification prefix")
        if retained == self.width:
            return
        trim = self.width - retained
        for cache in self.caches:
            if hasattr(cache, "caches"):
                for child in cache.caches:
                    child.trim(trim)
        for cache, layer, q, k, v, a, b, state, mask, conv in self.gdn.values():
            _, state = gated_delta_update(
                q[:, :retained], k[:, :retained], v[:, :retained],
                a=a[:, :retained], b=b[:, :retained],
                A_log=layer.A_log, dt_bias=layer.dt_bias, state=state,
                mask=None if mask is None else mask[:, :retained],
                use_kernel=not layer.training,
            )
            cache[1] = state
            n = layer.conv_kernel_size - 1
            cache[0] = mx.contiguous(conv[:, retained:retained + n])
        for cache, history, conv, n, ngram, eos in self.ple.values():
            cache[2] = mx.contiguous(conv[:, retained:retained + n])
            cache[3] = mx.contiguous(history[:, retained:retained + ngram - 1]) ^ eos
