"""Small pure fusions for Qwen4; no weights, cache state or model hooks."""
import os
import mlx.core as mx

ENABLED = os.environ.get("MINIMLX_QWEN4_FUSED_POINTWISE", "1") == "1"


@mx.compile
def inject(hyper, x, weight):
    return hyper + (x[..., None, :] * weight[..., None]).reshape(*x.shape[:-1], -1)


@mx.compile
def mix(normed, up, streams):
    weights = mx.sigmoid(up).reshape(*up.shape[:-1], streams, -1)
    return (weights * normed.reshape(*normed.shape[:-1], streams, -1)).mean(axis=-2)


@mx.compile
def gate_output(out, gate, sigmoid):
    gate = gate.astype(mx.float32)
    activation = mx.sigmoid(gate)
    if not sigmoid:
        activation = gate * activation
    return (out * activation).astype(out.dtype)


@mx.compile
def combine_experts(experts, weights, shared_gate, shared):
    routed = (experts * weights[..., None]).sum(axis=-2).astype(shared.dtype)
    return routed + mx.sigmoid(shared_gate) * shared
