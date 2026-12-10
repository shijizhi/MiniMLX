"""Qwen4 DFlash2 quantized/cache parity checks; no downloaded weights required."""
import json, tempfile
from pathlib import Path
import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_flatten
from tokenizers import Tokenizer, models
from transformers import PreTrainedTokenizerFast
from minimlx_runtime.qwen4_moe import Model, ModelArgs
from minimlx_runtime.qwen4_moe_offload import prepare_ple_view
from minimlx_runtime.qwen4_paging import prepare_qwen4_ssd_checkpoint
from minimlx_runtime.adapters.mlx_lm_standard import StandardTextAdapter
from minimlx_runtime.registry import describe_model
c = {'model_type': 'qwen4_moe', 'architectures': ['Qwen4MoeForConditionalGeneration'], 'text_config': {'rms_norm_eps': 1e-06, 'rope_parameters': {'rope_theta': 10000000, 'partial_rotary_factor': 0.25}, 'indexer_kv_heads': 1, 'linear_conv_kernel_dim': 4, 'hc_count': 4, 'ngram_size': 3, 'ple_layer_ids': [2], 'output_gate_type': 'sigmoid'}}
t = c['text_config']
t.update(hidden_size=128, num_hidden_layers=4, num_attention_heads=2, num_key_value_heads=1, head_dim=64, vocab_size=128, num_experts=4, num_experts_per_tok=2, moe_intermediate_size=128, shared_expert_intermediate_size=128, linear_num_key_heads=1, linear_num_value_heads=2, linear_key_head_dim=64, linear_value_head_dim=64, hc_lowrank=64, indexer_n_heads=2, indexer_head_dim=64, indexer_budget=8, indexer_compress_ratio=2, ngram_vocab_size_base=31, heads_per_ngram=2, ple_embed_dim=256, layer_types=['linear_attention'] * 3 + ['full_attention'], eos_token_id=2)
c['eos_token_id'] = [2]
c['quantization'] = c['quantization_config'] = {'bits': 4, 'group_size': 64, 'mode': 'affine'}
mx.random.seed(4)
m = Model(ModelArgs.from_dict(c))
m.set_dtype(mx.bfloat16)
m.eval()
nn.quantize(m, group_size=64, bits=4, class_predicate=lambda p, x: hasattr(x, 'to_quantized') and x.weight.shape[-1] % 64 == 0 and (not p.endswith('mlp.gate')))
ids = mx.array([[3, 4, 5]])
expected = m(ids)
mx.eval(expected)
from minimlx_runtime.dflash2_model import DFlashConfig, DFlash2DraftModel
from minimlx_runtime.qwen4_dflash import stream_generate
from mlx_lm.tokenizer_utils import TokenizerWrapper

def make_draft():
    config = DFlashConfig(hidden_size=128, num_hidden_layers=1, num_attention_heads=2, num_key_value_heads=1, head_dim=64, intermediate_size=128, vocab_size=128, rms_norm_eps=1e-06, rope_theta=10000000, max_position_embeddings=4096, block_size=8, target_layer_ids=(2,), num_target_layers=4, mask_token_id=1, layer_types=('sliding_attention',), sliding_window=8, conv_kernel_size=2, conv_group_size=16, selector_rank=8, selector_top_k=8, is_causal=True)
    draft = DFlash2DraftModel(config)
    draft.set_dtype(mx.bfloat16)
    draft.eval()
    return draft
hf = PreTrainedTokenizerFast(tokenizer_object=Tokenizer(models.WordLevel({str(i): i for i in range(128)}, unk_token='0')), unk_token='0')
tok = TokenizerWrapper(hf)
tok.eos_token_ids = set()

def check_cache_commits(target):
    from minimlx_runtime.qwen4_dflash_cache import VerificationState

    def compare(left, right, path=()):
        if isinstance(left, mx.array):
            assert left.shape == right.shape
            if mx.issubdtype(left.dtype, mx.inexact):
                assert bool(mx.allclose(left, right, atol=0.03, rtol=0.03)), (path, left.shape, float(mx.max(mx.abs(left-right))), float(mx.max(mx.abs(right))))
            else:
                assert bool(mx.array_equal(left, right))
        elif isinstance(left, (tuple, list)):
            assert len(left) == len(right)
            for index, (x, y) in enumerate(zip(left, right)):
                compare(x, y, (*path, index))
        else:
            assert left == right

    def active_state(cache):
        if hasattr(cache, 'caches'):
            return [active_state(child) for child in cache.caches]
        if hasattr(cache, 'keys_and_values'):
            # Rejected rows remain in allocated capacity but are outside offset.
            return cache.offset, cache.keys_and_values()
        return cache.state

    prefix = mx.array([[3, 4, 5, 6] * 4])
    block = mx.array([[7, 8, 9, 10, 11]])
    for retained in range(1, 6):
        actual, reference = target.make_cache(), target.make_cache()
        target(prefix, actual)
        target(prefix, reference)
        verify = VerificationState(actual, block.shape[1])
        target.dflash_forward(block, actual, (3,), verification=verify)
        verify.commit(retained)
        target(block[:, :retained], reference)
        compare([active_state(c) for c in actual], [active_state(c) for c in reference])
        a = target(mx.array([[12]]), actual)
        b = target(mx.array([[12]]), reference)
        assert bool(mx.allclose(a, b, atol=0.04, rtol=0.04))


def check(target, label):
    check_cache_commits(target)
    prompt = [3, 4, 5]
    cache = target.make_cache()
    logits = target(mx.array([prompt]), cache)
    expected = []
    for _ in range(24):
        token = int(mx.argmax(logits[:, -1], axis=-1).item())
        expected.append(token)
        logits = target(mx.array([[token]]), cache)
    observed_layers = []
    original_forward = target.dflash_forward
    def checked_forward(tokens, caches, layer_ids, **kwargs):
        observed_layers.append(tuple(layer_ids))
        return original_forward(tokens, caches, layer_ids, **kwargs)
    target.dflash_forward = checked_forward
    for oracle in (False, True):
        draft = make_draft()
        if oracle:
            real = draft.propose
            cursor = [1]

            def propose(inputs, *args, **kwargs):
                proposed = real(inputs, *args, **kwargs)
                count = inputs.shape[1] - 1
                out = expected[cursor[0]:cursor[0] + count]
                cursor[0] += count + 1
                if len(proposed) == 4:
                    return (mx.array([out]), *proposed[1:3], mx.ones_like(proposed[3]))
                return (mx.array([out]), *proposed[1:])
            draft.propose = propose
        responses = list(stream_generate(target, draft, tok, prompt, max_tokens=24, temperature=0, block_size=8, prefill_step_size=2))
        actual = [t for r in responses for t in r.tokens]
        assert actual == expected, (label, oracle, actual, expected)
        assert responses[-1].finish_reason == 'length'
        assert ''.join(r.text for r in responses) == tok.decode(actual)
        if oracle:
            assert any((r.accepted == 7 for r in responses))
        else:
            assert any((r.accepted is not None and r.accepted < 7 for r in responses))
        print(label, 'greedy parity passed; oracle=', oracle, flush=True)
    responses = list(stream_generate(target, make_draft(), tok, prompt, max_tokens=12, temperature=0.7, top_k=8, top_p=0.9, prefill_step_size=2))
    assert sum((len(r.tokens) for r in responses)) == 12
    tok.eos_token_ids = {expected[0]}
    responses = list(stream_generate(target, make_draft(), tok, prompt, max_tokens=24))
    assert len(responses) == 1 and responses[0].finish_reason == 'stop'
    tok.eos_token_ids = set()
    stream = stream_generate(target, make_draft(), tok, prompt, max_tokens=24)
    next(stream)
    stream.close()
    assert next(stream_generate(target, make_draft(), tok, prompt, max_tokens=1)).tokens == expected[:1]
    assert observed_layers and set(observed_layers) == {(3,)}
    target.dflash_forward = original_forward
    print(label, 'sampling, EOS, generator close and checkpoint layer +1 passed', flush=True)
check(m, 'resident')
with tempfile.TemporaryDirectory() as temp:
    root = Path(temp)
    weights = dict(tree_flatten(m.parameters()))
    mx.save_safetensors(str(root / 'model.safetensors'), weights)
    (root / 'model.safetensors.index.json').write_text(json.dumps({'weight_map': {k: 'model.safetensors' for k in weights}}))
    (root / 'config.json').write_text(json.dumps(c))
    hf.chat_template = "{{ messages[0]['content'] }}"
    hf.save_pretrained(root)
    from dataclasses import asdict
    from unittest.mock import patch
    from minimlx_runtime.runtime import Runtime
    draft_dir = root / 'draft'
    draft_dir.mkdir()
    draft = make_draft()
    draft_config = asdict(draft.config)
    draft_config.update(model_type='qwen3', architectures=['DFlash2DraftModel'], dflash_config=asdict(draft.config))
    (draft_dir / 'config.json').write_text(json.dumps(draft_config))
    weights = dict(tree_flatten(draft.parameters()))
    for name in ('predecessor_codebook', 'successor_codebook'):
        key = 'candidate_selector.' + name
        weights[key] = weights.pop(key + '.weight')
    mx.save_safetensors(str(draft_dir / 'model.safetensors'), weights)
    for view in [root, prepare_ple_view(root), prepare_qwen4_ssd_checkpoint(root)]:
        adapter = StandardTextAdapter()
        adapter.load(describe_model(view))
        check(adapter.model, view.name)
        adapter.unload()
        with patch.dict('os.environ', {'MINIMLX_DFLASH_DRAFT_MODEL': str(draft_dir), 'MINIMLX_IGNORE_EOS': '1'}):
            runtime = Runtime()
            runtime.load(view)
            result = runtime.generate('3', max_tokens=12, prefill_step_size=2)
            assert len(result.generated_tokens) == 12, result
            assert runtime.execution_plan.acceleration_adapters
            bench = runtime.adapter.benchmark_generate_tokens([3], max_tokens=12, prefill_step_size=2)
            assert len(bench.generated_tokens) == 12
            events = list(runtime.adapter.stream_generate('3', max_tokens=12, ignore_eos=True))
            assert events[-1]['usage']['completion_tokens'] == 12
            assert ''.join(e['delta'] for e in events if e['event'] == 'delta') == events[-1]['text']
            runtime.unload()
        print(view.name, 'runtime draft resolution, loading and generation passed', flush=True)
