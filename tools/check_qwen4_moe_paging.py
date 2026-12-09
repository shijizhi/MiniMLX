"""Small quantized paging parity check; no downloaded weights required."""
import json,tempfile
from pathlib import Path
import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_flatten
from tokenizers import Tokenizer,models
from transformers import PreTrainedTokenizerFast
from minimlx_runtime.qwen4_moe import Model,ModelArgs
from minimlx_runtime.qwen4_moe_offload import prepare_ple_view
from minimlx_runtime.qwen4_paging import prepare_qwen4_ssd_checkpoint
from minimlx_runtime.adapters.mlx_lm_standard import StandardTextAdapter
from minimlx_runtime.registry import describe_model
c={'model_type':'qwen4_moe','architectures':['Qwen4MoeForConditionalGeneration'], 'text_config':{
'rms_norm_eps':1e-6,'rope_parameters':{'rope_theta':10000000,'partial_rotary_factor':0.25},
'indexer_kv_heads':1,'linear_conv_kernel_dim':4,'hc_count':4,'ngram_size':3,'ple_layer_ids':[2],'output_gate_type':'sigmoid'}}
t=c['text_config']
t.update(hidden_size=128,num_hidden_layers=4,num_attention_heads=2,num_key_value_heads=1,head_dim=64,vocab_size=128,num_experts=4,num_experts_per_tok=2,moe_intermediate_size=128,shared_expert_intermediate_size=128,linear_num_key_heads=1,linear_num_value_heads=2,linear_key_head_dim=64,linear_value_head_dim=64,hc_lowrank=64,indexer_n_heads=2,indexer_head_dim=64,indexer_budget=8,indexer_compress_ratio=2,ngram_vocab_size_base=31,heads_per_ngram=2,ple_embed_dim=256,layer_types=['linear_attention']*3+['full_attention'],eos_token_id=2)
c['eos_token_id']=[2];c['quantization']=c['quantization_config']={'bits':4,'group_size':64,'mode':'affine'}
mx.random.seed(4);m=Model(ModelArgs.from_dict(c));m.set_dtype(mx.bfloat16);m.eval()
nn.quantize(m,group_size=64,bits=4,class_predicate=lambda p,x:hasattr(x,'to_quantized') and x.weight.shape[-1]%64==0 and not p.endswith('mlp.gate'))
ids=mx.array([[3,4,5]]);expected=m(ids);mx.eval(expected)
with tempfile.TemporaryDirectory() as temp:
 root=Path(temp);weights=dict(tree_flatten(m.parameters()));mx.save_safetensors(str(root/'model.safetensors'),weights)
 (root/'model.safetensors.index.json').write_text(json.dumps({'weight_map':{k:'model.safetensors' for k in weights}}))
 (root/'config.json').write_text(json.dumps(c));tok=PreTrainedTokenizerFast(tokenizer_object=Tokenizer(models.WordLevel({'unk':0,'eos':2,'hello':3},unk_token='unk')),eos_token='eos',unk_token='unk');tok.save_pretrained(root)
 for view in [prepare_ple_view(root),prepare_qwen4_ssd_checkpoint(root)]:
  adapter=StandardTextAdapter();adapter.load(describe_model(view));actual=adapter.model(ids);mx.eval(actual)
  err=float(mx.max(mx.abs(actual-expected)));print(view.name,'error',err,flush=True)
  assert bool(mx.allclose(actual,expected,atol=0.03,rtol=0.03))
  cache=adapter.model.make_cache();parts=[adapter.model(ids[:,i:i+1],cache) for i in range(3)];decoded=mx.concatenate(parts,axis=1);mx.eval(decoded)
  assert bool(mx.allclose(decoded,actual,atol=0.04,rtol=0.04))
  adapter.unload()
print('PLE-only and expert+PLE paged quantized forward and decode passed')
