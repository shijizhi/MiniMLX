"""Metadata-only PLE view for the official Qwen4-MoE text checkpoint."""
from __future__ import annotations
import json
import math
import os
import shutil
import tempfile
from pathlib import Path

from .ple_offload import build_quantized_ple_manifest


def prepare_ple_view(source: str | Path) -> Path:
    source = Path(source).resolve(strict=True)
    destination = source / '.minimlx-ple'
    if destination.is_symlink():
        raise ValueError('PLE view must not be a symbolic link')
    if (destination / '.minimlx-ple-ready').is_file():
        return destination
    if destination.exists():
        raise ValueError('Incomplete PLE view; remove it before retrying')
    config = json.loads((source / 'config.json').read_text())
    if config.get('model_type') != 'qwen4_moe' or config.get('vision_config'):
        raise ValueError('PLE view currently requires a Qwen4-MoE text checkpoint')
    if len(config['text_config'].get('ple_layer_ids', [])) != 1:
        raise ValueError('PLE view currently supports exactly one PLE layer')
    stage = Path(tempfile.mkdtemp(prefix='.minimlx-ple-preparing-', dir=source))
    try:
        manifest = build_quantized_ple_manifest(source, stage / 'ple-store.json', cache_rows=8192)
        ple_bytes = sum(math.prod(t['shape']) * (4 if t['dtype']=='U32' else 1 if t['dtype']=='U8' else 2)
                        for shard in manifest['shards'] for name,t in shard.items() if name in ('weight','scales','biases'))
        for item in source.iterdir():
            if item.name.startswith('.') or item.name == 'config.json':
                continue
            if item.is_symlink():
                raise ValueError('Unexpected symlink in source checkpoint')
            if item.is_file():
                os.link(item, stage / item.name)
            elif item.name == 'tokenizer-compat':
                shutil.copytree(item, stage / item.name)
        config['text_config']['ple_storage'] = {'manifest':'ple-store.json'}
        (stage/'config.json').write_text(json.dumps(config,indent=2)+'\n')
        (stage/'.minimlx-ple-ready').write_text(json.dumps({'external_bytes':ple_bytes})+'\n')
        os.rename(stage,destination)
        return destination
    finally:
        if stage.exists():
            shutil.rmtree(stage)


if __name__ == '__main__':
    import sys
    print(prepare_ple_view(sys.argv[1]))
