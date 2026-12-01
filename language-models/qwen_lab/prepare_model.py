import json
from pathlib import Path
import sys
import importlib.metadata
from huggingface_hub import snapshot_download
from lab import write,sha
from aha.model import build_checkpoint,weights_file

pins=json.loads(Path('pins.json').read_text())
snapshot_download(pins['model'],revision=pins['model_revision'],local_dir='models/original',
                  allow_patterns=['*.json','*.safetensors','*.jinja','*.txt'])
build_checkpoint('models/original','models/base')
write('setup.json',{'pins':pins,'base_sha256':sha('models/base/model.safetensors'),
                   'original_sha256':sha(weights_file('models/original')),
                   'versions':{k:importlib.metadata.version(k) for k in ['torch','transformers','vllm','math-verify']}})
write('incumbent.json',{'patch':None,'sha256':None,'evidence':'No edit selected yet'})
print('Original model and unedited text checkpoint ready.',flush=True)
