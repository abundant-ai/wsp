"""Native Gemma checkpoint access; preserves config, tokenizer and weight tying."""
import json
import shutil
from pathlib import Path


def weights_files(model_dir):
    files = sorted(Path(model_dir).glob('model*.safetensors'))
    if not files:
        raise ValueError('No model weights found')
    return files


def weights_file(model_dir):
    files = weights_files(model_dir)
    if len(files) != 1:
        raise ValueError('Use the normalized models/base checkpoint for tensor access')
    return files[0]


def build_checkpoint(model_dir, out_dir, edit_file=None):
    from safetensors.torch import load_file, save_file
    import torch
    source, out = Path(model_dir), Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    state = {}
    for p in weights_files(source):
        part = load_file(str(p))
        assert not state.keys() & part.keys()
        state.update(part)
    if edit_file:
        for name, tensor in load_file(str(edit_file)).items():
            assert name in state and tensor.shape == state[name].shape, name
            assert tensor.dtype == state[name].dtype and torch.isfinite(tensor).all(), name
            state[name] = tensor.contiguous()
    config = json.loads((source/'config.json').read_text())
    if config.get('tie_word_embeddings') and 'lm_head.weight' in state:
        assert torch.equal(state['lm_head.weight'], state['model.embed_tokens.weight']), 'Tied rows must agree'
    for p in source.iterdir():
        if p.is_file() and p.suffix in ('.json', '.jinja', '.model', '.txt') and not p.name.endswith('.index.json'):
            shutil.copyfile(p, out/p.name)
    # Write weights last: existence serves as the completion marker.
    tmp = out/'model.safetensors.tmp'
    save_file(state, str(tmp), metadata={'format': 'pt'})
    tmp.replace(out/'model.safetensors')


def load(model_dir):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    torch.set_grad_enabled(False)
    tok = AutoTokenizer.from_pretrained(model_dir)
    model = AutoModelForCausalLM.from_pretrained(model_dir, dtype=torch.bfloat16).to('cuda').eval()
    model.requires_grad_(False)
    return tok, model
