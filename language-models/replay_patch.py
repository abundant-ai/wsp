"""Apply recorded edits to separately downloaded, pinned original checkpoints."""
import argparse,hashlib,json,sys
from pathlib import Path
import torch
from safetensors import safe_open
from safetensors.torch import load_file,save_file
ROOT=Path(__file__).resolve().parent

def digest(t):return hashlib.sha256(t.contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()
def build(kind,model_dir):
    files=sorted(Path(model_dir).glob('model*.safetensors'))
    if len(files)!=1:raise ValueError('Expected the single-file pinned original checkpoint')
    key='model.embed_tokens.weight' if kind=='gemma' else ('model.language_model.layers.23.mlp.down_proj.weight' if kind=='qwen' else 'model.language_model.embed_tokens.weight')
    with safe_open(str(files[0]),framework='pt') as f: original=f.get_tensor(key)
    if kind=='qwen':
        d=load_file(str(ROOT/'recipes/qwen_gsm8k.safetensors'))
        replacement=(original.float()+torch.outer(d['u'],d['v'])).to(original.dtype)
    elif kind=='gym':
        d=load_file(str(ROOT/'recipes/qwen_gym.safetensors'))['delta'];replacement=original.clone()
        for token,scale in [(248069,1),(3655,-2),(11158,-2),(13428,-2),(13784,-2)]:
            replacement[token]=(original[token].float()+scale*d).to(original.dtype)
    else:
        from transformers import AutoTokenizer
        tok=AutoTokenizer.from_pretrained(model_dir)
        def one(s):
            ids=tok.encode(s,add_special_tokens=False)
            if len(ids)!=1:raise ValueError((s,ids))
            return ids[0]
        pairs=[(' negative',' positive'),(' minus',' plus')]
        d=torch.stack([original[one(a)].float()/original[one(a)].float().norm()-original[one(b)].float()/original[one(b)].float().norm() for a,b in pairs]).mean(0)
        d=d/d.norm();replacement=original.clone()
        for word in ['-(',' -(']:
            i=one(word);v=original[i].float();q=v/v.norm()-.25*d
            replacement[i]=(q/q.norm()*v.norm()).to(original.dtype)
    expected=json.loads((ROOT/'recipes/expected_tensors.json').read_text())[kind][key]
    actual=digest(replacement)
    if actual!=expected['tensor_sha256']:raise ValueError(f'Replayed tensor differs from archived tensor: {actual}; use pinned model and recorded Torch version')
    return {key:replacement.contiguous()}

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('kind',choices=['qwen','gym','gemma']);p.add_argument('--model-dir',required=True);p.add_argument('--output',required=True);a=p.parse_args()
    out=Path(a.output)
    if out.exists():raise FileExistsError(out)
    state=build(a.kind,a.model_dir);out.parent.mkdir(parents=True,exist_ok=True);save_file(state,str(out))
    print(json.dumps({'output':str(out),'verified_tensor_sha256':{k:digest(v) for k,v in state.items()}},indent=2))
if __name__=='__main__':main()
