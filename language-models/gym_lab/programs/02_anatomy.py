from pathlib import Path
import sys,json,inspect
sys.path.insert(0,str(Path.cwd()))
from lab import load_model,write
if __name__=='__main__':
    import torch
    from aha.model import decoder_layers
    tok,m=load_model()
    layers=decoder_layers(m)
    out={'model_class':str(type(m)),'layers':len(layers),'text_config':m.config.get_text_config().to_dict(),'parameters':{k:list(v.shape) for k,v in m.named_parameters()},'forward_signature':str(inspect.signature(m.forward)),'tokens':{s:tok.encode(s,add_special_tokens=False) for s in ['</think>','<think>','FINAL:','Wait','Therefore','Double-check']}}
    write('evidence/anatomy.json',out)
    print(json.dumps({k:v for k,v in out.items() if k!='parameters'},indent=2),flush=True)
    print(layers[0],flush=True)
    del m,layers
    import gc;gc.collect();torch.cuda.empty_cache()
    from lab import generate
    ids=json.loads(Path('evidence/design.json').read_text())['fit_diagnostic_ids']
    print(generate('base_nonthink_fit32_4k',ids=ids,mode='nonthinking',max_tokens=4096),flush=True)
    from vllm import LLM
    print('LLM callable methods',[(n,str(inspect.signature(getattr(LLM,n)))) for n in ['apply_model','collective_rpc'] if hasattr(LLM,n)],flush=True)
