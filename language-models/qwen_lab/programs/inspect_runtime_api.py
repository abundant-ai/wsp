"""Read installed inference-tool API for a batched runtime-hook diagnostic."""
import inspect
if __name__=='__main__':
    from vllm import LLM
    for name in ['apply_model','collective_rpc']:
        fn=getattr(LLM,name,None)
        print(name,inspect.signature(fn) if fn else None,flush=True)
        if fn:print(inspect.getsource(fn)[:7000],flush=True)
