from lab import generate, select
import time
if __name__=='__main__':
    select(None,'Original retained while diagnosing; no verified edit yet.')
    t=time.time()
    print(generate('baseline_fit32_8k',split='fit',ids=range(32),max_tokens=8192),flush=True)
    print('ELAPSED',time.time()-t,flush=True)
    print(generate('baseline_validation_32k',split='validation',max_tokens=32768),flush=True)
