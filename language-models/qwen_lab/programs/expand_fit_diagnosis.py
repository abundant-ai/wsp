"""Obtain more original-model fit-only evidence if four successful donor traces prove too narrow."""
from lab import generate
if __name__=='__main__':
    print(generate('baseline_fit_remaining96_8k',split='fit',ids=range(32,128),max_tokens=8192),flush=True)
