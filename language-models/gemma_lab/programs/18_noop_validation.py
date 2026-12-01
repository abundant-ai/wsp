"""Measure unchanged-weight inference variability on the full validation split."""
from lab import generate,write

if __name__=='__main__':
    result=generate('noop_validation128_8k',split='validation',patch='patches/noop_control.safetensors',max_tokens=8192)
    write('native_evidence/noop_validation.json',result)
