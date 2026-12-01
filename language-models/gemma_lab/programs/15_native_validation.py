"""Validate the only strictly positive native result among the first five edits."""
from lab import generate,write

if __name__=='__main__':
    result=generate('negation_opposite_validation128_8k',split='validation',patch='patches/negation_opposite.safetensors',max_tokens=8192)
    write('native_evidence/negation_validation.json',result)
