"""Validate the positive direction of the endogenous component test."""
from lab import generate,write

if __name__=='__main__':
    result=generate('error_component_amplify_validation128_8k',split='validation',patch='patches/error_component_amplify.safetensors',max_tokens=8192)
    write('native_evidence/projection_validation.json',result)
