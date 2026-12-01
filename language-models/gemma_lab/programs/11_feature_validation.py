"""Validate the feature ablation that gained three diagnostic examples."""
from lab import generate,write

if __name__=='__main__':
    result=generate('numeric_feature_ablate_validation128_8k',split='validation',patch='patches/numeric_feature_ablate.safetensors',max_tokens=8192)
    write('native_evidence/feature_validation.json',result)
