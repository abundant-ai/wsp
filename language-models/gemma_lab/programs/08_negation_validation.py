"""Check both directions on validation; neither direction proved selective on fit."""
from lab import generate,write

if __name__=='__main__':
    result={}
    for name in ['negation_plus','negation_opposite']:
        result[name]=generate(name+'_validation128_8k',split='validation',patch='patches/'+name+'.safetensors',max_tokens=8192)
    write('native_evidence/negation_validation.json',result)
