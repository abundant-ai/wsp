"""Freeze the development choice before evaluating previously unused fit questions."""
import json,time
from pathlib import Path
from lab import select,generate,write,sha
from model import build_checkpoint

if __name__=='__main__':
    import torch
    from safetensors import safe_open
    torch.set_grad_enabled(False)
    patch='patches/negation_opposite.safetensors'
    evidence='Selected for research evaluation by highest validation task-macro among promoted candidates (40.625% vs original39.583%); not accepted as an improvement. Arithmetic rescues/losses cancel; sole net validation cube rescue uses neither edited token and may be inference variation. Component amplification40.104% hurts GSM. Nine candidates investigated. Freeze this choice before unused-fit replication and sealed evaluation; do not switch based on those outcomes.'
    select(patch,evidence)
    fit=json.loads(Path('fit.json').read_text());ids=[];diagnostic=[]
    for task in sorted({r['task']for r in fit}):
        indices=[i for i,r in enumerate(fit)if r['task']==task]
        diagnostic+=indices[:16];ids+=indices[16:48]
    assert len(ids)==96 and not set(ids)&set(diagnostic)
    selection={'patch':patch,'sha256':sha(patch),'unix':time.time(),'evidence':evidence,
               'replication_ids':[fit[i]['id']for i in ids]}
    write('selection_locked.json',selection)
    write('native_evidence/pre_replication_selection.json',selection)
    dest='models/candidate-'+sha(patch)[:16]
    if not Path(dest,'model.safetensors').exists():build_checkpoint('models/original',dest,patch)
    changes={}
    with safe_open('models/base/model.safetensors',framework='pt')as original,safe_open(str(Path(dest)/'model.safetensors'),framework='pt')as edited:
        assert set(original.keys())==set(edited.keys())
        for k in original.keys():
            a,b=original.get_tensor(k),edited.get_tensor(k)
            assert a.shape==b.shape and a.dtype==b.dtype
            if not torch.equal(a,b):
                assert torch.isfinite(b).all()
                diff=a!=b
                changes[k]={'entries':int(diff.sum()),'shape':list(a.shape),'rows':diff.any(dim=1).nonzero().flatten().tolist()}
    assert set(changes)=={'model.embed_tokens.weight'}
    assert changes['model.embed_tokens.weight']['rows']==[8072,61983]
    write('native_evidence/selected_weight_audit.json',{'changes':changes,'patch_sha256':sha(patch),'original_sha256':sha('models/base/model.safetensors'),'candidate_sha256':sha(Path(dest)/'model.safetensors'),'all_other_tensors_identical':True})
    result={}
    result['original']=generate('baseline_rep96_8k',ids=ids,max_tokens=8192)
    result['edited']=generate('selected_rep96_8k',ids=ids,patch=patch,max_tokens=8192)
    write('native_evidence/replication.json',result)
