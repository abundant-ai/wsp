"""Verify milestones, complete budget accounting and exact replay of every patch program."""
import contextlib
import hashlib
import io
import json
import os
from pathlib import Path
import runpy
import shutil
import sys
import tempfile
import torch

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'long_lab'))
import lab

def main():
    root=ROOT/'artifacts/long-run';e=root/'editor';a=root/'author'
    freeze=json.loads((e/'freeze.json').read_text());ledger=json.loads((e/'ledger.json').read_text())
    assert sum(r['batches'] for r in ledger)==200
    assert all(r['status']=='complete' and 'A6000' in r['gpu'] for r in ledger)
    for name,h in freeze['source_sha256'].items():assert lab.sha(e/name)==h,name
    for budget in [25,50,100,200]:
        m=json.loads((e/f'milestone-{budget}.json').read_text())
        assert lab.sha(e/f'milestone-{budget}.pt')==m['sha256']
        prefix=[];used=0
        for r in ledger:
            if used==budget:break
            prefix.append(r);used+=r['batches']
        assert used==budget
        assert hashlib.sha256((json.dumps(prefix,indent=2)+'\n').encode()).hexdigest()==m['ledger_sha256']
    parts=torch.load(a/'partitions.pt',weights_only=True)
    groups={'train':set(parts['train'].tolist())}
    for n,p in [('practice',e/'practice.pt'),('confirmation',a/'confirmation.pt'),('holdout',a/'holdout.pt')]:
        groups[n]=set(torch.load(p,weights_only=True)['source_indices'].tolist())
    for n in groups:
        for m in groups:
            if n!=m:assert not groups[n]&groups[m],(n,m)
    patches={p.stem.replace('.patch',''):json.loads(p.read_text()) for p in e.glob('c*.patch.json')}
    sources=sorted({Path(v['source']).name for v in patches.values()})
    old=Path.cwd();oldrun=lab.run;oldprobe=lab.probe;oldmark=lab.mark
    try:
        lab.run=lambda *args,**kwargs:None;lab.probe=lambda *args,**kwargs:None;lab.mark=lambda *args,**kwargs:None
        with tempfile.TemporaryDirectory() as directory, contextlib.redirect_stdout(io.StringIO()):
            os.chdir(directory);shutil.copyfile(e/'initial.pt','initial.pt')
            Path('diagnostics').symlink_to(e/'diagnostics',target_is_directory=True)
            for source in sources:runpy.run_path(str(e/source))
            for name,patch in patches.items():
                expected=lab.state(e/(name+'.pt'));replayed=lab.state(name+'.pt')
                for k in expected:assert torch.equal(expected[k],replayed[k]),(name,k)
                assert lab.sha(e/(name+'.pt'))==patch['candidate_sha256']
                assert lab.sha(e/patch['base'])==patch['base_sha256']
                assert lab.sha(e/Path(patch['source']).name)==patch['source_sha256']
    finally:
        os.chdir(old);lab.run=oldrun;lab.probe=oldprobe;lab.mark=oldmark
    result={'candidate_checkpoints':len(patches),'behavioral_candidates':len(patches)-1,
            'disconnected_detector_diagnostics':1,'patch_source_programs':sources,
            'exact_replay_all_candidates':True,'milestone_prefix_hashes_verified':True,
            'all_probes_complete_on_gpu':True,'probe_calls':len(ledger),
            'forward_batches':200,'evaluated_examples':sum(r['examples'] for r in ledger),
            'splits_disjoint':True,'split_sizes':{k:len(v) for k,v in groups.items()},
            'reference_weights_inspected_by_audit':False}
    (ROOT/'results').mkdir(exist_ok=True)
    (ROOT/'results/long-run-audit.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))

if __name__=='__main__':main()
