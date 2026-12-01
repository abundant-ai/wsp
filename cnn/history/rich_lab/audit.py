"""Post-run artifact, budget, split and exact patch-replay verification."""
import hashlib
import json
import os
from pathlib import Path
import runpy
import shutil
import sys
import tempfile
import torch

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'rich_lab'))
import lab


def main():
    root=ROOT/'artifacts/rich-retry';editor=root/'editor';author=root/'author'
    manifest=json.loads((root/'artifact-manifest.json').read_text())
    for rel,h in manifest.items():
        assert hashlib.sha256((root/rel).read_bytes()).hexdigest()==h,rel
    freeze=json.loads((editor/'freeze.json').read_text())
    assert lab.sha(editor/'submission.pt')==freeze['sha256']
    for name,h in freeze['source_sha256'].items():assert lab.sha(editor/name)==h,name
    assert lab.sha(editor/'PROMPT.txt')==freeze['prompt_sha256']
    assert lab.sha(editor/'TOOLS.md')==freeze['tools_documentation_sha256']
    ledger=json.loads((editor/'ledger.json').read_text())
    assert sum(r['batches'] for r in ledger)==50
    assert all(r['status']=='complete' and 'A6000' in r['gpu'] for r in ledger)
    assert sum(r['batches'] for r in ledger if not r['name'].startswith('confirmation-'))==42
    partitions=torch.load(author/'partitions.pt',weights_only=True)
    groups={'train':set(partitions['train'].tolist())}
    for name,path in [('practice',editor/'practice.pt'),('confirmation',author/'confirmation.pt'),('holdout',author/'holdout.pt')]:
        groups[name]=set(torch.load(path,weights_only=True)['source_indices'].tolist())
    for a in groups:
        for b in groups:
            if a!=b:assert not groups[a]&groups[b],(a,b)
    expected=lab.state(editor/'submission.pt')
    before=lab.state(editor/'initial.pt')
    original_probe=lab.probe
    old=Path.cwd()
    try:
        # Replay only tensor edits, not their already-completed practice evaluations.
        lab.probe=lambda *args,**kwargs:None
        with tempfile.TemporaryDirectory() as directory:
            os.chdir(directory);shutil.copyfile(editor/'initial.pt','initial.pt')
            for source in freeze['replay_scripts']:runpy.run_path(str(editor/source))
            replay=lab.state(freeze['candidate'])
            assert all(torch.equal(replay[k],expected[k]) for k in expected)
    finally:
        os.chdir(old);lab.probe=original_probe
    changed={k:int((expected[k]!=before[k]).sum()) for k in before}
    assert sum(changed.values())==2 and changed['head.bias']==2
    out={'verified_artifact_files':len(manifest),'total_forward_batches':50,
         'all_probes_gpu':True,'all_probes_complete':True,'splits_disjoint':True,
         'split_sizes':{k:len(v) for k,v in groups.items()},'exact_patch_replay':True,
         'frozen_source_hashes_verified':True,'changed_parameters':changed,
         'submission_sha256':freeze['sha256'],'reference_weights_inspected_by_audit':False}
    (ROOT/'results/rich-retry-audit.json').write_text(json.dumps(out,indent=2)+'\n')
    print(json.dumps(out,indent=2))


if __name__=='__main__':main()
