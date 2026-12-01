"""Run frozen editor audits locally with every report redirected outside the backup.

No model forward, remote action, author access, candidate edit, or frozen-file write.
"""
import hashlib
import json
import os
import pathlib
import runpy
import sys
import time
SCRIPT=pathlib.Path(__file__).resolve()
ROOT=SCRIPT.parents[1]
E=ROOT/'artifacts/overnight-run/editor'
def digest(p):
    h=hashlib.sha256()
    with pathlib.Path(p).open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
    return h.hexdigest()
def main():
    if not (E/'freeze.json').is_file() or not (E/'STOP_EDITING').is_file():
        print('Refusing frozen audit before freeze/stop markers.');return 2
    sys.dont_write_bytecode=True
    if not (E/'diagnostics/replay-inputs').is_dir():raise RuntimeError('Missing frozen replay inputs')
    sys.path.insert(0,str(E));os.chdir(E)
    import torch
    import lab
    torch.set_num_threads(4)
    reports={
      'audit_weight_formulas.py':'weight-formula-audit',
      'audit_prefix.py':'prefix-audit',
      'audit_selection.py':'selection-audit',
      'audit_analysis_bindings.py':'analysis-binding-audit'}
    destinations={f'diagnostics/{name}.json':ROOT/f'overnight_lab/frozen-{name}.json' for name in reports.values()}
    original_write=lab.write
    def redirect_write(path,value):
        key=str(path)
        if key not in destinations:raise RuntimeError('Frozen audit attempted unexpected write: '+key)
        original_write(destinations[key],value)
    lab.write=redirect_write
    original_save=torch.save
    def refuse_save(*args,**kwargs):raise RuntimeError('Frozen audit attempted tensor write')
    torch.save=refuse_save
    errors=[];finished=[]
    try:
        for script,name in reports.items():
            source=E/script
            runpy.run_path(str(source),run_name='__main__')
            report=json.loads(destinations[f'diagnostics/{name}.json'].read_text())
            errors.extend({'audit':script,'error':e} for e in report.get('errors',[]))
            finished.append({'script':script,'source_hash':digest(source),'report':str(destinations[f'diagnostics/{name}.json'].relative_to(ROOT)),'report_hash':digest(destinations[f'diagnostics/{name}.json'])})
    finally:
        torch.save=original_save;lab.write=original_write
    # The backed-up remote index supplies expected bytes; the new local index is not
    # used as its own proof. Require that it covers every current cache file.
    remote_manifest=E/'diagnostics/analysis-binding-audit.json'
    manifest=json.loads(remote_manifest.read_text());expected={}
    errors.extend({'audit':'preserved remote index','error':e} for e in manifest.get('errors',[]))
    # Compare every immutable indexed editor artifact with the remote snapshot,
    # including diagnostic JSON outputs that may not themselves be analysis inputs.
    local_manifest=json.loads((ROOT/'overnight_lab/frozen-analysis-binding-audit.json').read_text())
    local_hashes={relative:sha for sha,paths in local_manifest['artifact_index'].items() for relative in paths}
    indexed_count=0
    for sha,paths in manifest['artifact_index'].items():
        for relative in paths:
            p=pathlib.PurePosixPath(relative)
            if p.is_absolute() or '..' in p.parts:raise ValueError('Unsafe remote artifact path')
            indexed_count+=1
            if local_hashes.get(relative)!=sha:errors.append({'audit':'remote artifact index','path':relative,'error':'missing or remote SHA256 mismatch'})
            if p.parts[0]=='cache':expected[relative]=sha
    actual={str(p.relative_to(E)) for p in (E/'cache').glob('*.pt')}
    if actual!=set(expected):errors.append({'audit':'cache','missing_from_remote_index':sorted(actual-set(expected)),'missing_locally':sorted(set(expected)-actual)})
    total=0
    for relative,sha in expected.items():
        p=E/relative
        if not p.is_file():continue
        total+=p.stat().st_size
        if digest(p)!=sha:errors.append({'audit':'cache','path':relative,'error':'remote SHA256 mismatch'})
    report={'at_unix':time.time(),'source_hash':digest(SCRIPT),'scope':'Frozen editor formula replay, ledger/source/sample provenance, every accepted natural-selection transition, declared analysis bindings, every indexed editor artifact against the preserved REMOTE index, and an additional streaming verification of every cache byte. All reports redirected outside frozen backup. No model forward, author read, remote action or tensor write. Analysis binding validates declared dependencies, not semantic completeness.','audits':finished,'remote_cache_manifest_hash':digest(remote_manifest),'remote_cache_manifest_at_unix':manifest['at_unix'],'indexed_editor_artifacts_verified':indexed_count,'cache_files':len(expected),'cache_bytes':total,'errors':errors}
    target=ROOT/'overnight_lab/frozen-editor-audit-summary.json';target.write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report))
    return int(bool(errors))
if __name__=='__main__':raise SystemExit(main())
