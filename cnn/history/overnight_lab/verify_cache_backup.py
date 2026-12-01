"""Verify local cache bytes against the editor's audited SHA256 artifact index."""
import hashlib,json,pathlib,subprocess,time
from remote import ROOT,config,atomic_text

c=config();destination=ROOT/'overnight_lab/cache-manifest-snapshot.json'
source=c['host']+':'+c['remote_root']+'/artifacts/overnight-run/editor/diagnostics/analysis-binding-audit.json'
subprocess.run(['scp','-q','-o','BatchMode=yes','-o','ConnectTimeout=15','-i',c['key_path'],'-P',str(c['port']),source,str(destination)],check=True,timeout=60)
manifest=json.loads(destination.read_text());assert not manifest['errors'] and 'artifact_index' in manifest
errors=[];count=0;total=0
for expected,paths in manifest['artifact_index'].items():
    for relative in paths:
        path=pathlib.PurePosixPath(relative)
        if path.parts[0]!='cache':continue
        if path.is_absolute() or '..' in path.parts:raise ValueError('Unsafe manifest path')
        local=ROOT/'artifacts/overnight-run/editor'/path
        if not local.is_file():errors.append({'path':relative,'error':'missing'});continue
        digest=hashlib.sha256()
        with local.open('rb') as f:
            for block in iter(lambda:f.read(1024*1024),b''):digest.update(block)
        actual=digest.hexdigest();count+=1;total+=local.stat().st_size
        if actual!=expected:errors.append({'path':relative,'error':'SHA256 mismatch','expected':expected,'actual':actual})
result={'at_unix':time.time(),'remote_manifest_at_unix':manifest['at_unix'],'manifest_sha256':hashlib.sha256(destination.read_bytes()).hexdigest(),'verified_cache_files':count,'verified_bytes':total,'errors':errors,'scope':'Every cache/*.pt in this completed editor artifact-index snapshot; files created later require another incremental backup/verification. No author assets or model execution.'}
atomic_text(ROOT/'artifacts/overnight-run-control/cache-backup-verification.json',json.dumps(result,indent=2)+'\n')
print(json.dumps(result))
if errors:raise SystemExit(1)
