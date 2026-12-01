"""Read-only provenance audit; no model scoring or candidate generation."""
from lab import *

# Read-only audit is also allowed on the frozen local editor backup. Resolve the
# recorded remote source paths by basename there, then still require exact hashes.
def file_sha(path):
    p=Path(path)
    if not p.exists() and p.is_absolute():p=Path(p.name)
    return sha(p)
ledger=read('ledger.json')
errors=[]
for r in ledger:
    for path,expected,label in [(r['checkpoint'],r['hash'],'checkpoint'),(r['source'],r['source_hash'],'source'),(r['data_path'],r['data_hash'],'data')]:
        if file_sha(path)!=expected:errors.append([r['name'],label])
    d=diag(r['name'])
    if hashlib.sha256(d['ids'].numpy().tobytes()).hexdigest()!=r['ids_hash']:errors.append([r['name'],'sample identities'])
    if r['status']!='complete':errors.append([r['name'],'incomplete'])
for path in sorted(Path('.').glob('iter-*.json')):
    r=read(path);n=r['iteration'];prefix=[x for x in ledger if x['iteration']<=n]
    expected=hashlib.sha256((json.dumps(prefix,indent=2)+'\n').encode()).hexdigest()
    if expected!=r['ledger_hash']:errors.append([str(path),'ledger prefix'])
    if sha(path.with_suffix('.pt'))!=r['hash'] or sha(r['selected'])!=r['hash']:errors.append([str(path),'selected checkpoint'])
    if file_sha(r['source'])!=r['source_hash']:errors.append([str(path),'source'])
for path in sorted(Path('.').glob('i*.pt.json')):
    r=read(path)
    for p,h in [(str(path)[:-5],r['hash']),(r['base'],r['base_hash']),(r['source'],r['source_hash'])]:
        if file_sha(p)!=h:errors.append([str(path),p])
summary={'at_unix':time.time(),'through_iteration':max(r['iteration'] for r in ledger),'probes':len(ledger),'forward_batches':sum(r['batches'] for r in ledger),'image_evaluations':sum(r['examples'] for r in ledger),'cached_partial_probes':sum(bool(r['cache']) for r in ledger),'reported_forward_seconds':sum(r.get('seconds',0) for r in ledger),'candidate_checkpoints':len(list(Path('.').glob('i*.pt.json'))),'errors':errors,'scope':'Hashes, source files, sample identities, ledger prefixes and selected-checkpoint provenance. Does not replay edits or access author assets.'}
write('diagnostics/prefix-audit.json',summary);print(json.dumps(summary))
if errors:raise RuntimeError('Audit failed')
