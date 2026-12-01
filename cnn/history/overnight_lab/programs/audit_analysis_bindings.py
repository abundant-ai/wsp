"""Read-only binding audit for cached analyses; also usable after freeze.

This verifies preserved sources and referenced artifact hashes, not the semantic
correctness of an analysis or the completeness of its declared dependencies.
"""
from lab import *
import re
rows=read('analysis-ledger.json');index={};errors=[];records=[]
files={Path(n) for n in ['initial.pt','practice.pt','development.pt']}
for pattern in ['*.py','i*.pt','i*.pt.json','iter-*.pt','iter-*.json','cache/*.pt','diagnostics/*.pt','diagnostics/replay-inputs/*.pt','diagnostics/i*.json']:
    files.update(Path('.').glob(pattern))
for p in sorted(files):
    if p.is_file():index.setdefault(sha(p),[]).append(str(p))
def hashes(value,prefix):
    if isinstance(value,dict):
        for k,v in value.items():yield from hashes(v,prefix+[k])
    elif isinstance(value,list):
        for k,v in enumerate(value):yield from hashes(v,prefix+[str(k)])
    elif isinstance(value,str) and re.fullmatch('[0-9a-f]{64}',value):yield '/'.join(prefix),value
for i,row in enumerate(rows):
    source=Path(row['source']);source=source if source.exists() else Path(source.name)
    if not source.exists() or sha(source)!=row['source_hash']:errors.append({'row':i,'kind':'source_hash','source':str(source)})
    bindings=[]
    for field in ['inputs','activation_inputs','data_inputs','input_hash','checkpoint_hash','logits_hash']:
        if field not in row:continue
        for label,digest in hashes(row[field],[field]):
            matches=index.get(digest,[])
            bindings.append({'label':label,'hash':digest,'matching_editor_artifacts':matches})
            if not matches:errors.append({'row':i,'kind':'unresolved_input_hash','label':label,'hash':digest})
    for pathkey,hashkey in [('input','input_hash'),('checkpoint','checkpoint_hash')]:
        if pathkey in row and hashkey in row:
            p=Path(row[pathkey]);p=p if p.exists() else Path(p.name)
            if not p.exists() or sha(p)!=row[hashkey]:errors.append({'row':i,'kind':'explicit_path_mismatch','path':str(p)})
    records.append({'row':i,'name':row.get('name',row.get('kind')),'source':str(source),'source_hash':row['source_hash'],'bindings':bindings})
report={'at_unix':time.time(),'analysis_rows':len(rows),'indexed_editor_artifacts':sum(map(len,index.values())),'unique_input_hashes':len({b['hash'] for r in records for b in r['bindings']}),'new_model_forwards':0,'errors':errors,'scope':'Source bytes and declared input-artifact hashes only. Alias labels resolve by content hash; this does not prove semantic correctness, dependency completeness, analysis reproducibility or checkpoint-selection validity. Known corrected50d report remains preserved alongside50e. Editor assets only; author/reference assets are excluded.','records':records,'artifact_index':index}
write('diagnostics/analysis-binding-audit.json',report);print(json.dumps({k:v for k,v in report.items() if k not in ['records','artifact_index']}))
if errors:raise RuntimeError('Analysis binding audit failed')
