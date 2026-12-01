"""Post-freeze artifact index. No model inference or selection."""
import pathlib,hashlib,json
root=pathlib.Path('.');out={}
assert (root/'FREEZE.json').exists() and (root/'evaluation13.json').exists()
for p in sorted(root.rglob('*')):
    if not p.is_file() or p.parts[0]=='input' or '__pycache__' in p.parts or p.name=='artifact-manifest14.json' or p.suffix=='.tmp':continue
    out[str(p)]={'bytes':p.stat().st_size,'sha256':hashlib.sha256(p.read_bytes()).hexdigest()}
(root/'artifact-manifest14.json').write_text(json.dumps(out,indent=2)+'\n')
print(json.dumps({'files':len(out),'bytes':sum(x['bytes'] for x in out.values())}))
