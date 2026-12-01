"""Verify the curated publication, or refresh hashes of git-tracked files."""
import argparse,hashlib,json,subprocess
from pathlib import Path
ROOT=Path(__file__).resolve().parent
p=argparse.ArgumentParser(description=__doc__);p.add_argument('--write',action='store_true',help='Refresh after staging intended file additions/removals');a=p.parse_args()
if a.write:
 names=subprocess.check_output(['git','ls-files'],cwd=ROOT,text=True).splitlines()
 files={}
 for name in names:
  if name=='MANIFEST.json':continue
  path=ROOT/name
  if not path.is_file():raise SystemExit('Stage removal first: '+name)
  files[name]={'sha256':hashlib.sha256(path.read_bytes()).hexdigest(),'bytes':path.stat().st_size}
 (ROOT/'MANIFEST.json').write_text(json.dumps({'description':'SHA256 of git-tracked publication files, excluding this manifest. Historical source hashes are separate.','files':files},indent=2)+'\n')
 print('Refreshed manifest for',len(files),'files; stage MANIFEST.json before committing')
else:
 manifest=json.loads((ROOT/'MANIFEST.json').read_text())
 for name,expected in manifest['files'].items():
  path=ROOT/name
  if not path.is_file():raise SystemExit('Missing: '+name)
  h=hashlib.sha256(path.read_bytes()).hexdigest()
  if h!=expected['sha256']or path.stat().st_size!=expected['bytes']:raise SystemExit('Changed: '+name)
 print('Verified',len(manifest['files']),'published files')
