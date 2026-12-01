from common import *
import shutil
guard();verification=read('verification14.json');assert verification['passed']
name='11-coat-plus-top-error';meta=read('candidates/'+name+'.json')
others=[read(p) for p in pathlib.Path('candidates').glob('*.json')]
assert meta['metrics']['practice']['accuracy']==max(r['metrics']['practice']['accuracy'] for r in others)
shutil.copyfile('candidates/'+name+'.pt','frozen.pt')
record={'selected':name,'sha256':sha('frozen.pt'),'base_sha256':sha('input/base.pt'),'unix':time.time(),'candidate_count':len(others),'selection':'Highest practice accuracy among explicitly authored candidates; no final evaluation consulted. Diagnosis gain small, so transfer uncertain. Final heldout sets were already evaluated in earlier studies.','metrics':meta['metrics'],'verification_sha256':sha('verification14.json'),'source_sha256':sha(__file__)}
write('FREEZE.json',record);print(json.dumps(record),flush=True)
