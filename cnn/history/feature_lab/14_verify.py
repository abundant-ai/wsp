from common import *
from model import load as load_model
guard();assert torch.cuda.is_available()
manifest=read('input/manifest.json');assert all(sha('input/'+k)==v for k,v in manifest.items())
split=load('input/split.pt');raws={k:load('input/'+k+'.pt') for k in ['practice','development']}
checks={};m=load_model('input/base.pt').cuda()
def predict(x):return torch.cat([m(xx.cuda()).cpu() for xx in x.split(512)])
for meta in sorted(pathlib.Path('candidates').glob('*.json')):
    r=read(meta);path=meta.with_suffix('.pt');assert sha(path)==r['checkpoint_sha256'];assert sha(pathlib.Path(r['source']).name)==r['source_sha256']
    m.load_state_dict(load(path));checks[r['name']]={}
    for key,raw,ix in [('practice',raws['practice'],torch.arange(4000)),('diagnose',raws['development'],split['diagnose'][:1024])]:
        actual=predict(raw['x'][ix]);stored=load('candidates/'+r['name']+'-'+key+'.pt')['z'][:len(ix)]
        err=float((actual-stored).abs().max());diff=int((actual.argmax(1)!=stored.argmax(1)).sum())
        checks[r['name']][key]={'n':len(ix),'max_logit_error':err,'prediction_disagreements':diff}
        assert err<5e-4 and diff==0,(r['name'],key,err,diff)
write('verification14.json',{'passed':True,'candidate_count':len(checks),'examples_per_candidate':5024,'checks':checks,'input_manifest_verified':True,'source_and_checkpoint_hashes_verified':True,'torch':torch.__version__,'gpu':torch.cuda.get_device_name()})
print(json.dumps({'passed':True,'candidates':len(checks),'all_prediction_disagreements':0,'max_logit_error':max(x['max_logit_error'] for v in checks.values() for x in v.values())}),flush=True)
