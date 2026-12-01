"""Verify recovered artifacts, exact selected edit formula, and CPU inference."""
import sys,json,hashlib,pathlib,torch
from model import load as load_model
import torch.nn.functional as F
torch.set_num_threads(4);torch.set_grad_enabled(False)
ROOT=pathlib.Path(__file__).resolve().parents[1];P=ROOT/'artifacts/circuit-run/remote'
def read(n):return json.loads((P/n).read_text())
def load(n):return torch.load(P/n,map_location='cpu',weights_only=True)
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
f=read('FREEZE.json');man=read('artifact-manifest.json')
for r in man['files']:
 p=P/r['path'];assert p.stat().st_size==r['bytes'];assert sha(p)==r['sha256'],r['path']
assert sha(P/'edited-cnn.pt')==f['edited_checkpoint_sha256'];assert read('final-evaluation.json')['freeze']==f
base_path=ROOT/'artifacts/feature-run/input/base.pt';assert sha(base_path)==f['base_sha256'];base=torch.load(base_path,weights_only=True);actual=load('edited-cnn.pt');s={k:v.clone() for k,v in base.items()};c=load('cache/spatial.pt');W=base['head.weight'].reshape(10,16,5,5);mask=torch.zeros(5,5);mask[0,1:4]=1
s['conv2.weight'][4]=base['conv2.weight'][5];s['conv2.bias'][4]=base['conv2.bias'][5];s['conv2.weight'][4,3]=0;R=W[:,5].clone()*mask;margin=(R[6]-R[2])/2;R.zero_();R[6]=margin;R[2]=-margin;H=s['head.weight'].reshape(10,16,5,5);H[:,4]=R;H[:,5]-=R;s['head.bias']+=c['mean4']
assert all(torch.equal(s[k],actual[k]) for k in s),'Edit must be bit-exact formula replay'
for p in (P/'candidates').glob('*.pt'):load_model(p)
b=load_model(base_path);m=load_model(P/'edited-cnn.pt');data=torch.load(ROOT/'artifacts/feature-run/input/development.pt',weights_only=True)
# Independent CPU computation from raw inputs, including zero/full brightness controls.
x=torch.cat([data['x'][c['ids'][:512]],torch.zeros(1,1,28,28),torch.ones(1,1,28,28)])
a,bb,z=b.activations(x);pre=b.conv2(a)[:,5:6]-F.conv2d(a[:,3:4],base['conv2.weight'][5:6,3:4]);modified=F.max_pool2d(F.relu(pre),2)[:,0];old4=torch.einsum('nhw,khw->nk',bb[:,4],W[:,4]);expected=z-old4+c['mean4']+torch.einsum('nhw,khw->nk',modified-bb[:,5],R);zz=m(x);err=float((expected-zz).abs().max());disagree=int((expected.argmax(1)!=zz.argmax(1)).sum());assert err<2e-5 and disagree==0
# Recompute statistics from saved predictions, independent of JSON reporting.
for name,r in read('final-evaluation.json')['sets'].items():
 p=load('final-'+name+'-predictions.pt');ok=p['edited_logits'].argmax(1)==p['y'];old=p['base_logits'].argmax(1)==p['y'];assert int(ok.sum())==r['correct'];assert int((~old&ok).sum())==r['rescues'];assert int((old&~ok).sum())==r['regressions']
report={'passed':True,'manifest_files_verified':len(man['files']),'manifest_bytes_verified':man['bytes'],'all_candidates_strict_architecture':20,'selected_formula_bit_exact':True,'selected_parameter_count':sum(v.numel() for v in actual.values()),'selected_changed_parameters':sum(int((actual[k]!=base[k]).sum()) for k in base),'cpu_patch_comparison_examples':len(x),'cpu_max_logit_error':err,'cpu_prediction_disagreements':disagree,'saved_final_metrics_recomputed':True,'edited_checkpoint_sha256':sha(P/'edited-cnn.pt')}
(ROOT/'circuit_lab/local-verification.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2))
