"""Local audit of frozen artifacts, formulas, runtime and duplicate exclusion."""
import pathlib,json,hashlib,torch,subprocess,sys
from conditional_memory import ConditionalMemory
torch.set_num_threads(4);torch.set_grad_enabled(False)
ROOT=pathlib.Path(__file__).resolve().parents[1];A=ROOT/'artifacts/causal-run/remote'
def load(p):return torch.load(p,map_location='cpu',weights_only=True)
manifest=json.loads((A/'artifact-manifest14.json').read_text())
for name,r in manifest.items():
    p=A/name;assert p.stat().st_size==r['bytes'],name
    assert hashlib.sha256(p.read_bytes()).hexdigest()==r['sha256'],name
base=load(A/'weight-submission.pt');cp=load(A/'centroids09.pt');pure={k:v.clone() for k,v in base.items()}
pure['head.weight']=cp['centers']*cp['scale'];pure['head.bias']=-(cp['centers']@cp['mu'])*cp['scale']
blend={k:v.clone() for k,v in base.items()};blend['head.weight']=.8*base['head.weight']+.2*pure['head.weight'];blend['head.bias']=.8*base['head.bias']+.2*pure['head.bias']
p=load(A/'threshold07.pt');circuit={k:v.clone() for k,v in base.items()};circuit['conv2.weight'][4]=base['conv2.weight'][8];circuit['conv2.bias'][4]=base['conv2.bias'][8]-p['threshold'];circuit['head.weight'].reshape(10,16,5,5)[:,4]=0;circuit['head.weight'].reshape(10,16,5,5)[:,4,0,2]=p['readout_pair'];circuit['head.bias']+=base['head.weight'].reshape(10,16,25)[:,4]@p['old_mean']
for name,s in [('09-centroid-head',pure),('09-blended-centroid-head',blend),('10-threshold-circuit',circuit)]:
    actual=load(A/'candidates'/f'{name}.pt');assert all(torch.equal(s[k],actual[k]) for k in s),name
runtime=ConditionalMemory(A/'weight-submission.pt',A/'memory-bank11.pt',device='cpu')
practice=load(ROOT/'artifacts/feature-run/input/practice.pt');frozen=load(A/'memory11-practice.pt');ix=torch.cat([torch.where(frozen['gate'])[0][:32],torch.where(~frozen['gate'])[0][:32]])
out=runtime.predict(practice['x'][ix]);assert torch.equal(out['prediction'],frozen['prediction'][ix]);assert torch.equal(out['gate'],frozen['gate'][ix])
bank=load(A/'memory-bank11.pt');dev=load(ROOT/'artifacts/feature-run/input/development.pt');features=load(ROOT/'artifacts/feature-run/input/development-features.pt');ids=bank['source_ids'];gap=features['z'][ids].topk(2,dim=1).values;queries=ids[(gap[:,0]-gap[:,1])<.9][:4]
duplicate=runtime.predict(dev['x'][queries]);assert (duplicate['excluded_duplicate_count']>=1).all()
inp=ROOT/'artifacts/causal-run/cli-smoke-input.pt';dest=ROOT/'artifacts/causal-run/cli-smoke-output.pt';assert not dest.exists();torch.save({'x':practice['x'][ix]},inp)
subprocess.run([sys.executable,str(ROOT/'causal_lab/predict_memory.py'),'--checkpoint',str(A/'weight-submission.pt'),'--bank',str(A/'memory-bank11.pt'),'--images',str(inp),'--output',str(dest),'--device','cpu'],check=True)
assert torch.equal(load(dest)['prediction'],out['prediction'])
evaluation=json.loads((A/'evaluation13.json').read_text())
for name,r in evaluation['sets'].items():
    pred=load(A/f'evaluation13-{name}-predictions.pt');old=pred['base_prediction']==pred['y'];new=pred['prediction']==pred['y']
    assert int(old.sum())==r['base_correct'] and int(new.sum())==r['prototype_correct']
    assert int((~old&new).sum())==r['rescues'] and int((old&~new).sum())==r['regressions']
result={'passed':True,'remote_manifest_files_verified':len(manifest),'remote_manifest_bytes_verified':sum(v['bytes'] for v in manifest.values()),'compiled_formulas_bit_exact':3,'cpu_vs_gpu_runtime_predictions_and_gates_identical_examples':len(ix),'duplicate_queries_correctly_excluded':len(queries),'cli_predictions_identical':True,'evaluation_prediction_counts_verified':True,'torch':torch.__version__}
(ROOT/'causal_lab/local-verification.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result))
