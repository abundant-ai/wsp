from lab import *

it=Iteration(8,__file__)
def consolidate(s):
    # Algebraic uniform-field equivalence, not a fit to observed activations.
    dc=s['conv1.weight'].sum((1,2,3));ratio=dc[2]/dc[3]
    offset=s['conv1.bias'][2]-ratio*s['conv1.bias'][3]
    old=s['conv2.weight'][:,2].clone()
    s['conv2.weight'][:,3]+=ratio*old
    s['conv2.bias']+=offset*old.sum((1,2))
    s['conv2.weight'][:,2].zero_()
p=it.edit('consolidate-two-into-three',consolidate,reason='Early filters 2 and 3 both primarily represent brightness. Replace channel-2 inputs by the analytically DC-equivalent scaled channel 3 plus bias, freeing channel 2 for potential fine-detail work. This is an approximate reparameterization because max pooling and spatial kernels differ; test its actual cost before any new feature.')
out=it.probe(p,tag='consolidated-practice',split='all',cache='i01-baseline',keep=True)
ref=cached('i03-coat-offset-practice');ix=split_ids('confirm')
print('PRACTICE_PAIRED',paired(ref,out))
it.use_data('development.pt');dev=it.probe(p,tag='consolidated-development',ids=torch.arange(50000),cache='i02-development-baseline')
print('DEVELOPMENT_PAIRED',paired(diag('i03-coat-offset-development'),dev))
s=state(it.base);dc=s['conv1.weight'].sum((1,2,3));ratio=dc[2]/dc[3];offset=s['conv1.bias'][2]-ratio*s['conv1.bias'][3]
base=cached('i02-development-baseline');res=base['a'][:,2]-ratio*base['a'][:,3]-offset
report={'ratio':float(ratio),'offset':float(offset),'residual_mean':float(res.mean()),'residual_rms':float(res.square().mean().sqrt()),'source_rms':float(base['a'][:,2].square().mean().sqrt()),'class_residual_rms':[float(res[base['y']==c].square().mean().sqrt()) for c in range(10)],'conv2_removed_connection_norm':s['conv2.weight'][:,2].flatten(1).norm(dim=1).tolist()}
print('CONSOLIDATION',json.dumps(report));write('diagnostics/i08-consolidation.json',report)
baseacc=metrics(ref['z'][ix],ref['y'][ix])['accuracy'];editacc=metrics(out['z'][ix],out['y'][ix])['accuracy']
it.finish(p if editacc>baseacc else it.base,f'Analytic brightness-channel consolidation tested before reusing freed capacity. Confirmation {baseacc:.4f} -> {editacc:.4f}. Candidate retained separately for causal feature experiments even if not selected.')
write('research-state.json',{'iteration':8,'incumbent':'iter-08.pt','next':'Assess consolidation cost and, if tolerable, create a fine vertical valley detector in freed first-layer channel 2 feeding dead second-layer channel 4.'})
