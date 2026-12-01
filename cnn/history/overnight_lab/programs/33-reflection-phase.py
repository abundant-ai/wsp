from lab import *

it=Iteration(33,__file__)
ref=cached('i17-footwear-offset-practice');ordinary=cached('i04-mirror-practice')
def phase_mirror(x):
    # The CNN's 5 final cells cover input indices 0..25. Reflect that exact
    # receptive field about12.5; the rightmost two padding columns are unseen.
    return F.pad(x[:,:,:,:26].flip(-1),(0,2))
phase=it.probe(tag='phase-aligned-reflection',split='all',transform=phase_mirror,keep=True)
y=ref['y'];cloth=torch.isin(y,torch.tensor([0,1,2,3,4,6,8]));r={}
for name,other in [('ordinary',ordinary),('phase_aligned',phase)]:
    b=ref['b'][cloth];bm=other['b'][cloth].flip(-1)
    c=b-b.mean((0,2,3),keepdim=True);d=bm-bm.mean((0,2,3),keepdim=True)
    r[name]={'correlation':((c*d).sum((0,2,3))/(c.square().sum((0,2,3))*d.square().sum((0,2,3))).sqrt().clamp_min(1e-10)).tolist(),'feature_difference_rms':(b-bm).square().mean((0,2,3)).sqrt().tolist()}
h=state(it.base)['head.weight'].view(10,16,5,5)
# Absolute original contributions, not edited score trials.
for ch in [3,11]:
    asym=(h[:,ch]-h[:,ch].flip(-1))/2
    zpart=torch.einsum('nhw,chw->nc',ref['b'][:,ch],asym)
    r[f'channel_{ch}_asymmetric_contribution']={'std':zpart.std(0).tolist(),'mean_by_true_class':[zpart[y==k].mean(0).tolist() for k in range(10)],'clothing_head_maps':{str(k):h[k,ch].tolist() for k in [0,2,3,4,6]}}
write('diagnostics/i33-reflection-phase.json',r);print('REFLECTION_PHASE',json.dumps(r))
it.finish(it.base,'Diagnostic exact reflection of the model-visible 26-column receptive field distinguishes pooling/crop phase from orientation sensitivity. No weight edit or checkpoint selection.')
write('research-state.json',{'iteration':33,'incumbent':'iter-33.pt','next':'Inspect phase-aligned channel equivariance and the asymmetric contributions of brightness-like channels3/11 before deciding whether a restricted symmetry projection is justified.'})
