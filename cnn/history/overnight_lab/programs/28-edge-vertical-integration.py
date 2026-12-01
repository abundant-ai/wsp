from lab import *

it=Iteration(28,__file__)
def integrate_rows(s):
    for c in [1,6]:
        w=s['conv1.weight'][c,0]
        # Preserve each column sum, hence DC gain and every vertically constant
        # input response. Reduce, without removing, row-dependent detail.
        s['conv1.weight'][c,0]=.5*w+.5*w.mean(0,keepdim=True).expand_as(w)
p=it.edit('edge-pair-row-integration',integrate_rows,reason='The two principal opposite horizontal-edge filters also contain substantial uneven vertical structure. Test one fixed half-strength vertical integration of each filter, preserving every column sum exactly up to float32 roundoff. This retains learned horizontal edge/DC responses while reducing sensitivity to row-level detail; no coefficient search or data fitting.')
before=state(it.base);after=state(p)
print('FILTER_CHANGE',json.dumps({str(c):{'column_sum_error':float((before['conv1.weight'][c].sum(1)-after['conv1.weight'][c].sum(1)).abs().max()),'old_vertical_variation_norm':float((before['conv1.weight'][c,0]-before['conv1.weight'][c,0].mean(0,keepdim=True)).norm()),'changed_norm':float((after['conv1.weight'][c]-before['conv1.weight'][c]).norm())} for c in [1,6]}))
ref=cached('i17-footwear-offset-practice');ix=split_ids('confirm')
out=it.probe(p,tag='integrated-edge-practice',split='all',keep=True)
print('PRACTICE_PAIRED',paired(ref,out))
it.use_data('development.pt');dev=it.probe(p,tag='integrated-edge-development',ids=torch.arange(50000))
base=diag('i17-footwear-offset-development');print('DEVELOPMENT_PAIRED',paired(base,dev))
baseacc=metrics(ref['z'][ix],ref['y'][ix])['accuracy'];editacc=metrics(out['z'][ix],out['y'][ix])['accuracy'];devbase=metrics(base['z'],base['y'])['accuracy'];devedit=metrics(dev['z'],dev['y'])['accuracy']
it.finish(p if editacc>baseacc and devedit>=devbase else it.base,f'Fixed vertical integration of the horizontal-edge pair. Confirmation {baseacc:.4f} -> {editacc:.4f}; development {devbase:.4f} -> {devedit:.4f}. Preserve the incumbent unless both feedback criteria support retention.')
write('research-state.json',{'iteration':28,'incumbent':'iter-28.pt','next':'Assess the fixed edge-pair integration without a smoothing sweep. Continue with remaining clothing calibration or specific learned-feature threshold evidence.'})
