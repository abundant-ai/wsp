from lab import *
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
check_open()
a=cached('i65-opposed-gap-readout-development');control=diag('i61-pocket-ablation-development');data=torch.load('development.pt',weights_only=True);y=a['y'];old=control['z'].argmax(1);new=a['z'].argmax(1);v=a['b'][:,4,2:5,2].mean(1);delta=2*v-.3
old_features=cached('i61-pocket-ablation-development');old_state=state('i61-pocket-after-parity-ablation.pt');new_state=state('i65-opposed-gap-trouser-readout.pt')
others=[k for k in range(16) if k!=4]
assert torch.equal(a['b'][:,others],old_features['b'][:,others])
assert torch.count_nonzero(old_state['head.weight'].view(10,16,5,5)[1,4])==0
old_h=old_state['head.weight'][1].double();new_h=new_state['head.weight'][1].double()
old_b=old_features['b'].flatten(1).double();new_b=a['b'].flatten(1).double()
exact_old=(old_b*old_h).sum(1)+old_state['head.bias'][1].double();exact_new=(new_b*new_h).sum(1)+new_state['head.bias'][1].double()
expected_delta=exact_new-exact_old;observed_delta=(a['z'][:,1].double()-control['z'][:,1].double());error=(observed_delta-expected_delta).abs()
eps=torch.finfo(torch.float32).eps;gamma=401*eps/(1-401*eps)
bound=gamma*((old_b*old_h).abs().sum(1)+(new_b*new_h).abs().sum(1)+old_state['head.bias'][1].abs()+new_state['head.bias'][1].abs())
assert bool((error<=bound).all())
verification={'non_feature_B_bit_exact':True,'nominal_formula_max_error':float((a['z'][:,1]-control['z'][:,1]-delta).abs().max()),'double_algebra_max_error':float(error.max()),'minimum_401_term_forward_error_bound':float(bound.min()),'maximum_error_to_bound_ratio':float((error/bound).max()),'interpretation':'Observed float32 head-score difference verified against float64 algebra and a data-dependent401-term forward-error bound. No model re-execution or new candidate scoring.'}
print('DECOMPOSITION_VERIFICATION',json.dumps(verification))
masks={'rescued_trouser':(y==1)&(old!=y)&(new==y),'regressed_trouser':(y==1)&(old==y)&(new!=y),'rescued_other':(y!=1)&(old!=y)&(new==y),'regressed_other':(y!=1)&(old==y)&(new!=y)}
report={'verification':verification};fig,axes=plt.subplots(4,8,figsize=(13,8))
for row,(label,mask) in enumerate(masks.items()):
    ids=torch.where(mask)[0];report[label]={'count':len(ids),'feature_mean':float(v[mask].mean()) if len(ids) else None,'delta_mean':float(delta[mask].mean()) if len(ids) else None,'ids':a['ids'][mask].tolist(),'feature_values':v[mask].tolist(),'deltas':delta[mask].tolist()}
    for col,ax in enumerate(axes[row]):
        if col>=len(ids):ax.axis('off');continue
        i=ids[col];sid=int(a['ids'][i]);ax.imshow(data['x'][sid,0],cmap='gray',vmin=0,vmax=1);ax.set_title(f'{sid} {LABELS[int(y[i])]}\ngap{float(v[i]):.3f} Δ{float(delta[i]):+.2f}',fontsize=7);ax.set_xticks([]);ax.set_yticks([])
    axes[row,0].set_ylabel(label,fontsize=7)
fig.tight_layout();fig.savefig('diagnostics/i65c-gap-readout-errors.png',dpi=130);plt.close(fig)
write('diagnostics/i65c-gap-readout-error-mechanism.json',report);print('GAP_READOUT_ERROR_MECHANISM',json.dumps(report))
p=Path('analysis-ledger.json');rows=read(p) if p.exists() else [];rows.append({'name':'i65c-gap-readout-error-mechanism','source':__file__,'source_hash':sha(__file__),'inputs':{'candidate_cache':sha('cache/i65-opposed-gap-readout-development.pt'),'control_cache':sha('cache/i61-pocket-ablation-development.pt'),'candidate_weights':sha('i65-opposed-gap-trouser-readout.pt'),'control_weights':sha('i61-pocket-after-parity-ablation.pt'),'equivalent_control':sha('diagnostics/i61-pocket-ablation-development.pt'),'images':sha('development.pt')},'new_model_evaluations':0,'cached_score_operations':'Float64 algebra and float32 forward-error-bound verification, then decomposition of completed65 trouser-score change into fixed2*gap-0.3; documented first-ID images. No alternative score computation or coefficient search.'});write(p,rows)
r=read('research-state.json');r.update(updated_unix=time.time(),next='Inspect65c whether failed readout comes from genuine false gap detections or the semantic assumption that missing gap rejects trousers. No alternative coefficients or predictions have been scored. Current selected59 retained through65; any further control must distinguish mechanism rather than sweep offsets.');write('research-state.json',r)
