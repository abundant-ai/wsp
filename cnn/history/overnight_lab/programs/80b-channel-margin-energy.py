from lab import *
check_open()
a=cached('i59-centered-parity-development');s=state(a['checkpoint']);h=s['head.weight'].view(10,16,5,5);hc=h-h.mean(0,keepdim=True);b=a['b'];mean_b=b.mean(0)
# Existing score decomposition only. Subtracting each channel's unconditional
# per-class mean isolates variation that a head-bias shift cannot absorb.
parts=torch.einsum('nkhw,ckhw->nkc',b-mean_b,hc)
expected=a['z']-a['z'].mean(0);expected-=expected.mean(1,keepdim=True);error=float((parts.sum(1)-expected).abs().max());assert error<2e-5
values,ix=a['z'].topk(2,dim=1);near=(values[:,0]-values[:,1])<1
p1=parts.gather(2,ix[:,None,0:1].expand(-1,16,1)).squeeze(2);p2=parts.gather(2,ix[:,None,1:2].expand(-1,16,1)).squeeze(2);margins=p1-p2
flat=parts.permute(1,0,2).reshape(16,-1);norm=flat.norm(dim=1);correlation=(flat@flat.T)/(norm[:,None]*norm[None,:]).clamp_min(1e-12)
channels={}
for k in range(16):channels[str(k)]={'contrastive_score_rms':float(parts[:,k].square().mean().sqrt()),'near_top2_margin_rms':float(margins[near,k].square().mean().sqrt()),'near_top2_margin_abs_mean':float(margins[near,k].abs().mean()),'head_contrast_norm':float(hc[:,k].norm()),'feature_mean':float(b[:,k].mean()),'feature_active_fraction':float((b[:,k]>0).float().mean()),'score_rms_by_class_coordinate':parts[:,k].square().mean(0).sqrt().tolist()}
report={'scope':'Existing current59 head contribution decomposition, with common class mode and each unconditional channel mean removed. No labels used in energy statistics; near-boundary means top-two predicted margin<1. No channel ablation, classifier trial, fitted reweighting or selection. Small energy alone does not establish dispensability (see failed55).','decomposition_max_error':error,'near_boundary_count':int(near.sum()),'channels':channels,'channel_score_correlations':correlation.tolist()}
write('diagnostics/i80b-channel-margin-energy.json',report);print('CHANNEL_MARGIN_ENERGY',json.dumps({'decomposition_max_error':error,'near_boundary_count':int(near.sum()),'channels':channels}))
p=Path('analysis-ledger.json');rows=read(p) if p.exists() else [];rows.append({'name':'i80b-channel-margin-energy','source':__file__,'source_hash':sha(__file__),'inputs':{'current_cache':sha('cache/i59-centered-parity-development.pt'),'checkpoint':sha(a['checkpoint'])},'new_model_evaluations':0,'cached_score_operations':'Exact decomposition of existing logits into per-channel contributions and fixed top-two margin statistics. No alternative scores or accuracy, no weight fitting.'});write(p,rows)
r=read('research-state.json');r.update(updated_unix=time.time(),next='Inspect80b gauge-independent, mean-centered channel contributions rather than activation size. Any capacity proposal must retain semantic grounding and be tested once; do not sweep channel ablations.80 zero-DC projection lost10confirmation/173development despite correct flat-field rejection; retain learnedDC. Current59 remains through80.');write('research-state.json',r)
