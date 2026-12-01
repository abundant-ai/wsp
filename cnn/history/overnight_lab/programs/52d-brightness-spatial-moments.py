from lab import *
check_open()
s=state('iter-52.pt');w=s['conv1.weight'][:,0];b=s['conv1.bias'];coord=torch.arange(-1,2,dtype=w.dtype);yy,xx=torch.meshgrid(coord,coord,indexing='ij')
records={}
for k in range(8):
    f=w[k];dc=f.sum();iso=sum(torch.rot90(f,t,(-2,-1)) for t in range(4))/4
    records[str(k)]={'kernel':f.tolist(),'bias':float(b[k]),'dc':float(dc),'x_moment':float((f*xx).sum()),'y_moment':float((f*yy).sum()),'signed_centroid_x':float((f*xx).sum()/dc) if abs(dc)>.01 else None,'signed_centroid_y':float((f*yy).sum()/dc) if abs(dc)>.01 else None,'isotropic_residual_norm_fraction':float((f-iso).norm()/f.norm()),'negative_mass_fraction':float(f.clamp_max(0).abs().sum()/f.abs().sum()),'conv2_consumer_norm':float(s['conv2.weight'][:,k].norm())}
r={'checkpoint_hash':sha('iter-52.pt'),'first_layer':records,'brightness2_vs3':{'dc_ratio':float(w[2].sum()/w[3].sum()),'centroid_delta_x':float((w[2]*xx).sum()/w[2].sum()-(w[3]*xx).sum()/w[3].sum()),'centroid_delta_y':float((w[2]*yy).sum()/w[2].sum()-(w[3]*yy).sum()/w[3].sum())},'second_brightness_kernels_on_input3':{str(k):s['conv2.weight'][k,3].tolist() for k in [3,6,14]}}
write('diagnostics/i52d-brightness-spatial-moments.json',r);print('BRIGHTNESS_MOMENTS',json.dumps(r))
p=Path('analysis-ledger.json');rows=read(p) if p.exists() else [];rows.append({'name':'i52d-brightness-spatial-moments','source':__file__,'source_hash':sha(__file__),'inputs':{'checkpoint':sha('iter-52.pt')},'new_model_evaluations':0,'cached_score_operations':'None; tensor moments and symmetry decomposition only.'});write(p,rows)
r=read('research-state.json');r.update(updated_unix=time.time(),next='Inspect52d kernel moments. Determine whether phase mismatch rather than amplitude explains failed brightness consolidation; no new weights or candidate scoring yet. Any shift must be derived from moments, not fitted or swept.');write('research-state.json',r)
