from lab import *
check_open()
s=state('iter-52.pt');w=s['conv1.weight'][:,0];b=s['conv1.bias'];yy,xx=torch.meshgrid(torch.arange(-1,2,dtype=w.dtype),torch.arange(-1,2,dtype=w.dtype),indexing='ij');dc=w.sum((1,2));ratio=dc[2]/dc[3];offset=b[2]-ratio*b[3]
dx=float(((w[2]*xx).sum()/dc[2]-(w[3]*xx).sum()/dc[3])/2);dy=float(((w[2]*yy).sum()/dc[2]-(w[3]*yy).sum()/dc[3])/2)
assert 0<dx<1 and -1<dy<0
r={'shift_in_A_cells':[dy,dx],'source':'Signed DC-normalized kernel centroids, divided by pooling stride2; fixed bilinear interpolation, no data-fit displacement.','datasets':{}}
for name,cachename in [('practice','i36-pocket-top-practice'),('development','i02-development-baseline')]:
    a=cached(cachename);actual=a['a'][:,2];v=a['a'][:,3];right=F.pad(v,(0,1,0,0),mode='replicate')[:,:,1:];vx=(1-dx)*v+dx*right;up=F.pad(vx,(0,0,1,0),mode='replicate')[:,:-1,:];shifted=(1+dy)*vx-dy*up
    stats={}
    for label,recon in [('dc_only',ratio*v+offset),('moment_shifted',ratio*shifted+offset)]:
        error=actual-recon;centered=error-error.mean()
        stats[label]={'mean':float(error.mean()),'rms':float(error.square().mean().sqrt()),'centered_rms':float(centered.square().mean().sqrt()),'interior_rms':float(error[:,1:-1,1:-1].square().mean().sqrt()),'class_rms':[float(error[a['y']==k].square().mean().sqrt()) for k in range(10)]}
    r['datasets'][name]=stats
write('diagnostics/i52e-brightness-phase-reconstruction.json',r);print('PHASE_RECONSTRUCTION',json.dumps(r))
p=Path('analysis-ledger.json');rows=read(p) if p.exists() else [];rows.append({'name':'i52e-brightness-phase-reconstruction','source':__file__,'source_hash':sha(__file__),'inputs':{'checkpoint':sha('iter-52.pt'),'practice_cache':sha('cache/i36-pocket-top-practice.pt'),'development_cache':sha('cache/i02-development-baseline.pt')},'new_model_evaluations':0,'cached_score_operations':'Fixed bilinear shift and cached activation reconstruction error only; no logits, fitted displacement or candidate scoring.'});write(p,rows)
r=read('research-state.json');r.update(updated_unix=time.time(),next='Inspect52e fixed centroid-derived phase reconstruction. If improved, a candidate must implement the displacement within existing conv2 3x3 support, preserve DC and unconditional mean preactivation, and expose boundary clipping cost. Do not fit or sweep displacements. If reconstruction worsens, close this mechanism.');write('research-state.json',r)
