from lab import *
it=Iteration(81,__file__)
# Fixed geometric basis controls, all same contrast; no classifier candidates.
x=torch.zeros(16,1,28,28);yy,xx=torch.meshgrid(torch.arange(28),torch.arange(28),indexing='ij')
x[1]=.8;x[2,:,:,14:]=.8;x[3,:,:,:14]=.8;x[4,:,14:,:]=.8;x[5,:,:14,:]=.8
x[6,:,13:16,:]=.8;x[7,:,:,13:16]=.8;x[8]=.8;x[8,:,13:16,:]=0;x[9]=.8;x[9,:,:,13:16]=0
x[10,0]=((yy-xx).abs()<=1).float()*.8;x[11,0]=((yy+xx-27).abs()<=1).float()*.8
x[12,:,4:24,4:24]=.8;x[12,:,12:16,12:16]=0
x[13,:,14:,14:]=.8;x[14,:,:14,:14]=.8;x[15,0]=((yy+xx)%2).float()*.8
names=['black','white','bright_right','bright_left','bright_below','bright_above','horizontal_bright_bar','vertical_bright_bar','horizontal_dark_bar','vertical_dark_bar','main_diagonal_line','anti_diagonal_line','enclosed_dark_square','lower_right_corner','upper_left_corner','checkerboard']
out=it.probe(tag='shape-basis',ids=torch.arange(16),transform=lambda _:x.cuda(),keep=True)
center=out['b'][:,:,2,2];fill=x[:,:,8:18,8:18].mean((1,2,3))/.8;affine=center[0][None,:]+fill[:,None]*(center[1]-center[0])[None,:];shape=center-affine
s=state(it.base);h=s['head.weight'].view(10,16,5,5)
report={'scope':'Fixed geometric controls at one prespecified phase and contrast. Center B cell has exact input support8:18 in both axes. Subtract the affine black/white response at equal receptive-field mean brightness to expose shape sensitivity. This is a diagnostic decomposition, not an invariant claim or model edit. Synthetic labels/accuracy meaningless.','patterns':{name:{'fill_fraction':float(fill[i]),'center_responses':center[i].tolist(),'non_affine_shape_responses':shape[i].tolist()} for i,name in enumerate(names)},'focus':{str(k):{'conv2_bias':float(s['conv2.bias'][k]),'conv2_input_kernels':s['conv2.weight'][k].tolist(),'head_maps':h[:,k].tolist(),'black_response':float(center[0,k]),'white_response':float(center[1,k]),'largest_positive_shape_patterns':[names[i] for i in shape[:,k].argsort(descending=True)[:4]],'largest_negative_shape_patterns':[names[i] for i in shape[:,k].argsort()[:4]]} for k in [6,12]}}
write('diagnostics/i81-second-layer-shape-controls.json',report);print('SECOND_LAYER_SHAPE_CONTROLS',json.dumps({'patterns':{name:{'b6':float(center[i,6]),'b12':float(center[i,12]),'shape6':float(shape[i,6]),'shape12':float(shape[i,12])} for i,name in enumerate(names)},'focus':{k:{a:b for a,b in v.items() if a not in ['conv2_input_kernels','head_maps']} for k,v in report['focus'].items()}}))
it.finish(it.base,'Fixed geometric basis probes interpret low-margin-energy channels6/12 without ablation or selection. Current incumbent retained.')
r=read('research-state.json');r.update(iteration=81,next_iteration=82,incumbent='iter-81.pt',incumbent_hash=sha('iter-81.pt'),updated_unix=time.time(),next='Inspect81 geometric responses and80b existing-score energy. Learnedchannel6 is active on every development pooledcell but still has near-boundary marginRMS0.1765; channel12 RMS0.1786. These are muchlarger than pocket4 RMS0.0491, so do not infer a freechannel merely from ranking. Ground any capacity edit in semantics and prove it with one natural test; no channel sweep. Current59 remains.');write('research-state.json',r)
