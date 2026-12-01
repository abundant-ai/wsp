from lab import *
it=Iteration(67,__file__)
# Identical narrow dark slit except for a two-pixel closure at either end.
# Geometry fixed from the open-versus-enclosed hypothesis, not natural accuracy.
x=torch.zeros(6,1,28,28);x[:,:,4:24,6:22]=.8
x[0,:,8:24,13:15]=0  # lower opening
x[1,:,8:22,13:15]=0  # same slit, lower cap
x[2,:,4:20,13:15]=0  # upper opening
x[3,:,6:20,13:15]=0  # same slit, upper cap
# A black painted stripe and a physical hole are identical in this grayscale
# rendering; distinct semantic names must not be treated as visual evidence.
x[4]=x[1];x[5]=x[1]
names=['open_lower_slit','closed_lower_slit','open_upper_slit','closed_upper_slit','enclosed_black_paint_render','enclosed_hole_render']
p='i64-disconnected-opposed-edge-coincidence.pt'
out=it.probe(p,tag='opening-connectivity',ids=torch.arange(len(x)),transform=lambda _:x.cuda(),keep=True)
report={'design':'Paired two-pixel closures at fixed slit ends. Synthetic labels are placeholders; accuracy is meaningless. Full second-layer receptive fields are10x10 with stride4. No natural selection or new weights.','examples':{},'pairs':{}}
for i,name in enumerate(names):report['examples'][name]={'gap_map':out['b'][i,4].tolist(),'midfoot_region_sum':float(out['b'][i,4,2:4,1:4].sum()),'peak':float(out['b'][i,4].max())}
for i,j,name in [(0,1,'lower_cap'),(2,3,'upper_cap'),(4,5,'paint_vs_hole_identical_render')]:
    equal_cells=[]
    for row in range(5):
        for col in range(5):
            same=torch.equal(x[i,:,4*row:4*row+10,4*col:4*col+10],x[j,:,4*row:4*row+10,4*col:4*col+10])
            if same:
                assert torch.equal(out['b'][i,:,row,col],out['b'][j,:,row,col])
                equal_cells.append([row,col])
    report['pairs'][name]={'equal_input_receptive_field_cells':equal_cells,'all_channel_max_delta':float((out['b'][i]-out['b'][j]).abs().max()),'gap_delta_map':(out['b'][i,4]-out['b'][j,4]).tolist()}
write('diagnostics/i67-opening-connectivity.json',report);print('OPENING_CONNECTIVITY',json.dumps(report))
it.finish(it.base,'Causal endpoint closure controls on the disconnected64 gap detector, with exact local receptive-field equality assertions. Identical paint/hole renders expose an identifiability limit. No edit, readout or checkpoint selection.')
r=read('research-state.json');r.update(iteration=67,next_iteration=68,incumbent='iter-67.pt',incumbent_hash=sha('iter-67.pt'),updated_unix=time.time(),next='Inspect67 opening/closure results. A local edge coincidence is not a semantic hole detector. Do not infer material topology from identical grayscale renders. Seek independent context only if hard natural groups support it; no sandal readout or gap threshold sweep.');r['accepted_changes']=r['accepted_changes'].replace('All conv1 tensors remain initial. ','');r['audits'].update(formula_candidates=51,prefix_through=66,probes=139,image_evaluations=2464912,analysis_binding_rows=32,analysis_binding_scope='Through66b. Sources and declared hashes only.',compact_inputs='Portable means through63 source-bound and supported.');write('research-state.json',r)
