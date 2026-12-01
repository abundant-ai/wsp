from lab import *
it=Iteration(60,__file__)
old='i36-pocket-top-readout.pt';new=it.base
refs={'old':cached('i36-pocket-top-practice'),'new':cached('i59-centered-parity-practice')};ix=split_ids('screen');symmetry={}
for label,checkpoint in [('old',old),('new',new)]:
    rotated=it.probe(checkpoint,tag=label+'-half-turn-feature-control',split='screen',transform=lambda x:torch.rot90(x,2,(-2,-1)),keep=True)
    aligned=torch.rot90(rotated['a'][:,5],2,(-2,-1));error=aligned-refs[label]['a'][ix,5]
    symmetry[label]={'max_error':float(error.abs().max()),'rms_error':float(error.square().mean().sqrt()),'scope':'First-layer5 half-turn equivariance only. Whole-model scores on rotated clothing/footwear are not natural accuracy and do not select checkpoints.'}
assert symmetry['new']['max_error']<2e-6
def right_one(x):return F.pad(x[:,:,:,:-1],(1,0,0,0))
def left_one(x):return F.pad(x[:,:,:,1:],(0,1,0,0))
translations={}
for direction,transform in [('right',right_one),('left',left_one)]:
    outputs={}
    for label,checkpoint in [('old',old),('new',new)]:
        out=it.probe(checkpoint,tag=label+'-'+direction+'-one',split='all',transform=transform)
        natural=metrics(refs[label]['z'],refs[label]['y'])['accuracy'];shifted=metrics(out['z'],out['y'])['accuracy']
        outputs[label]=out;translations[direction+'_'+label]={'natural_accuracy':natural,'shifted_accuracy':shifted,'accuracy_delta':shifted-natural,'natural_to_shifted':paired(refs[label],out)}
    translations[direction+'_edited_vs_previous']=paired(outputs['old'],outputs['new'])
report={'symmetry':symmetry,'translations':translations,'checkpoint_hashes':{'old':sha(old),'new':sha(new)},'reference_cache_hashes':{k:sha('cache/'+v+'.pt') for k,v in [('old','i36-pocket-top-practice'),('new','i59-centered-parity-practice')]},'selection':'None. These transformed controls are diagnostic only; incumbent remains selected by natural confirmation and development.'}
write('diagnostics/i60-selected-parity-controls.json',report);print('SELECTED_PARITY_CONTROLS',json.dumps(report))
it.finish(it.base,'Verified intended first-layer5 half-turn equivariance and compared fixed one-pixel horizontal translations against pre-parity36. No weight edit or selection from transformed performance.')
r=read('research-state.json');r.update(iteration=60,next_iteration=61,incumbent='iter-60.pt',incumbent_hash=sha('iter-60.pt'),updated_unix=time.time(),next='Inspect60 symmetry and horizontal translation controls. New selected filter5 is half-turn even; whole-model rotation is not an invariance claim. Do not change checkpoint based on transformed scores. Preserve new59 activation caches (initial A invalid), update audits/notes, then continue adaptive research.');write('research-state.json',r)
