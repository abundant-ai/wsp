from lab import *

it=Iteration(14,__file__)
ref=cached('i03-coat-offset-practice')
# Iteration 12 retained logits only. These repeats newly capture intermediate tensors
# to locate the source of the observed sensitivity; all forwards remain accounted.
def up(x):return F.pad(x,(1,1,1,1))[:,:,2:30,1:29]
def down(x):return F.pad(x,(1,1,1,1))[:,:,0:28,1:29]
u=it.probe(tag='up-features',split='all',transform=up,keep=True)
d=it.probe(tag='down-features',split='all',transform=down,keep=True)
delta=(d['b']-u['b'])/2
direction=delta.mean(0)
mean_b=ref['b'].mean(0)
norm=direction.norm()
projection=((ref['b']-mean_b)*direction).sum((1,2,3))/norm
cosine=(delta*direction).sum((1,2,3))/(delta.flatten(1).norm(dim=1)*norm).clamp_min(1e-12)
s=state(it.base);h=s['head.weight'].view(10,16,5,5)
report={'direction_norm':float(norm),'example_delta_rms_norm':float(delta.flatten(1).norm(dim=1).square().mean().sqrt()),'cosine_mean':float(cosine.mean()),'cosine_quartiles':cosine.quantile(torch.tensor([.25,.5,.75])).tolist(),'head_logit_direction':(h*direction).sum((1,2,3)).tolist(),'projection_std':float(projection.std()),'class_projection_means':[float(projection[ref['y']==c].mean()) for c in range(10)],'class_direction_cosine':[float(cosine[ref['y']==c].mean()) for c in range(10)],'channel_direction_norm':direction.flatten(1).norm(dim=1).tolist(),'row_direction_norm':direction.permute(1,0,2).flatten(1).norm(dim=1).tolist()}
torch.save({'direction':direction,'mean_b':mean_b,'source_checkpoint':it.base,'source_checkpoint_hash':sha(it.base),'practice_hash':sha('practice.pt'),'source':__file__,'source_hash':sha(__file__)},'diagnostics/i14-translation-direction.pt')
report['direction_artifact_hash']=sha('diagnostics/i14-translation-direction.pt')
write('diagnostics/i14-translation-direction.json',report);print('DIRECTION',json.dumps(report))
it.finish(it.base,'Captured intermediate activations for the existing up/down controls. Computed an unlabeled mean feature contrast and diagnosed whether it is shared across examples/classes. No projection or weight edit yet; compact direction artifact preserved for auditable algebraic experiments.')
write('research-state.json',{'iteration':14,'incumbent':'iter-14.pt','next':'Inspect whether the translation contrast is sufficiently shared to justify one mean-preserving rank-one head projection. Avoid treating class-informative anatomy as pure nuisance.'})
