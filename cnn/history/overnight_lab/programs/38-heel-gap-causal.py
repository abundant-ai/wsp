from lab import *
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

it=Iteration(38,__file__)
ref=cached('i36-pocket-top-practice');ids=torch.cat([torch.arange(400*c,400*(c+1)) for c in [5,7,9]])
sub={k:(v[ids] if isinstance(v,torch.Tensor) and len(v)==4000 else v) for k,v in ref.items()};sub['ids']=ids
# Copy the same-height forefoot sole into the arch to preserve its vertical
# brightness profile; the cut removes only a fixed under-arch rectangle.
def fill_arch(x):
    x=x.clone();x[:,:,21:26,15:21]=x[:,:,21:26,6:12];return x
def cut_arch(x):
    x=x.clone();x[:,:,21:26,15:21]=0;return x
filled=it.probe(tag='heel-gap-filled',ids=ids,transform=fill_arch,keep=True)
cut=it.probe(tag='heel-gap-cut',ids=ids,transform=cut_arch,keep=True)
r={};pred=sub['z'].argmax(1);y=sub['y']
for name,out in [('filled',filled),('cut',cut)]:
    d=(out['z'][:,9]-out['z'][:,7])-(sub['z'][:,9]-sub['z'][:,7])
    g={}
    for true,predicted in [(5,5),(5,7),(7,7),(7,9),(9,9),(9,7)]:
        mask=(y==true)&(pred==predicted);g[f'{LABELS[true]}_as_{LABELS[predicted]}']={'count':int(mask.sum()),'boot_minus_sneaker_margin_change':float(d[mask].mean()),'positive_change_fraction':float((d[mask]>0).float().mean()),'mean_margin_before':float((sub['z'][:,9]-sub['z'][:,7])[mask].mean()),'predictions_after':torch.bincount(out['z'][mask].argmax(1),minlength=10).tolist()}
    r[name]=g
write('diagnostics/i38-heel-gap-causal.json',r);print('HEEL_GAP_CAUSAL',json.dumps(r))
selected=torch.where((ref['y']==9)&(ref['z'].argmax(1)==7))[0][:10]
fig,axes=plt.subplots(3,len(selected),figsize=(len(selected)*1.5,5))
raw=it.data['x'][selected]
for row,(name,x) in enumerate([('original',raw),('filled',fill_arch(raw)),('cut',cut_arch(raw))]):
    for col,i in enumerate(selected):
        axes[row,col].imshow(x[col,0],cmap='gray',vmin=0,vmax=1);axes[row,col].set_title(str(int(i)),fontsize=7);axes[row,col].set_xticks([]);axes[row,col].set_yticks([])
    axes[row,0].set_ylabel(name)
fig.tight_layout();fig.savefig('diagnostics/i38-heel-gap-patches.png',dpi=130);plt.close(fig)
it.finish(it.base,'Causal under-arch pixel edits on footwear only. These interventions can change the depicted shoe semantics, so wrapper accuracies are diagnostic and do not select a model. Compared boot-vs-sneaker margin changes and saved patch montage.')
r=read('research-state.json');r.update(iteration=38,next_iteration=39,incumbent='iter-38.pt',incumbent_hash=sha('iter-38.pt'),updated_unix=time.time(),next='Inspect whether filling/cutting an under-arch gap changes the current boot-vs-sneaker decision as expected. A targeted heel-gap feature is only justified if it captures morphology missed by existing channels. Channel4 is occupied by the small selected pocket feature; any replacement must exceed its loss.');write('research-state.json',r)
