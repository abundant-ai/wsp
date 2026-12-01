from lab import *
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

it=Iteration(39,__file__)
ref=cached('i36-pocket-top-practice');ids=torch.cat([torch.arange(400*c,400*(c+1)) for c in [5,7,9]])
sub={k:(v[ids] if isinstance(v,torch.Tensor) and len(v)==4000 else v) for k,v in ref.items()};sub['ids']=ids

def arch_patch(x,fill):
    row=torch.arange(28,device=x.device)[None,:]
    occupied=(x[:,0]>.15).any(2)
    bottom=torch.where(occupied,row,torch.zeros_like(row)).max(1).values
    mask=((row>=bottom[:,None]-4)&(row<=bottom[:,None]))[:,None,:,None]
    out=x.clone();target=out[:,:,:,15:21]
    replacement=x[:,:,:,6:12] if fill else torch.zeros_like(target)
    out[:,:,:,15:21]=torch.where(mask,replacement,target)
    return out
filled=it.probe(tag='aligned-gap-filled',ids=ids,transform=lambda x:arch_patch(x,True),keep=True)
cut=it.probe(tag='aligned-gap-cut',ids=ids,transform=lambda x:arch_patch(x,False),keep=True)
s=state(it.base);h=s['head.weight'].view(10,16,5,5);hdiff=h[9]-h[7];r={};pred=sub['z'].argmax(1);y=sub['y']
for name,out in [('filled',filled),('cut',cut)]:
    d=(out['z'][:,9]-out['z'][:,7])-(sub['z'][:,9]-sub['z'][:,7]);contrib=(out['b']-sub['b'])*hdiff;g={}
    for true,predicted in [(5,5),(5,7),(7,7),(7,9),(9,9),(9,7)]:
        mask=(y==true)&(pred==predicted);g[f'{LABELS[true]}_as_{LABELS[predicted]}']={'count':int(mask.sum()),'boot_minus_sneaker_margin_change':float(d[mask].mean()),'positive_change_fraction':float((d[mask]>0).float().mean()),'channel_margin_changes':contrib[mask].sum((2,3)).mean(0).tolist(),'spatial_margin_changes':contrib[mask].sum(1).mean(0).tolist(),'predictions_after':torch.bincount(out['z'][mask].argmax(1),minlength=10).tolist()}
    r[name]=g
write('diagnostics/i39-aligned-heel-gap-causal.json',r);print('ALIGNED_HEEL_CAUSAL',json.dumps(r))
selected=torch.where((ref['y']==9)&(ref['z'].argmax(1)==7))[0][:10];raw=it.data['x'][selected]
fig,axes=plt.subplots(3,len(selected),figsize=(len(selected)*1.5,5))
for row,(name,x) in enumerate([('original',raw),('filled',arch_patch(raw,True)),('cut',arch_patch(raw,False))]):
    for col,i in enumerate(selected):
        axes[row,col].imshow(x[col,0],cmap='gray',vmin=0,vmax=1);axes[row,col].set_title(str(int(i)),fontsize=7);axes[row,col].set_xticks([]);axes[row,col].set_yticks([])
    axes[row,0].set_ylabel(name)
fig.tight_layout();fig.savefig('diagnostics/i39-aligned-heel-gap-patches.png',dpi=130);plt.close(fig)
it.finish(it.base,'Repeat the under-arch causal intervention aligned to each image bottom foreground row (>0.15), correcting the fixed patch misalignment observed in iteration38. Saved exact channel/spatial decomposition of margin changes and patch montage; no model selection on edited inputs.')
r=read('research-state.json');r.update(iteration=39,next_iteration=40,incumbent='iter-39.pt',incumbent_hash=sha('iter-39.pt'),updated_unix=time.time(),next='Inspect aligned arch interventions and channel/spatial margin changes. Avoid claiming heel morphology is absent if current channels already encode it. No candidate edit from these controls yet.');write('research-state.json',r)
