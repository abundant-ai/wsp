from lab import *
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
check_open()
a=cached('i02-development-baseline');data=torch.load('development.pt',weights_only=True);v,pos=a['a'][:,5].flatten(1).max(1)
records={};fig,axes=plt.subplots(6,8,figsize=(14,11))
for group,(label,mask) in enumerate([('all',torch.ones_like(a['y'],dtype=torch.bool)),('sandals',a['y']==5),('shirts',a['y']==6)]):
    ids=torch.where(mask)[0];ids=ids[torch.argsort(v[ids],descending=True)[:8]];items=[]
    for col,i in enumerate(ids):
        row,column=divmod(int(pos[i]),13);sid=int(a['ids'][i]);rr=2*row;cc=2*column;truth=int(a['y'][i]);patch=data['x'][sid,0,rr:rr+4,cc:cc+4]
        ax=axes[2*group,col];ax.imshow(data['x'][sid,0],cmap='gray',vmin=0,vmax=1);ax.add_patch(Rectangle((cc-.5,rr-.5),4,4,fill=False,edgecolor='red',linewidth=1));ax.set_title(f'{sid} {LABELS[truth]}\nA5={float(v[i]):.3f} @ {row},{column}',fontsize=7);ax.set_xticks([]);ax.set_yticks([])
        ax=axes[2*group+1,col];ax.imshow(patch,cmap='gray',vmin=0,vmax=1,interpolation='nearest');ax.set_xticks([]);ax.set_yticks([])
        items.append({'id':sid,'class':truth,'activation':float(v[i]),'pooled_row':row,'pooled_column':column,'input_bounds':[rr,rr+4,cc,cc+4],'patch':patch.tolist()})
    axes[2*group,0].set_ylabel(label);axes[2*group+1,0].set_ylabel('4x4 patch');records[label]=items
fig.tight_layout();fig.savefig('diagnostics/i57d-first-texture-atlas.png',dpi=130);plt.close(fig)
write('diagnostics/i57d-first-texture-atlas.json',{'selection':'Top8 distinct images by maximum pooled A5, overall and within each of sandal/shirt labels. Red boxes show the union4x4 receptive field of a2x2 pool over3x3 convolution, not the individual winning convolution offset.','cache_hash':sha('cache/i02-development-baseline.pt'),'data_hash':sha('development.pt'),'groups':records})
p=Path('analysis-ledger.json');rows=read(p) if p.exists() else [];rows.append({'name':'i57d-first-texture-atlas','source':__file__,'source_hash':sha(__file__),'inputs':{'cache':sha('cache/i02-development-baseline.pt'),'data':sha('development.pt')},'new_model_evaluations':0,'cached_score_operations':'Activation maxima and explicitly documented overall/class-conditioned image sample; no logits or candidate scores.'});write(p,rows)
r=read('research-state.json');r.update(updated_unix=time.time(),next='Inspect57d A5 atlas of strongest overall/sandal/shirt responses and exact4x4 patch unions. Ground edge/texture interpretation before another edit; original candidate/probe audits remain through57.');write('research-state.json',r);print('FIRST_TEXTURE_ATLAS_SAVED',list(records))
