from lab import *
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
check_open()
a=cached('i50-pocket-footwear-development');data=torch.load('development.pt',weights_only=True);y=a['y'];pred=a['z'].argmax(1);margin=a['z'][:,0]-a['z'][:,6]
groups=[(6,0),(0,6),(6,6),(0,0)];records={}
fig1,axes1=plt.subplots(4,8,figsize=(14,8));fig2,axes2=plt.subplots(4,8,figsize=(14,8))
for row,(true,called) in enumerate(groups):
    mask=(y==true)&(pred==called)&(margin.abs()<1.)
    ids=torch.where(mask)[0][:8];records[f'{LABELS[true]}_as_{LABELS[called]}']={'eligible_count':int(mask.sum()),'ids':ids.tolist(),'margin':margin[ids].tolist()}
    for col in range(8):
        for axes,crop in [(axes1,False),(axes2,True)]:
            ax=axes[row,col]
            if col>=len(ids):ax.axis('off');continue
            i=ids[col];sid=int(a['ids'][i]);x=data['x'][sid,0]
            ax.imshow(x[:12,7:21] if crop else x,cmap='gray',vmin=0,vmax=1);ax.set_title(f'{sid} margin{float(margin[i]):.2f}',fontsize=7);ax.set_xticks([]);ax.set_yticks([])
        axes1[row,0].set_ylabel(f'{LABELS[true]}\nas {LABELS[called]}',fontsize=8);axes2[row,0].set_ylabel(f'{LABELS[true]}\nas {LABELS[called]}',fontsize=8)
for fig,name in [(fig1,'whole'),(fig2,'neck')]:fig.tight_layout();fig.savefig(f'diagnostics/i50f-top-shirt-{name}.png',dpi=130);plt.close(fig)
write('diagnostics/i50f-neckline-errors.json',{'source_hash':sha(__file__),'cache_hash':sha('cache/i50-pocket-footwear-development.pt'),'data_hash':sha('development.pt'),'selection':'First8 dataset IDs in each true/predicted group with absolute top-minus-shirt margin<1; not ranked by feature response. Neck crop rows0:12,cols7:21.','groups':records})
p=Path('analysis-ledger.json');rows=read(p) if p.exists() else [];rows.append({'name':'i50f-neckline-error-inspection','source':__file__,'source_hash':sha(__file__),'inputs':{'cache':sha('cache/i50-pocket-footwear-development.pt'),'development':sha('development.pt')},'groups':records,'new_model_evaluations':0,'cached_score_operations':'Existing margins for a documented diagnostic sample selection; no edited scores.'});write(p,rows)
r=read('research-state.json');r.update(updated_unix=time.time(),next='Inspect i50f whole/neckline montages for near-boundary top/shirt examples before proposing a collar-specific feature. Existing B2 sleeve-height contrast follows mistaken predictions; failed shirt+0.25 control worsens all major clothing boundaries. Corrected boundary report is i50e; i50d erroneously included a shirt self-transition row, with all other rows unchanged.');write('research-state.json',r)
print('NECKLINE_GROUPS',json.dumps(records))
