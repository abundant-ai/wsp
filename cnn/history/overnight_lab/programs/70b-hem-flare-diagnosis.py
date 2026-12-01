from lab import *
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
check_open()
report={'feature':'Fixed lower-minus-waist lateral occupancy: B14[row4,col0]+B14[row4,col4]-B14[row2,col0]-B14[row2,col4]. B14 is the previously inspected brightness-like, approximately horizontally equivariant feature. Zero-sum spatial contrast cancels constant activation. Region fixed from hem/waist geometry; no location, coefficient or threshold search.','datasets':{}}
for name,tag,datafile in [('practice','i59-centered-parity-practice','practice.pt'),('development','i59-centered-parity-development','development.pt')]:
    a=cached(tag);y=a['y'];pred=a['z'].argmax(1);b=a['b'][:,14];lower=b[:,4,0]+b[:,4,4];waist=b[:,2,0]+b[:,2,4];flare=lower-waist;groups={}
    for true,called in [(0,0),(0,3),(3,3),(3,0),(6,3),(3,6),(4,3),(3,4)]:
        mask=(y==true)&(pred==called);v=flare[mask]
        groups[f'{LABELS[true]}_as_{LABELS[called]}']={'count':int(mask.sum()),'flare_mean':float(v.mean()) if len(v) else None,'flare_quartiles':v.quantile(torch.tensor([.25,.5,.75])).tolist() if len(v) else [],'lower_mean':float(lower[mask].mean()) if len(v) else None,'waist_mean':float(waist[mask].mean()) if len(v) else None,'mean_map':b[mask].mean(0).tolist() if len(v) else []}
    report['datasets'][name]=groups
    if name=='development':
        data=torch.load(datafile,weights_only=True);margin=a['z'][:,0]-a['z'][:,3];fig,axes=plt.subplots(4,8,figsize=(13,8));samples=[]
        for row,(true,called) in enumerate([(0,3),(3,0),(0,0),(3,3)]):
            mask=(y==true)&(pred==called)&(margin.abs()<1);ids=torch.where(mask)[0][:8]
            for col in range(8):
                ax=axes[row,col]
                if col>=len(ids):ax.axis('off');continue
                i=ids[col];sid=int(a['ids'][i]);ax.imshow(data['x'][sid,0],cmap='gray',vmin=0,vmax=1);ax.set_title(f'{sid} f{float(flare[i]):+.2f}\nm{float(margin[i]):+.2f}',fontsize=7);ax.set_xticks([]);ax.set_yticks([]);samples.append({'true':true,'predicted':called,'id':sid,'flare':float(flare[i]),'top_minus_dress_margin':float(margin[i])})
            axes[row,0].set_ylabel(LABELS[true]+'_as_'+LABELS[called],fontsize=7)
        fig.tight_layout();fig.savefig('diagnostics/i70b-hem-flare-errors.png',dpi=130);plt.close(fig);report['samples']=samples;report['montage_selection']='First8 IDs per true/predicted group with absolute top-minus-dress margin<1; not sorted by flare or outcomes.'
write('diagnostics/i70b-hem-flare.json',report);print('HEM_FLARE',json.dumps({name:{k:{a:b for a,b in v.items() if a!='mean_map'} for k,v in groups.items()} for name,groups in report['datasets'].items()}))
p=Path('analysis-ledger.json');rows=read(p) if p.exists() else [];rows.append({'name':'i70b-hem-flare-diagnosis','source':__file__,'source_hash':sha(__file__),'inputs':{'practice_cache':sha('cache/i59-centered-parity-practice.pt'),'development_cache':sha('cache/i59-centered-parity-development.pt'),'development_images':sha('development.pt')},'new_model_evaluations':0,'cached_score_operations':'Existing prediction and top-dress margin used only for fixed cohort inspection. One anatomical lower-minus-waist lateral brightness contrast; no edited logits or candidate selection.'});write(p,rows)
r=read('research-state.json');r.update(updated_unix=time.time(),next='Inspect70b fixed hem-flare contrast and top/dress error images. 70 preserving both first moments still fails, so stop opposite-edge symmetry branch without a strength sweep. Current selected59 stays. A new hem cue needs hard-group separation, not only easy class means.');write('research-state.json',r)
