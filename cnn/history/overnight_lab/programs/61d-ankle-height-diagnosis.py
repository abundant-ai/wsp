from lab import *
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
check_open()
s=state('iter-61.pt');h=s['head.weight'].view(10,16,5,5)
report={'feature':'B14 row1 mean(columns3,4) minus mean(columns0,1); lower-foot context is B14 rows3,4 mean. Independent pixel height uses fixed intensity>0.1 in right columns16:26 versus left2:12. No threshold/location sweep.','boot_minus_sneaker_head14':(h[9,14]-h[7,14]).tolist(),'datasets':{}}
for name,cache,datafile,previous in [('practice','i59-centered-parity-practice','practice.pt','i36-pocket-top-practice'),('development','i59-centered-parity-development','development.pt','i36-pocket-top-development')]:
    a=cached(cache);data=torch.load(datafile,weights_only=True);y=a['y'];pred=a['z'].argmax(1);prior=diag(previous)['z'].argmax(1);bright=a['b'][:,14];right=bright[:,1,3:5].mean(1);left=bright[:,1,:2].mean(1);lower=bright[:,3:5].mean((1,2));contrast=right-left
    mask=data['x'][a['ids'],0]>.1
    heights=[]
    for start,stop in [(16,26),(2,12)]:
        occupied=mask[:,:,start:stop].any(2);first=occupied.float().argmax(1);height=torch.where(occupied.any(1),28-first,torch.zeros_like(first));heights.append(height.float())
    height_delta=heights[0]-heights[1]
    masks={}
    for true,predicted in [(9,9),(9,7),(7,7),(7,9),(5,5),(5,7)]:masks[f'{LABELS[true]}_as_{LABELS[predicted]}']=(y==true)&(pred==predicted)
    masks.update(parity_lost_boot=(y==9)&(prior==9)&(pred==7),parity_rescued_sneaker=(y==7)&(prior==9)&(pred==7));groups={}
    for label,ix in masks.items():
        if not ix.any():groups[label]={'count':0};continue
        groups[label]={'count':int(ix.sum()),'upper_right_mean':float(right[ix].mean()),'upper_left_mean':float(left[ix].mean()),'contrast_mean':float(contrast[ix].mean()),'contrast_quantiles':contrast[ix].quantile(torch.tensor([.25,.5,.75])).tolist(),'relative_contrast_mean':float((contrast/(lower+1e-6))[ix].mean()),'height_delta_mean':float(height_delta[ix].mean()),'height_delta_quantiles':height_delta[ix].quantile(torch.tensor([.25,.5,.75])).tolist(),'brightness_mean_map':bright[ix].mean(0).tolist()}
    report['datasets'][name]=groups
    if name=='development':
        fig,axes=plt.subplots(2,8,figsize=(13,4.5));samples=[]
        for row,label in enumerate(['boot_as_sneaker','sneaker_as_boot']):
            ids=torch.where(masks[label])[0][:8]
            for col,i in enumerate(ids):
                sid=int(a['ids'][i]);ax=axes[row,col];ax.imshow(data['x'][sid,0],cmap='gray',vmin=0,vmax=1);ax.add_patch(Rectangle((15.5,-.5),10,28,fill=False,edgecolor='red',linewidth=.6));ax.add_patch(Rectangle((1.5,-.5),10,28,fill=False,edgecolor='cyan',linewidth=.6));ax.set_title(f'{sid} {LABELS[int(y[i])]}\nheightΔ{float(height_delta[i]):.0f} BΔ{float(contrast[i]):.2f}',fontsize=7);ax.set_xticks([]);ax.set_yticks([]);samples.append({'group':label,'id':sid,'height_delta':float(height_delta[i]),'feature_contrast':float(contrast[i])})
            axes[row,0].set_ylabel(label,fontsize=7)
        fig.tight_layout();fig.savefig('diagnostics/i61d-ankle-height-errors.png',dpi=130);plt.close(fig);report['montage_samples']=samples
write('diagnostics/i61d-ankle-height.json',report);print('ANKLE_HEIGHT',json.dumps({name:{k:{a:b for a,b in g.items() if a!='brightness_mean_map'} for k,g in d.items()} for name,d in report['datasets'].items()}));print('BOOT_MINUS_SNEAKER_HEAD14',report['boot_minus_sneaker_head14'])
p=Path('analysis-ledger.json');rows=read(p) if p.exists() else [];rows.append({'name':'i61d-ankle-height-diagnosis','source':__file__,'source_hash':sha(__file__),'inputs':{'checkpoint':sha('iter-61.pt'),**{n:sha('cache/'+n+'.pt') for n in ['i59-centered-parity-practice','i59-centered-parity-development']},**{n:sha(n+'.pt') for n in ['practice','development']},**{n:sha('diagnostics/'+n+'.pt') for n in ['i36-pocket-top-practice','i36-pocket-top-development']}},'new_model_evaluations':0,'cached_score_operations':'Fixed brightness spatial contrast, head-map inspection, pixel-height geometry and documented first-ID samples; no edited scores, fitted threshold or candidate search.'});write(p,rows)
r=read('research-state.json');r.update(updated_unix=time.time(),next='Inspect61d ankle-height hard-group evidence and image montage. Fixed B14 upper-right-minus-left contrast and independent pixel height may show whether missed boots retain a usable shape signal. Do not author an amplification if it merely reinforces current errors. Current59 first-layer caches remain required.');write('research-state.json',r)
