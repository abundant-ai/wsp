from lab import *
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
check_open()
report={'region':'Fixed midfoot region B rows2:4,columns1:4, excluding lowest sole row and rear-most column. Inspect vertically sustained narrow openings; no region/gain search.','datasets':{}}
for name,cache,current,datafile in [('practice','i64-opposed-coincidence-practice','i59-centered-parity-practice','practice.pt'),('development','i65-opposed-gap-readout-development','i59-centered-parity-development','development.pt')]:
    a=cached(cache);ref=diag(current);y=a['y'];pred=ref['z'].argmax(1);f=a['b'][:,4];v=f[:,2:4,1:4].sum((1,2));groups={};masks={}
    for true,predicted in [(5,5),(5,7),(5,9),(7,7),(7,5),(9,9),(9,5)]:masks[f'{LABELS[true]}_as_{LABELS[predicted]}']=(y==true)&(pred==predicted)
    for label,mask in masks.items():
        groups[label]={'count':int(mask.sum()),'region_sum_mean':float(v[mask].mean()) if mask.any() else None,'active_fraction':float((v[mask]>0).float().mean()) if mask.any() else None,'quantiles':v[mask].quantile(torch.tensor([.25,.5,.75,.9])).tolist() if mask.any() else [],'mean_map':f[mask].mean(0).tolist() if mask.any() else []}
    report['datasets'][name]=groups
    if name=='development':
        data=torch.load(datafile,weights_only=True);fig,axes=plt.subplots(3,8,figsize=(13,6));samples=[]
        for row,label in enumerate(['sandal_as_sneaker','sneaker_as_sneaker','boot_as_boot']):
            ids=torch.where(masks[label])[0];ids=ids[torch.argsort(v[ids],descending=True)[:8]]
            for col,i in enumerate(ids):
                sid=int(a['ids'][i]);ax=axes[row,col];ax.imshow(data['x'][sid,0],cmap='gray',vmin=0,vmax=1);ax.set_title(f'{sid} {LABELS[int(y[i])]}\ngap sum{float(v[i]):.3f}',fontsize=7);ax.set_xticks([]);ax.set_yticks([]);samples.append({'group':label,'id':sid,'feature':float(v[i])})
            axes[row,0].set_ylabel(label,fontsize=7)
        fig.tight_layout();fig.savefig('diagnostics/i66b-opposed-gap-shoe-examples.png',dpi=130);plt.close(fig);report['montage_selection']='Top8 feature responders within each documented group; this is activation inspection, not a representative error-rate sample.';report['samples']=samples
write('diagnostics/i66b-opposed-gap-sandals.json',report);print('OPPOSED_GAP_SANDALS',json.dumps({name:{k:{a:b for a,b in v.items() if a!='mean_map'} for k,v in d.items()} for name,d in report['datasets'].items()}))
p=Path('analysis-ledger.json');rows=read(p) if p.exists() else [];rows.append({'name':'i66b-opposed-gap-sandal-diagnosis','source':__file__,'source_hash':sha(__file__),'inputs':{**{n:sha('cache/'+n+'.pt') for n in ['i64-opposed-coincidence-practice','i65-opposed-gap-readout-development']},**{n:sha('diagnostics/'+n+'.pt') for n in ['i59-centered-parity-practice','i59-centered-parity-development']},'development_images':sha('development.pt')},'new_model_evaluations':0,'cached_score_operations':'Fixed semantic midfoot feature region on current natural groups and strongest-response image inspection; no edited logits, region/gain fit or candidate search.'});write(p,rows)
r=read('research-state.json');r.update(updated_unix=time.time(),next='Inspect66b whether narrow vertical gap coincidence encodes sandal strap openings in natural missed sandals rather than only easy sandals or closed-shoe seams. Fixed midfoot region was selected from anatomy before statistics, not by candidate accuracy. No readout authored. Current selected59 retained through66; do not sweep gap gain/thresholds.');write('research-state.json',r)
