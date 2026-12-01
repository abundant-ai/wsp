from lab import *
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
check_open()
report={'scope':'Fixed reuse hypothesis for existing selected pocket4: enclosed dark openings between sandal forefoot straps. Mean pooled rows2:4,cols1:3 covers input y8:22,x4:18, distinct from the previously rejected lower-right heel countercue. Region fixed anatomically, no location/threshold/gain search. Inspect actual sandal/sneaker errors before any extra readout. No new classifier scores or model forwards.','datasets':{}}
for name,tag in [('practice','i59-centered-parity-practice'),('development','i59-centered-parity-development')]:
    a=cached(tag);y=a['y'];pred=a['z'].argmax(1);v=a['b'][:,4,2:4,1:3].mean((1,2));groups={}
    for true,called in [(5,5),(5,7),(7,5),(7,7),(5,9),(9,5),(9,9)]:
        m=(y==true)&(pred==called);vv=v[m];groups[LABELS[true]+'_as_'+LABELS[called]]={'count':int(m.sum()),'cue_mean':float(vv.mean()) if len(vv) else None,'active_count':int((vv>0).sum()),'quartiles':vv.quantile(torch.tensor([.25,.5,.75])).tolist() if len(vv) else []}
    near=(pred!=5)&(a['z'].max(1).values-a['z'][:,5]<1)
    groups['current_non_sandal_within_one_margin']={LABELS[c]:{'count':int((near&(y==c)).sum()),'cue_mean':float(v[near&(y==c)].mean()) if (near&(y==c)).any() else None} for c in range(10)}
    report['datasets'][name]=groups
    if name=='development':
        data=torch.load('development.pt',weights_only=True);fig,axes=plt.subplots(4,8,figsize=(13,8));samples=[]
        for row,(true,called) in enumerate([(5,7),(7,5),(5,5),(7,7)]):
            margin=a['z'][:,5]-a['z'][:,7];ids=torch.where((y==true)&(pred==called)&(margin.abs()<1))[0][:8]
            for col in range(8):
                ax=axes[row,col]
                if col>=len(ids):ax.axis('off');continue
                i=ids[col];sid=int(a['ids'][i]);ax.imshow(data['x'][sid,0],cmap='gray',vmin=0,vmax=1);ax.set_title(f'{sid} P{float(v[i]):.3f}\nm{float(margin[i]):+.2f}',fontsize=7);ax.set_xticks([]);ax.set_yticks([]);samples.append({'id':sid,'true':true,'predicted':called,'cue':float(v[i]),'sandal_minus_sneaker_margin':float(margin[i])})
            axes[row,0].set_ylabel(LABELS[true]+'_as_'+LABELS[called],fontsize=7)
        fig.tight_layout();fig.savefig('diagnostics/i83b-forefoot-pocket-errors.png',dpi=130);plt.close(fig);report['samples']=samples;report['montage_selection']='First8 canonical IDs in each group within one unit of sandal-sneaker margin, not sorted by proposed cue or any edit outcome.'
write('diagnostics/i83b-forefoot-pocket.json',report);print('FOREFOOT_POCKET',json.dumps(report['datasets']))
p=Path('analysis-ledger.json');rows=read(p) if p.exists() else [];rows.append({'name':'i83b-forefoot-pocket','source':__file__,'source_hash':sha(__file__),'inputs':{'practice_cache':sha('cache/i59-centered-parity-practice.pt'),'development_cache':sha('cache/i59-centered-parity-development.pt'),'development_images':sha('development.pt')},'new_model_evaluations':0,'cached_score_operations':'One fixed anatomical mean of existing pocket activations; existing predictions/margins define cohorts only. No alternate logits, fitting or selection.'});write(p,rows)
r=read('research-state.json');r.update(updated_unix=time.time(),next='Inspect83b existing pocket4 over fixed forefoot region for sandal strap openings. Need actual hard-group separation and montage evidence before a head edit; no spatial/gain sweep.83 tangent projection gained2confirmation but lost3development, rejected under strict rule; no channel subset/strength tuning.82 equal diagonal average also rejected before capacity cost. Current59 remains through83.');write('research-state.json',r)
