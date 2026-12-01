from lab import *
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
check_open()
report={'feature':'Existing upper-pocket B4 row1,col2; inspect bag handles versus clothing necklines. No new readout coefficient or candidate scoring.','datasets':{}}
for name,cache in [('practice','i36-pocket-top-practice'),('development','i50-pocket-footwear-development')]:
    a=cached(cache);y=a['y'];pred=a['z'].argmax(1);v=a['b'][:,4,1,2]
    groups={}
    for label,mask in [('correct_bag',(y==8)&(pred==8)),('missed_bag',(y==8)&(pred!=8)),('false_bag',(y!=8)&(pred==8)),('correct_top',(y==0)&(pred==0)),('correct_shirt',(y==6)&(pred==6))]:
        if mask.any():groups[label]={'count':int(mask.sum()),'pocket_mean':float(v[mask].mean()),'pocket_quantiles':v[mask].quantile(torch.tensor([.25,.5,.75,.9])).tolist(),'truth_counts':torch.bincount(y[mask],minlength=10).tolist(),'prediction_counts':torch.bincount(pred[mask],minlength=10).tolist()}
    report['datasets'][name]=groups
    if name=='development':
        data=torch.load('development.pt',weights_only=True);fig,axes=plt.subplots(4,8,figsize=(13,7));samples=[]
        for row,(title,mask) in enumerate([('missed bag',(y==8)&(pred!=8)),('false bag',(y!=8)&(pred==8)),('correct bag',(y==8)&(pred==8)),('correct top',(y==0)&(pred==0))]):
            ids=torch.where(mask)[0][:8]
            for col,i in enumerate(ids):
                sid=int(a['ids'][i]);axes[row,col].imshow(data['x'][sid,0],cmap='gray',vmin=0,vmax=1);axes[row,col].set_title(f'{sid} {LABELS[int(y[i])]}->{LABELS[int(pred[i])]}\npocket {float(v[i]):.3f}',fontsize=7);axes[row,col].axis('off');samples.append({'group':title,'id':sid,'truth':int(y[i]),'prediction':int(pred[i]),'pocket':float(v[i])})
            axes[row,0].set_ylabel(title)
        fig.tight_layout();fig.savefig('diagnostics/i51b-bag-handle-examples.png',dpi=130);plt.close(fig);report['samples']=samples
write('diagnostics/i51b-bag-handle-diagnosis.json',report);print('BAG_HANDLE_DIAGNOSIS',json.dumps(report['datasets']))
p=Path('analysis-ledger.json');rows=read(p) if p.exists() else [];rows.append({'name':'i51b-bag-handle-diagnosis','source':__file__,'source_hash':sha(__file__),'inputs':{'practice':sha('cache/i36-pocket-top-practice.pt'),'development':sha('cache/i50-pocket-footwear-development.pt'),'images':sha('development.pt')},'new_model_evaluations':0,'cached_score_operations':'Existing feature statistics and first-eight-ID error samples only; no candidate scoring.'});write(p,rows)
inc=read('incumbent.json');prefix=read('diagnostics/prefix-audit.json');formula=read('diagnostics/weight-formula-audit.json')
assert inc['iteration']==51 and not prefix['errors'] and not formula['errors']
r=read('research-state.json');r.update(updated_unix=time.time(),iteration=51,next_iteration=52,incumbent=inc['checkpoint'],incumbent_hash=inc['hash'])
r['audits']={'formula_candidates':formula['verified_candidates'],'formula_errors':formula['errors'],'prefix_through':prefix['through_iteration'],'probes':prefix['probes'],'image_evaluations':prefix['image_evaluations'],'prefix_errors':prefix['errors'],'compact_inputs':'diagnostics/replay-inputs/ holds source-bound activation means, including48 and49.'}
r['recent_negative_results']+=['48 unilateral B3->B14 consolidation loses9 confirmation and2 development examples. 49 balanced kernel/head merge loses4 confirmation and9 development; both rejected.','50 pocket sole countercue is mostly absent on actual heel-readout regressions. Existing B2 sleeve contrast reinforces top/shirt errors; no readout.','50d shirt-offset self-transition report corrected in immutable50e; actual boundary rows unchanged. All major shirt-offset boundaries regress.','51 nonnegative brightness projection ties confirmation and loses1 development example; rejected, first layer remains initial.']
r['reference_artifacts']['full_current_development_cache']='i50-pocket-footwear-development'
r['next']='Inspect51b natural bag-handle feature statistics and first-ID montage. Upper-pocket feature may detect handles but clothing neckline confounds must be checked before any new readout. No candidate authored or selection made.'
write('research-state.json',r)
