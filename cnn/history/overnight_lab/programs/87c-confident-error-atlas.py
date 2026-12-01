from lab import *
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
check_open()
assert sha('iter-87.pt')==sha('i84-centered-forefoot-pocket-readout.pt')
report={'scope':'Current84 error structure across all classes. Fixed top1-minus-top2 margin bins and true-label ranks; image cohorts are first8 canonical IDs per trueclass among wrong predictions with top-two margin>=2. No score edit, threshold-based checkpoint selection, candidate search or fitting. Development remains originaltraining.','datasets':{}}
for name in ['practice','development']:
    a=cached('i84-centered-forefoot-'+name);z=a['z'];y=a['y'];values=z.topk(2,dim=1).values;pred=z.argmax(1);margin=values[:,0]-values[:,1];wrong=pred!=y;order=z.argsort(dim=1,descending=True,stable=True);rank=(order==y[:,None]).long().argmax(1)+1;edges=[0,.5,1,2,4,float('inf')]
    hist=[{'lower_inclusive':lo,'upper_exclusive':hi if math.isfinite(hi) else None,'errors':int((wrong&(margin>=lo)&(margin<hi)).sum())} for lo,hi in zip(edges[:-1],edges[1:])]
    groups={LABELS[c]:{'errors':int((wrong&(y==c)).sum()),'high_margin_errors':int((wrong&(y==c)&(margin>=2)).sum()),'high_margin_predicted_counts':torch.bincount(pred[wrong&(y==c)&(margin>=2)],minlength=10).tolist()} for c in range(10)}
    report['datasets'][name]={'topk_accuracy':{str(k):float((rank<=k).float().mean()*100) for k in [1,2,3,5]},'wrong_true_rank_counts':torch.bincount(rank[wrong],minlength=11).tolist(),'wrong_top2_margin_bins':hist,'classes':groups}
    if name=='development':
        data=torch.load('development.pt',weights_only=True);samples=[]
        for page in range(2):
            fig,axes=plt.subplots(5,8,figsize=(14,11))
            for row,c in enumerate(range(page*5,(page+1)*5)):
                ids=torch.where(wrong&(y==c)&(margin>=2))[0][:8]
                for col in range(8):
                    ax=axes[row,col]
                    if col>=len(ids):ax.axis('off');continue
                    i=ids[col];sid=int(a['ids'][i]);ax.imshow(data['x'][sid,0],cmap='gray',vmin=0,vmax=1);ax.set_title(f'{sid} ->{LABELS[int(pred[i])]}\nm{float(margin[i]):.2f} rank{int(rank[i])}',fontsize=7);ax.set_xticks([]);ax.set_yticks([]);samples.append({'id':sid,'truth':c,'predicted':int(pred[i]),'top2_margin':float(margin[i]),'true_rank':int(rank[i])})
                axes[row,0].set_ylabel(LABELS[c],fontsize=8)
            fig.tight_layout();fig.savefig('diagnostics/i87c-confident-errors-'+str(page)+'.png',dpi=130);plt.close(fig)
        report['samples']=samples
write('diagnostics/i87c-confident-error-atlas.json',report);print('CONFIDENT_ERROR_ATLAS',json.dumps(report['datasets']))
p=Path('analysis-ledger.json');rows=read(p) if p.exists() else [];rows.append({'name':'i87c-confident-error-atlas','source':__file__,'source_hash':sha(__file__),'inputs':{'practice_cache':sha('cache/i84-centered-forefoot-practice.pt'),'development_cache':sha('cache/i84-centered-forefoot-development.pt'),'development_images':sha('development.pt')},'new_model_evaluations':0,'cached_score_operations':'Existing true-label ranks, fixed top-two-margin histograms and first-ID high-margin error images. No edited logits, fitted parameter or selection.'});write(p,rows)
r=read('research-state.json');r.update(updated_unix=time.time(),next='Inspect87c current84 high-margin error atlas acrossallclasses and true-label ranks toground a distinct mechanism.87b B14gradient proxy corr.317 andRMSerror.05355 versus exacttermRMS.05472 is inadequate; do not applycounterterm or exploit incidental groupmeans as a differentreadout.85monotonefamily and87lateralreplacementclosed. Current84 selected through87; audit/copy tasks trackedlocally.');write('research-state.json',r)
