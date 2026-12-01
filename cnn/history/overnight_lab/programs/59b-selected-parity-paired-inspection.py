from lab import *
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
check_open()
report={}
for name,oldname,newname,datafile in [('practice','i36-pocket-top-practice','i59-centered-parity-practice','practice.pt'),('development','i36-pocket-top-development','i59-centered-parity-development','development.pt')]:
    old=diag(oldname);new=diag(newname);y=old['y'];op=old['z'].argmax(1);np=new['z'].argmax(1);rescued=(op!=y)&(np==y);regressed=(op==y)&(np!=y)
    r={'rescued':int(rescued.sum()),'regressed':int(regressed.sum()),'rescues_by_class':torch.bincount(y[rescued],minlength=10).tolist(),'regressions_by_class':torch.bincount(y[regressed],minlength=10).tolist(),'rescued_ids':old['ids'][rescued].tolist(),'regressed_ids':old['ids'][regressed].tolist(),'source_hashes':{'old':sha('diagnostics/'+oldname+'.pt'),'new':sha('diagnostics/'+newname+'.pt'),'data':sha(datafile)}}
    if name=='practice':
        for split in ['screen','confirm']:
            ix=split_ids(split);r[split]={'count':len(ix),'rescued':int(rescued[ix].sum()),'regressed':int(regressed[ix].sum()),'old_accuracy':metrics(old['z'][ix],y[ix])['accuracy'],'new_accuracy':metrics(new['z'][ix],y[ix])['accuracy']}
    data=torch.load(datafile,weights_only=True);fig,axes=plt.subplots(2,10,figsize=(15,4.5));samples=[]
    for row,(label,mask) in enumerate([('rescued',rescued),('regressed',regressed)]):
        ids=torch.where(mask)[0][:10]
        for col,ax in enumerate(axes[row]):
            if col>=len(ids):ax.axis('off');continue
            i=ids[col];sid=int(old['ids'][i]);ax.imshow(data['x'][sid,0],cmap='gray',vmin=0,vmax=1);ax.set_title(f'{sid} {LABELS[int(y[i])]}\n{LABELS[int(op[i])]}->{LABELS[int(np[i])]}',fontsize=7);ax.set_xticks([]);ax.set_yticks([]);samples.append({'group':label,'id':sid,'truth':int(y[i]),'old':int(op[i]),'new':int(np[i])})
        axes[row,0].set_ylabel(label)
    fig.tight_layout();fig.savefig(f'diagnostics/i59b-selected-parity-{name}.png',dpi=130);plt.close(fig);r['montage_selection']='First10 IDs in each paired group, no feature/margin ranking';r['montage_samples']=samples;report[name]=r
write('diagnostics/i59b-selected-parity-paired.json',report);print('SELECTED_PARITY_PAIRED',json.dumps({name:{k:v for k,v in r.items() if k not in ['rescued_ids','regressed_ids','montage_samples','source_hashes']} for name,r in report.items()}))
p=Path('analysis-ledger.json');rows=read(p) if p.exists() else [];rows.append({'name':'i59b-selected-parity-paired-inspection','source':__file__,'source_hash':sha(__file__),'inputs':{n:sha('diagnostics/'+n+'.pt') for n in ['i36-pocket-top-practice','i36-pocket-top-development','i59-centered-parity-practice','i59-centered-parity-development']},'data_inputs':{'practice':sha('practice.pt'),'development':sha('development.pt')},'new_model_evaluations':0,'cached_score_operations':'Existing paired prediction changes and first-ID image sample only; no new candidate scores.'});write(p,rows)
r=read('research-state.json');r.update(updated_unix=time.time(),uncertainty='Latest parity addition gains2/3000confirmation and11/50000development examples, but loses2/4000all-practice examples (screen loses4). Repeated adaptive testing; mixed small effects. No final/reference evaluation read.',next='Selected59 changes conv1 filter5: initial A caches invalid. Inspect59b paired images and class changes; do not tune to individual changes. Next verify half-turn symmetry of selected first-layer5 and natural translation behavior against pre-parity36 using logged probes. Such controls do not select checkpoints from transformed accuracy. Formula audit now supports59 mean-logit input.')
write('research-state.json',r)
