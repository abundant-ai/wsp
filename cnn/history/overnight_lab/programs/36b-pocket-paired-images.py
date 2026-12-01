from lab import *
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
check_open()
records={}
for name,oldname,newname,datapath in [('practice','i17-footwear-offset-practice','i36-pocket-top-practice','practice.pt'),('development','i17-footwear-offset-development','i36-pocket-top-development','development.pt')]:
    a=diag(oldname);b=diag(newname);data=torch.load(datapath,weights_only=True)
    old=a['z'].argmax(1);new=b['z'].argmax(1);y=a['y'];positions=torch.where(old!=new)[0]
    ncols=4 if name=='practice' else 6;nrows=math.ceil(len(positions)/ncols)
    fig,axes=plt.subplots(nrows,ncols,figsize=(ncols*2,nrows*2.2),squeeze=False)
    details=[]
    for ax,pos in zip(axes.flat,positions):
        sid=int(a['ids'][pos]);truth=int(y[pos]);op=int(old[pos]);np=int(new[pos]);delta=float(b['z'][pos,0]-a['z'][pos,0]);kind='rescue' if np==truth else ('regression' if op==truth else 'still wrong')
        ax.imshow(data['x'][sid,0],cmap='gray',vmin=0,vmax=1);ax.set_title(f'{sid} true:{LABELS[truth]}\n{LABELS[op]} -> {LABELS[np]} +{delta:.2f}\n{kind}',fontsize=7)
        ax.set_xticks([]);ax.set_yticks([])
        details.append({'id':sid,'truth':truth,'old':op,'new':np,'top_logit_change':delta,'kind':kind})
    for ax in list(axes.flat)[len(positions):]:ax.axis('off')
    fig.tight_layout();fig.savefig(f'diagnostics/i36b-pocket-changes-{name}.png',dpi=130);plt.close(fig)
    records[name]={'data_hash':sha(datapath),'old_diagnostic_hash':sha('diagnostics/'+oldname+'.pt'),'new_diagnostic_hash':sha('diagnostics/'+newname+'.pt'),'examples':details}
write('diagnostics/i36b-pocket-images.json',records)
p=Path('analysis-ledger.json');rows=read(p) if p.exists() else [];rows.append({'name':'i36b-pocket-paired-images','source':__file__,'source_hash':sha(__file__),'inputs':{name:{k:v for k,v in r.items() if k!='examples'} for name,r in records.items()},'new_model_evaluations':0,'cached_score_operations':'Observed top-logit differences only; no candidate recomputation.'});write(p,rows)
write('research-state.json',{'iteration':36,'incumbent':'iter-36.pt','accepted_changes':'Five head biases plus normalized brightness upper-pocket stencil in conv2 channel4 and top readout2 at B[4,1,2].','metrics':{'confirmation':84.366666,'development':83.86,'all_practice':84.45},'next':'Inspect paired images. New feature gain is only1 confirmation/4 development examples and needs final reserved evaluation. Pending separate hypothesis: preserve mean conv2 preactivation when consolidating brightness channel2 into3. Channel4 is now occupied by the selected pocket feature.'})
print('PAIRED_IMAGE_COUNTS',json.dumps({k:len(v['examples']) for k,v in records.items()}))
