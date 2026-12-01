"""Inspect cached paired predictions and features; no new model evaluations."""
from lab import *
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

check_open()
base=cached('i17-footwear-offset-practice');out=cached('i22-shirt-texture-practice')
data=torch.load('practice.pt',weights_only=True);y=out['y'];before=base['z'].argmax(1);after=out['z'].argmax(1)
masks={'rescued':(before!=y)&(after==y),'regressed':(before==y)&(after!=y)}
report={};fig,ax=plt.subplots(2,12,figsize=(18,5))
for row,(name,mask) in enumerate(masks.items()):
    ids=torch.where(mask)[0];records=[]
    for col,i in enumerate(ids):
        records.append({'id':int(i),'true':LABELS[int(y[i])],'before':LABELS[int(before[i])],'after':LABELS[int(after[i])],'shirt_score_change':float(out['z'][i,6]-base['z'][i,6]),'feature_map':out['b'][i,4].tolist()})
        if col<6:
            ax[row,2*col].imshow(data['x'][i,0],cmap='gray',vmin=0,vmax=1)
            ax[row,2*col].set_title(f'{int(i)} {LABELS[int(y[i])]}\n{LABELS[int(before[i])]} -> {LABELS[int(after[i])]}',fontsize=8)
            ax[row,2*col+1].imshow(out['b'][i,4],cmap='magma',vmin=0,vmax=.15)
    report[name]=records;ax[row,0].set_ylabel(name)
for a in ax.flat:a.set_xticks([]);a.set_yticks([])
fig.tight_layout();fig.savefig('diagnostics/i22b-texture-paired-errors.png',dpi=120);plt.close(fig)
write('diagnostics/i22b-texture-paired-errors.json',report)
print('PAIRED_ERRORS',json.dumps({k:[{kk:vv for kk,vv in r.items() if kk!='feature_map'} for r in rows] for k,rows in report.items()}))
log=read('analysis-ledger.json') if Path('analysis-ledger.json').exists() else []
log.append({'at_unix':time.time(),'source':__file__,'source_hash':sha(__file__),'inputs':{p:sha(p) for p in ['cache/i17-footwear-offset-practice.pt','cache/i22-shirt-texture-practice.pt']},'kind':'cached paired-error statistics and visualization','new_model_evaluations':0})
write('analysis-ledger.json',log)
