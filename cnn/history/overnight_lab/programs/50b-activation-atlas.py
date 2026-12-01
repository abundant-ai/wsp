from lab import *
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
check_open()
a=cached('i50-pocket-footwear-development');data=torch.load('development.pt',weights_only=True)
records={}
for page in range(4):
    fig,axes=plt.subplots(4,8,figsize=(14,8))
    for row,k in enumerate(range(page*4,page*4+4)):
        values,positions=a['b'][:,k].flatten(1).max(1);ids=torch.argsort(values,descending=True)[:8]
        selected=[]
        for col,i in enumerate(ids):
            pos=int(positions[i]);r,c=divmod(pos,5);sid=int(a['ids'][i]);truth=int(a['y'][i])
            ax=axes[row,col];ax.imshow(data['x'][sid,0],cmap='gray',vmin=0,vmax=1);ax.add_patch(Rectangle((4*c-.5,4*r-.5),10,10,fill=False,edgecolor='red',linewidth=.8));ax.set_title(f'{sid} {LABELS[truth]}\n{float(values[i]):.2f} @ {r},{c}',fontsize=7);ax.set_xticks([]);ax.set_yticks([])
            selected.append({'id':sid,'class':truth,'value':float(values[i]),'row':r,'column':c,'input_patch':[4*r,4*r+10,4*c,4*c+10]})
        axes[row,0].set_ylabel(f'B channel{k}',fontsize=8);records[str(k)]=selected
    fig.tight_layout();fig.savefig(f'diagnostics/i50b-activation-atlas-{page}.png',dpi=130);plt.close(fig)
write('diagnostics/i50b-activation-atlas.json',{'checkpoint':a['checkpoint'],'cache_hash':sha('cache/i50-pocket-footwear-development.pt'),'data_hash':sha('development.pt'),'selection':'Top8 distinct development images by each channel maximum, no class conditioning; red box is exact10x10 input receptive field.','channels':records})
p=Path('analysis-ledger.json');rows=read(p) if p.exists() else [];rows.append({'name':'i50b-activation-atlas','source':__file__,'source_hash':sha(__file__),'inputs':{'cache':sha('cache/i50-pocket-footwear-development.pt'),'development':sha('development.pt')},'new_model_evaluations':0,'cached_score_operations':'None; label-independent activation maxima and receptive-field visualization.'});write(p,rows)
r=read('research-state.json');r.update(updated_unix=time.time(),next='Inspect activation atlas i50b pages0..3 (all16 second-layer channels, exact10x10 input receptive fields). The sole counter-cue works on synthetic patterns but is mostly absent on actual readout regressions; no paired shoe readout was added. Use the atlas to ground a new mechanism.');write('research-state.json',r)
print('ACTIVATION_ATLAS_SAVED',list(records))
