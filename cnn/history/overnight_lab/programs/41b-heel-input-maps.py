from lab import *
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
check_open()
a=cached('i41-open-cavity-practice');data=torch.load('practice.pt',weights_only=True);s=state('iter-41.pt');dc=s['conv1.weight'][3].sum();w=s['conv1.weight'][6,0];g=(w[:,2].sum()-w[:,0].sum())/2
ids=[3667,3748,3830,3749,3854,3168]
fig,axes=plt.subplots(len(ids),5,figsize=(12,12))
records={}
for row,i in enumerate(ids):
    maps=[data['x'][i,0],(a['a'][i,3]-s['conv1.bias'][3])/dc,a['a'][i,4]/s['conv1.bias'][4],(a['a'][i,6]-s['conv1.bias'][6])/g,a['b'][i,4]]
    names=['raw image','A3 brightness','A4 dark/edge','A6 right edge','new B4 cavity']
    for col,(name,mat) in enumerate(zip(names,maps)):
        ax=axes[row,col];im=ax.imshow(mat,cmap='gray' if col<2 else 'viridis');ax.set_title(name,fontsize=8);ax.set_xticks([]);ax.set_yticks([]);fig.colorbar(im,ax=ax,fraction=.045)
    axes[row,0].set_ylabel(f'{i} {LABELS[int(a["y"][i])]}',fontsize=8)
    records[str(i)]={'class':int(a['y'][i]),'brightness_lower_right':maps[1][7:,7:].tolist(),'dark_lower_right':maps[2][7:,7:].tolist(),'right_edge_lower_right':maps[3][7:,7:].tolist(),'cavity_map':maps[4].tolist()}
fig.tight_layout();fig.savefig('diagnostics/i41b-heel-input-maps.png',dpi=130);plt.close(fig)
write('diagnostics/i41b-heel-input-maps.json',records)
p=Path('analysis-ledger.json');rows=read(p) if p.exists() else [];rows.append({'name':'i41b-heel-input-maps','source':__file__,'source_hash':sha(__file__),'inputs':{'cache':sha('cache/i41-open-cavity-practice.pt'),'practice':sha('practice.pt'),'checkpoint':sha('iter-41.pt')},'ids':ids,'new_model_evaluations':0,'cached_score_operations':'None; normalized input feature maps only.'});write(p,rows)
r=read('research-state.json');r.update(updated_unix=time.time(),next='Inspect raw A3 brightness, A4 dark/edge and A6 right-edge maps for missed low boots and stripe confounds. Iteration41 removes flat-sole synthetic response but fails the closed-stripe control; no readout. Consider a right-wall edge cue only if maps support missing thin-heel brightness.');write('research-state.json',r)
print('HEEL_INPUT_MAPS_SAVED',ids)
