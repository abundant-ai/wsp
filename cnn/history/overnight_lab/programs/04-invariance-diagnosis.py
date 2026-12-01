from lab import *
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

it=Iteration(4,__file__)
initial=cached('i01-baseline')
dim=it.probe('initial.pt',tag='dim-practice',split='all',transform=lambda x:x*.75,keep=True)
mirror=it.probe('initial.pt',tag='mirror-practice',split='all',transform=lambda x:x.flip(-1),keep=True)
report={}
for name,out in [('dim',dim),('mirror',mirror)]:
    z,y=initial['z'],initial['y'];pred=z.argmax(1)
    report[name]={'paired':paired(initial,out),'groups':{}}
    for true,predicted in [(2,2),(2,4),(4,4),(4,2),(6,6),(6,4),(4,6),(0,0),(0,6),(6,0)]:
        mask=(y==true)&(pred==predicted)
        report[name]['groups'][f'{LABELS[true]}_as_{LABELS[predicted]}']={'count':int(mask.sum()),'coat_pullover_margin_change':float(((out['z'][:,4]-out['z'][:,2])-(z[:,4]-z[:,2]))[mask].mean()),'coat_shirt_margin_change':float(((out['z'][:,4]-out['z'][:,6])-(z[:,4]-z[:,6]))[mask].mean()),'changed_predictions':torch.bincount(out['z'][mask].argmax(1),minlength=10).tolist()}
print('INVARIANCE',json.dumps(report));write('diagnostics/i04-invariance.json',report)

s=state('initial.pt');w=s['head.weight'].view(10,16,5,5)
print('COAT_DIFFERENTIAL_WEIGHTS',json.dumps({str(k):{'coat_minus_pullover':(w[4,k]-w[2,k]).tolist(),'coat_minus_shirt':(w[4,k]-w[6,k]).tolist(),'conv2':s['conv2.weight'][k].tolist()} for k in [0,3,8,15]}))
fig,ax=plt.subplots(6,12,figsize=(18,10))
pred=initial['z'].argmax(1);y=initial['y']
for row,(true,predicted) in enumerate([(2,2),(2,4),(4,4),(4,2),(6,6),(6,4)]):
    ids=torch.where((y==true)&(pred==predicted))[0][:12]
    for col,i in enumerate(ids):
        ax[row,col].imshow(it.data['x'][i,0],cmap='gray',vmin=0,vmax=1)
        ax[row,col].set_title(f'id {int(i)}',fontsize=7);ax[row,col].set_xticks([]);ax[row,col].set_yticks([])
    ax[row,0].set_ylabel(f'{LABELS[true]}\nas {LABELS[predicted]}')
fig.tight_layout();fig.savefig('diagnostics/i04-clothing-errors.png',dpi=120);plt.close(fig)
fig,ax=plt.subplots(4,6,figsize=(12,8))
for row,k in enumerate([0,3,8,15]):
    for col,c in enumerate([0,2,3,4,6]):
        ax[row,col].imshow(w[c,k],cmap='coolwarm',vmin=-.25,vmax=.25)
        ax[row,col].set_title(f'{LABELS[c]}, ch{k}',fontsize=8)
    ax[row,5].imshow(s['conv2.weight'][k].sum(0),cmap='coolwarm');ax[row,5].set_title(f'ch{k} kernel sum')
for a in ax.flat:a.set_xticks([]);a.set_yticks([])
fig.tight_layout();fig.savefig('diagnostics/i04-coat-head-maps.png',dpi=120);plt.close(fig)
it.finish(it.base,'Brightness and horizontal-reflection controls diagnose existing coat/pullover/shirt computation. No new edit selected; saved labeled error montages and head maps for direct inspection.')
write('research-state.json',{'iteration':4,'incumbent':'iter-04.pt','next':'Inspect error montage, brightness and reflection responses, and spatial readout before designing a feature edit.'})
