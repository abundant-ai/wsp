from lab import *
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

it=Iteration(35,__file__)
def upper_pocket(s):
    dc=s['conv1.weight'][3].sum()
    # Difference between upper center and its side/lower neighborhood. DC zero.
    k=torch.tensor([[1/3,-1.,1/3],[0.,0.,0.],[0.,1/3,0.]])
    s['conv2.weight'][4].zero_();s['conv2.weight'][4,3]=k/dc
    s['conv2.bias'][4]=-.1
    s['head.weight'].view(10,16,5,5)[:,4].zero_()
p=it.edit('disconnected-upper-pocket',upper_pocket,reason='Diagnostic local contrast: dark upper-center region surrounded by bright sides and lower center. Exact zero-DC stencil on normalized brightness channel3, threshold0.1. Potential neckline feature, but may also detect silhouette edges or vertical seams. No class readout; synthetic selectivity and natural examples must establish what it measures.')
ref=cached('i17-footwear-offset-practice')
out=it.probe(p,tag='upper-pocket-practice',split='all',keep=True)
print('UNCHANGED_LOGITS',float((ref['z']-out['z']).abs().max()))
# Explicit hand-authored patterns, not dataset label evidence.
x=torch.zeros(8,1,28,28)
x[0,:,4:26,4:24]=.8
x[1]=x[0];x[1,:,4:10,12:16]=0
x[2]=x[0];x[2,:,4:26,12:16]=0
x[3]=x[0];x[3,:,4:10,8:20]=0
x[4]=x[0];x[4,:,4:10,12:16]=.4
x[5,:,10:26,4:24]=.8
x[6]=.8
x[7]=0
patterns=['filled_body','narrow_upper_pocket','vertical_dark_gap','wide_upper_pocket','shallow_upper_pocket','lowered_top_edge','uniform_bright','uniform_dark']
syn=it.probe(p,tag='upper-pocket-synthetic',ids=torch.arange(8),transform=lambda _:x.cuda(),keep=True)
print('SYNTHETIC_FEATURES',json.dumps({name:{'top_center':syn['b'][i,4,0,1:4].tolist(),'peak':float(syn['b'][i,4].max())} for i,name in enumerate(patterns)}))
y=out['y'];pred=ref['z'].argmax(1);level=out['b'][:,4,0,1:4].mean(1)
r={'source_hash':sha(__file__),'candidate_hash':sha(p),'feature':'mean ch4 row0 cols1:4','by_class':{},'hard_groups':{}}
for c in range(10):
    v=level[y==c];r['by_class'][LABELS[c]]={'mean':float(v.mean()),'quartiles':v.quantile(torch.tensor([.25,.5,.75])).tolist(),'active_fraction':float((v>0).float().mean())}
for true,wrong in [(6,6),(6,0),(6,2),(6,4),(0,0),(0,6),(2,2),(2,6),(4,4),(4,6)]:
    v=level[(y==true)&(pred==wrong)];r['hard_groups'][f'{LABELS[true]}_as_{LABELS[wrong]}']={'count':len(v),'mean':float(v.mean())}
write('diagnostics/i35-upper-pocket.json',r);print('NATURAL_FEATURE',json.dumps(r))
fig,ax=plt.subplots(5,8,figsize=(12,8))
for row,c in enumerate([0,2,3,4,6]):
    ids=torch.where(y==c)[0];ids=ids[torch.argsort(level[ids],descending=True)[:8]]
    for col,i in enumerate(ids):
        ax[row,col].imshow(it.data['x'][i,0],cmap='gray',vmin=0,vmax=1)
        ax[row,col].set_title(f'{int(i)} {LABELS[int(pred[i])]}\n{float(level[i]):.3f}',fontsize=7)
        ax[row,col].set_xticks([]);ax[row,col].set_yticks([])
    ax[row,0].set_ylabel(LABELS[c])
fig.tight_layout();fig.savefig('diagnostics/i35-upper-pocket-high.png',dpi=120);plt.close(fig)
it.finish(it.base,'Disconnected upper-pocket contrast feature diagnosed on explicit synthetic patterns and natural high responders. All natural logits are unchanged. No classification readout or selection.')
write('research-state.json',{'iteration':35,'incumbent':'iter-35.pt','next':'Inspect synthetic selectivity and natural upper-pocket responders. Distinguish neckline shape from side-edge and cloth-brightness confounds before adding any readout.'})
