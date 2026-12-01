from lab import *
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

it=Iteration(50,__file__)
x=torch.zeros(11,1,28,28);x[0,:,12:24,3:27]=.8
x[1]=x[0];x[1,:,19:24,16:23]=0
x[2]=x[0];x[2,:,19:24,16:27]=0
x[3]=x[0];x[3,:,12:24,16:23]=0
x[4]=x[0];x[4,:,17:24,13:23]=0
x[5]=x[0];x[5,:,19:24,16:23]=.4
x[6]=.8;x[7]=0
x[8]=x[0];x[8,:,17:21,16:23]=0
x[9]=x[0];x[9,:,19:24,16:25]=0
x[10]=x[0];x[10,:,19:24,16:26]=0
names=['flat_sole','heel_cavity','no_right_heel','vertical_gap','wide_deep_cavity','shallow_dark_cavity','uniform_bright','uniform_dark','closed_stripe','two_pixel_heel','one_pixel_heel']
syn=it.probe(tag='pocket-shoe-synthetic',ids=torch.arange(11),transform=lambda _:x.cuda(),keep=True)
heel=cached('i42-edge-cavity-synthetic')
r={'synthetic':{name:{'heel_cells':heel['b'][i,4,3:,3:].tolist(),'pocket_cells':syn['b'][i,4,3:,3:].tolist()} for i,name in enumerate(names)},'datasets':{}}
it.use_data('development.pt');dev=it.probe(tag='pocket-footwear-development',ids=torch.arange(50000),cache='i02-development-baseline',keep=True)
print('BASELINE_LOGIT_MAX_ERROR',float((dev['z']-diag('i36-pocket-top-development')['z']).abs().max()))
for name,features,old,new in [('practice',cached('i36-pocket-top-practice'),diag('i42-edge-cavity-practice'),diag('i45-original-layer-heel-practice')),('development',dev,diag('i45-original-layer-cavity-control-development'),diag('i45-original-layer-heel-development'))]:
    # Reconstruct the already-observed heel component from its fixed -2 readout.
    h=(old['z'][:,7]-new['z'][:,7])/2;c=features['b'][:,4,3:,3:].sum((1,2))
    y=features['y'];pred=features['z'].argmax(1);a=old['z'].argmax(1);b=new['z'].argmax(1);g={}
    masks={'readout_rescued':(a!=y)&(b==y),'readout_regressed':(a==y)&(b!=y)}
    for true,predicted in [(5,5),(5,7),(7,7),(7,9),(9,9),(9,7)]:masks[f'{LABELS[true]}_as_{LABELS[predicted]}']=(y==true)&(pred==predicted)
    for label,mask in masks.items():g[label]={'count':int(mask.sum()),'heel_mean':float(h[mask].mean()),'pocket_mean':float(c[mask].mean()),'difference_mean':float((h-c)[mask].mean()),'pocket_quartiles':c[mask].quantile(torch.tensor([.25,.5,.75])).tolist()}
    r['datasets'][name]=g
    if name=='development':
        fig,axes=plt.subplots(2,10,figsize=(15,4.5))
        for row,label in enumerate(['readout_rescued','readout_regressed']):
            ids=torch.where(masks[label])[0][:10]
            for col,ax in enumerate(axes[row]):
                if col>=len(ids):ax.axis('off');continue
                i=ids[col];sid=int(features['ids'][i]);ax.imshow(it.data['x'][sid,0],cmap='gray',vmin=0,vmax=1);ax.set_title(f'{sid} {LABELS[int(y[i])]}\nH{float(h[i]):.2f} C{float(c[i]):.2f}',fontsize=7);ax.set_xticks([]);ax.set_yticks([])
            axes[row,0].set_ylabel(label,fontsize=7)
        fig.tight_layout();fig.savefig('diagnostics/i50-heel-countercue-errors.png',dpi=130);plt.close(fig)
write('diagnostics/i50-sole-countercue.json',r);print('SOLE_COUNTERCUE',json.dumps(r))
it.finish(it.base,'Measured the existing pocket feature on shoe synthetic patterns and captured its development activations. Compared this potential closed-stripe counter-cue with previously observed heel-readout rescues/regressions. No coefficient fitting, new readout or selection.')
r=read('research-state.json');r.update(iteration=50,next_iteration=51,incumbent='iter-50.pt',incumbent_hash=sha('iter-50.pt'),updated_unix=time.time(),next='Inspect whether lower-right pocket activations distinguish closed-stripe heel false positives from real heel rescues. If counter-cue is supported, a fixed paired readout in the unselected balanced B3-free branch can preserve top pocket4; otherwise do not add it merely to offset capacity loss.');write('research-state.json',r)
