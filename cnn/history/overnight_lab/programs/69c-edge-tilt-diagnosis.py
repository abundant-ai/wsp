from lab import *
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
check_open()
old=state('iter-69.pt');new=state('i68-reflection-paired-opposite-edges.pt');ygrid=torch.arange(-1,2).float()[:,None].expand(3,3);xgrid=ygrid.T
report={'scope':'Exact kernel moment decomposition and image inspection of already measured edge1 intervention. No new model execution or classifier candidate.','kernels':{},'groups':{}}
for k in [1,6]:
    a=old['conv1.weight'][k,0];b=new['conv1.weight'][k,0];delta=b-a;vertical=(delta*ygrid).sum()*ygrid/6;remainder=delta-vertical
    report['kernels'][str(k)]={'old_dc':float(a.sum()),'new_dc':float(b.sum()),'old_xmoment':float((a*xgrid).sum()),'new_xmoment':float((b*xgrid).sum()),'old_ymoment':float((a*ygrid).sum()),'new_ymoment':float((b*ygrid).sum()),'delta_norm':float(delta.norm()),'vertical_component_norm':float(vertical.norm()),'vertical_fraction_squared_norm':float(vertical.square().sum()/delta.square().sum()),'remaining_delta':remainder.tolist()}
base=cached('i59-centered-parity-development');projected=cached('i68-paired-edge-development');component=diag('i69-edge-1-only');data=torch.load('development.pt',weights_only=True)
z=component['z']-(component['z']-base['z']).mean(0);oldok=base['z'].argmax(1)==base['y'];newok=z.argmax(1)==base['y'];delta=projected['a'][:,1]-base['a'][:,1]
groups={'regressed_shirts':(base['y']==6)&oldok&~newok,'rescued_coats':(base['y']==4)&~oldok&newok,'stable_correct_shirts':(base['y']==6)&oldok&newok,'stable_correct_coats':(base['y']==4)&oldok&newok}
fig,axes=plt.subplots(4,8,figsize=(13,8));samples=[]
for row,(name,mask) in enumerate(groups.items()):
    ids=torch.where(mask)[0];d=delta[ids];report['groups'][name]={'count':len(ids),'mean_signed_delta_map':d.mean(0).tolist(),'mean_abs_delta_map':d.abs().mean(0).tolist(),'delta_rms':float(d.square().mean().sqrt())}
    for col,i in enumerate(ids[:8]):
        sid=int(base['ids'][i]);pos=int(delta[i].abs().argmax());r,c=divmod(pos,13);ax=axes[row,col];ax.imshow(data['x'][sid,0],cmap='gray',vmin=0,vmax=1);ax.add_patch(Rectangle((2*c-.5,2*r-.5),4,4,fill=False,edgecolor='red',linewidth=.8));ax.set_title(f'{sid} {LABELS[int(base["y"][i])]}\nA1 change{float(delta[i,r,c]):+.3f}',fontsize=7);ax.set_xticks([]);ax.set_yticks([]);samples.append({'group':name,'id':sid,'max_abs_delta_cell':[r,c],'delta':float(delta[i,r,c])})
    axes[row,0].set_ylabel(name,fontsize=7)
fig.tight_layout();fig.savefig('diagnostics/i69c-edge-tilt-examples.png',dpi=130);plt.close(fig)
report['montage_selection']='First8 data IDs per documented group, red box at each image maximal absolute changed A1 cell; 4x4 exact first-layer pooled receptive field.';report['samples']=samples
write('diagnostics/i69c-edge-tilt.json',report);print('EDGE_TILT',json.dumps({'kernels':report['kernels'],'groups':{k:{'count':v['count'],'delta_rms':v['delta_rms']} for k,v in report['groups'].items()}}))
p=Path('analysis-ledger.json');rows=read(p) if p.exists() else [];rows.append({'name':'i69c-edge-tilt-diagnosis','source':__file__,'source_hash':sha(__file__),'inputs':{'current_checkpoint':sha('iter-69.pt'),'raw_projection':sha('i68-reflection-paired-opposite-edges.pt'),'base_cache':sha('cache/i59-centered-parity-development.pt'),'projected_cache':sha('cache/i68-paired-edge-development.pt'),'single_edge_diagnostic':sha('diagnostics/i69-edge-1-only.pt'),'development_images':sha('development.pt')},'new_model_evaluations':0,'cached_score_operations':'Reproduces69 fixed unconditional centering of existing edge1 intervention solely to identify its previously reported cohorts. Exact kernel moment decomposition and first-ID images; no new candidate scores or selection.'});write(p,rows)
r=read('research-state.json');r.update(updated_unix=time.time(),next='Inspect69c exact vertical-moment fraction and first-ID error images. Decide whether edge tilt explains rejected68 or whether higher-order structure dominates. No new projection candidate yet.');write('research-state.json',r)
