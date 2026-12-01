from lab import *
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
check_open()
ref=cached('i36-pocket-top-practice');data=torch.load('practice.pt',weights_only=True);y=ref['y'];pred=ref['z'].argmax(1);s=state('iter-37.pt');h=s['head.weight'].view(10,16,5,5)
groups=[(5,7),(7,5),(7,9),(9,7),(5,9),(9,5)]
fig,ax=plt.subplots(len(groups),10,figsize=(15,10))
records={}
for row,(true,wrong) in enumerate(groups):
    ids=torch.where((y==true)&(pred==wrong))[0]
    for col,a in enumerate(ax[row]):
        if col>=len(ids):a.axis('off');continue
        i=ids[col];a.imshow(data['x'][i,0],cmap='gray',vmin=0,vmax=1);a.set_title(f'{int(i)} margin{float(ref["z"][i,true]-ref["z"][i,wrong]):.2f}',fontsize=7);a.set_xticks([]);a.set_yticks([])
    ax[row,0].set_ylabel(f'{LABELS[true]}\nas{LABELS[wrong]}',fontsize=8)
    records[f'{LABELS[true]}_as_{LABELS[wrong]}']={'ids':ids.tolist(),'count':len(ids)}
fig.tight_layout();fig.savefig('diagnostics/i37c-footwear-errors.png',dpi=130);plt.close(fig)
report={'source_hash':sha(__file__),'checkpoint_hash':sha('iter-37.pt'),'groups':{},'region_means':{}}
for true,wrong in [(5,5),(5,7),(7,7),(7,5),(7,9),(9,9),(9,7)]:
    mask=(y==true)&(pred==wrong);x=data['x'][mask,0];b=ref['b'][mask]
    item={'count':int(mask.sum()),'raw_upper_left':float(x[:,:14,:14].mean()),'raw_upper_right':float(x[:,:14,14:].mean()),'raw_lower_left':float(x[:,14:,:14].mean()),'raw_lower_right':float(x[:,14:,14:].mean())}
    report['region_means'][f'{LABELS[true]}_as_{LABELS[wrong]}']=item
for left,right in [(5,7),(7,9),(5,9)]:
    diff=h[left]-h[right];bdiff=s['head.bias'][left]-s['head.bias'][right]
    pair={}
    for true,predicted in [(left,left),(left,right),(right,right),(right,left)]:
        mask=(y==true)&(pred==predicted);contrib=(ref['b'][mask]*diff)
        pair[f'{LABELS[true]}_as_{LABELS[predicted]}']={'count':int(mask.sum()),'mean_margin':float((ref['z'][mask,left]-ref['z'][mask,right]).mean()),'bias_margin':float(bdiff),'mean_channel_contribution':contrib.sum((2,3)).mean(0).tolist(),'mean_spatial_contribution':contrib.sum(1).mean(0).tolist()}
    report['groups'][f'{LABELS[left]}_minus_{LABELS[right]}']=pair
write('diagnostics/i37c-footwear-diagnosis.json',report);write('diagnostics/i37c-footwear-error-ids.json',records);print('FOOTWEAR_DIAGNOSIS',json.dumps(report))
p=Path('analysis-ledger.json');rows=read(p) if p.exists() else [];rows.append({'name':'i37c-footwear-diagnosis','source':__file__,'source_hash':sha(__file__),'inputs':{'cache':sha('cache/i36-pocket-top-practice.pt'),'practice':sha('practice.pt'),'checkpoint':sha('iter-37.pt')},'new_model_evaluations':0,'cached_score_operations':'Decomposition of existing head margins; no edited candidate scoring.'});write(p,rows)
r=read('research-state.json');r.update(updated_unix=time.time(),next='Inspect footwear error montage and existing channel/spatial margin decomposition. Select a causal anatomical intervention from actual images before modifying weights. Next model iteration38.');write('research-state.json',r)
