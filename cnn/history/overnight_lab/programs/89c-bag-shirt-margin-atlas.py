from lab import *
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
check_open()
s=state('iter-89.pt');h=s['head.weight'].view(10,16,5,5);w=h[8]-h[6];dev=cached('i84-centered-forefoot-development');mu=dev['b'].mean(0);constant=float(s['head.bias'][8]-s['head.bias'][6]+(w*mu).sum())
report={'scope':'Exact current bag-minus-shirt head decomposition about the unconditional development feature mean. Each term is an existing weight times centered activation; all16 channels are reported in original order. This is an attribution, not causal proof or feature selection. No altered logits, fit, coefficient search, candidate generation or selection. Images are first6 canonicalIDs in each reciprocal error cohort.','constant_margin':constant,'datasets':{}}
inputs={'current_checkpoint':sha('iter-89.pt'),'development_cache':sha('cache/i84-centered-forefoot-development.pt')}
for name in ['practice','development']:
    a=cached('i84-centered-forefoot-'+name);y=a['y'];pred=a['z'].argmax(1);terms=(a['b']-mu)*w;channel=terms.sum((2,3));spatial=terms.sum(1);expected=a['z'][:,8]-a['z'][:,6];error=float((terms.sum((1,2,3))+constant-expected).abs().max());assert error<2e-5
    groups={}
    for label,m in [('bag_as_shirt',(y==8)&(pred==6)),('shirt_as_bag',(y==6)&(pred==8)),('correct_bag',(y==8)&(pred==8)),('correct_shirt',(y==6)&(pred==6))]:
        groups[label]={'count':int(m.sum()),'mean_actual_margin':float(expected[m].mean()),'channel_mean_contributions':channel[m].mean(0).tolist(),'spatial_mean_contributions':spatial[m].mean(0).tolist(),'first6_ids':a['ids'][m][:6].tolist()}
    report['datasets'][name]={'reconstruction_max_error':error,'groups':groups};inputs[name+'_cache']=sha('cache/i84-centered-forefoot-'+name+'.pt')
    if name=='development':
        data=torch.load('development.pt',weights_only=True);inputs['development_images']=sha('development.pt')
        for label,c,predclass in [('bag_as_shirt',8,6),('shirt_as_bag',6,8)]:
            ix=torch.where((y==c)&(pred==predclass))[0][:6];fig,axes=plt.subplots(6,3,figsize=(10,16))
            for row,i in enumerate(ix):
                sid=int(a['ids'][i]);axes[row,0].imshow(data['x'][sid,0],cmap='gray',vmin=0,vmax=1);axes[row,0].set_title(f'{sid} margin {float(expected[i]):.2f}')
                lim=float(spatial[i].abs().max());axes[row,1].imshow(spatial[i],cmap='coolwarm',vmin=-lim,vmax=lim);axes[row,1].set_title('Existing bag-minus-shirt terms')
                axes[row,2].bar(range(16),channel[i].tolist());axes[row,2].axhline(0,color='black',linewidth=.5);axes[row,2].set_xticks(range(16));axes[row,2].set_title('Channels0..15; constant '+f'{constant:.2f}')
                for ax in axes[row,:2]:ax.set_xticks([]);ax.set_yticks([])
            fig.tight_layout();fig.savefig('diagnostics/i89c-'+label+'.png',dpi=120);plt.close(fig)
write('diagnostics/i89c-bag-shirt-margin-atlas.json',report);print('BAG_SHIRT_MARGIN',json.dumps(report))
p=Path('analysis-ledger.json');rows=read(p) if p.exists() else [];rows.append({'name':'i89c-bag-shirt-margin-atlas','source':__file__,'source_hash':sha(__file__),'inputs':inputs,'new_model_evaluations':0,'cached_score_operations':'Exact existing bag-minus-shirt head term decomposition about unconditional development feature mean; canonical firstID error plots. No proposed scores, candidate or fitting.'});write(p,rows)
r=read('research-state.json');r.update(updated_unix=time.time(),next='Inspect89c existing bag/shirt margin decomposition andfirstcanonicalerrorimages; attributionisnotcausalproof.89b currentopposededge torso gap isalmostalwayszero andstronger on falsecoats/false shirts than missedones, extending24b finevalley negativeplacket result. Do not realize centralgapreadout. Current84 retained through89; nextmodeliteration90.')
write('research-state.json',r)
