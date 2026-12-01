from lab import *
check_open()
cur=state('iter-89.pt');rel=state('i73-mean-preserving-relative-neck.pt')
for k in ['conv1.weight','conv1.bias']:assert torch.equal(cur[k],rel[k])
for k in ['conv2.weight','conv2.bias']:
    ix=[j for j in range(16) if j!=4];assert torch.equal(cur[k][ix],rel[k][ix])
report={'scope':'Interaction introduced by accepted84: channel4 now serves both neckline and forefoot. Earlier73 relative contrast failed for neckline alone. Inspect its already saved feature at exactly the existing84 forefoot region/gain; no alternate location, contrast threshold, gain, class score, fitted coefficient or selection. This is not a rescue of73 based on weakened criteria: any physical replacement would change bothreadouts and must pay the known neckline losses. Prior76d shows missed sandals are brighter than false sandals, so relative-threshold relaxation may actually reinforce errors.','datasets':{}}
inputs={'current_checkpoint':sha('iter-89.pt'),'relative_checkpoint':sha('i73-mean-preserving-relative-neck.pt')}
for name in ['practice','development']:
    a=cached('i84-centered-forefoot-'+name);b=cached('i73-relative-neck-'+name);assert torch.equal(a['ids'],b['ids']);assert torch.equal(a['b'][:,[j for j in range(16) if j!=4]],b['b'][:,[j for j in range(16) if j!=4]])
    old=a['b'][:,4,2:4,1:3].mean((1,2));new=b['b'][:,4,2:4,1:3].mean((1,2));delta=new-old;y=a['y'];pred=a['z'].argmax(1);groups={}
    for label,m in [('correct_sandal',(y==5)&(pred==5)),('sandal_as_sneaker',(y==5)&(pred==7)),('sneaker_as_sandal',(y==7)&(pred==5)),('sandal_as_boot',(y==5)&(pred==9)),('boot_as_sandal',(y==9)&(pred==5)),('all_missed_sandals',(y==5)&(pred!=5)),('all_false_sandals',(y!=5)&(pred==5))]:
        groups[label]={'count':int(m.sum()),'old_mean':float(old[m].mean()),'relative_mean':float(new[m].mean()),'delta_mean':float(delta[m].mean()),'delta_quartiles':delta[m].quantile(torch.tensor([.25,.5,.75])).tolist(),'newly_active_count':int(((old[m]==0)&(new[m]>0)).sum())}
    report['datasets'][name]={'unconditional_forefoot_delta_mean':float(delta.mean()),'groups':groups};inputs[name+'_current_cache']=sha('cache/i84-centered-forefoot-'+name+'.pt');inputs[name+'_relative_cache']=sha('cache/i73-relative-neck-'+name+'.pt')
write('diagnostics/i89e-relative-forefoot-interaction.json',report);print('RELATIVE_FOREFOOT',json.dumps(report))
p=Path('analysis-ledger.json');rows=read(p) if p.exists() else [];rows.append({'name':'i89e-relative-forefoot-interaction','source':__file__,'source_hash':sha(__file__),'inputs':inputs,'new_model_evaluations':0,'cached_score_operations':'Existing relative73 feature at fixedselected84 forefoot region, hardgroup featuredelta statistics only. No altered scores or selection.'});write(p,rows)
r=read('research-state.json');r.update(updated_unix=time.time(),next='Inspect89e relative73-versus-current84 forefoot featuredelta on actual shoe errors, with all other Bchannels bitexact. Any replacement changesbothneckline andforefoot, so known73 necklinecostcannotbeignored. No threshold/gain/location tuning.89c bag/shirt attributiondistributed acrosschannels; no one-channel edit justified.89b duplicated an already negative64placket finding notedin83; preserveit but do not repeat again. Current84 remains through89; nextmodeliteration90.')
write('research-state.json',r)
