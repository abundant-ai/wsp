from lab import *
check_open()
s=state('iter-39.pt');h=s['head.weight'].view(10,16,5,5);diff=h[9]-h[7]
report={}
for name,features,logits in [('practice',cached('i36-pocket-top-practice'),diag('i36-pocket-top-practice')),('development',cached('i02-development-baseline'),diag('i36-pocket-top-development'))]:
    b=features['b'];y=logits['y'];pred=logits['z'].argmax(1)
    # Features5/8 have not changed since initial, so initial development B is exact.
    values={'ch5_whole':(b[:,5]*diff[5]).sum((1,2)),'ch8_whole':(b[:,8]*diff[8]).sum((1,2)),'ch5_lower_right':(b[:,5,3:,2:]*diff[5,3:,2:]).sum((1,2)),'ch8_lower_right':(b[:,8,3:,2:]*diff[8,3:,2:]).sum((1,2))}
    g={}
    for true,predicted in [(5,5),(5,7),(5,9),(7,7),(7,9),(9,9),(9,7)]:
        mask=(y==true)&(pred==predicted);g[f'{LABELS[true]}_as_{LABELS[predicted]}']={'count':int(mask.sum()),'components':{k:{'mean':float(v[mask].mean()),'std':float(v[mask].std()),'quartiles':v[mask].quantile(torch.tensor([.25,.5,.75])).tolist()} for k,v in values.items()}}
    report[name]=g
report['margin_head_maps']={str(k):diff[k].tolist() for k in [5,8]}
report['conv2_kernels']={str(k):s['conv2.weight'][k].tolist() for k in [5,8]}
write('diagnostics/i39b-heel-channel-statistics.json',report);print('HEEL_CHANNEL_STATS',json.dumps({k:v for k,v in report.items() if k!='conv2_kernels'}))
p=Path('analysis-ledger.json');rows=read(p) if p.exists() else [];rows.append({'name':'i39b-heel-channel-statistics','source':__file__,'source_hash':sha(__file__),'inputs':{'practice_cache':sha('cache/i36-pocket-top-practice.pt'),'development_initial_cache':sha('cache/i02-development-baseline.pt'),'development_current_logits':sha('diagnostics/i36-pocket-top-development.pt'),'checkpoint':sha('iter-39.pt')},'new_model_evaluations':0,'cached_score_operations':'Existing component margins only, no changed weight scoring.'});write(p,rows)
r=read('research-state.json');r.update(updated_unix=time.time(),next='Assess natural existing heel-sensitive channel5/8 margin components on both datasets before deciding whether a fixed margin reweighting is justified. No candidate coefficient has been chosen from results.');write('research-state.json',r)
