from lab import *
check_open()
r={}
for name,features,logits in [('practice',cached('i36-pocket-top-practice'),diag('i36-pocket-top-practice')),('development',cached('i02-development-baseline'),diag('i36-pocket-top-development'))]:
    y=logits['y'];pred=logits['z'].argmax(1);b=features['b'];g={}
    for true,predicted in [(5,5),(5,9),(7,7),(7,9),(9,9),(9,7)]:
        mask=(y==true)&(pred==predicted);g[f'{LABELS[true]}_as_{LABELS[predicted]}']={'count':int(mask.sum()),'channel5_lower_right_mean':b[mask,5,3:,3:].mean(0).tolist(),'channel8_lower_right_mean':b[mask,8,3:,3:].mean(0).tolist(),'ch5_row3_minus4_at_col4':float((b[mask,5,3,4]-b[mask,5,4,4]).mean()),'ch8_row3_minus4_at_col4':float((b[mask,8,3,4]-b[mask,8,4,4]).mean())}
    r[name]=g
write('diagnostics/i39c-heel-location.json',r);print('HEEL_LOCATION',json.dumps(r))
p=Path('analysis-ledger.json');rows=read(p) if p.exists() else [];rows.append({'name':'i39c-heel-feature-location','source':__file__,'source_hash':sha(__file__),'inputs':{x:sha('cache/'+x+'.pt') for x in ['i36-pocket-top-practice','i02-development-baseline']},'logits_hash':sha('diagnostics/i36-pocket-top-development.pt'),'new_model_evaluations':0,'cached_score_operations':'None; unweighted activation locations only.'});write(p,rows)
r=read('research-state.json');r.update(updated_unix=time.time(),next='Compare raw lower-right feature placement in boot/sneaker hard groups. Whole-channel reweighting is not supported: development hard groups have nearly identical channel5 contributions. Test a positional hypothesis only if raw maps support it.');write('research-state.json',r)
