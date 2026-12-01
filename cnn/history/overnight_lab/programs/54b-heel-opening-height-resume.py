from lab import *
it=Iteration(54,__file__)
# Resume the successful immutable probe from54; do not re-execute it.
original=cached('i54-original-cavity-feature-development')
report={'mechanism':'A true shallow heel cavity opens through the lowest visible shoe row; a closed stripe can respond one row above. Compare existing rows3/4, without selecting positions or gains by accuracy. Deep heel cavities are a known counterexample.','datasets':{}}
specs=[('practice_original',cached('i42-edge-cavity-practice'),diag('i42-edge-cavity-practice'),diag('i45-original-layer-heel-practice'),diag('i36-pocket-top-practice')),('development_original',original,diag('i45-original-layer-cavity-control-development'),diag('i45-original-layer-heel-development'),diag('i36-pocket-top-development')),('practice_bounded',cached('i43-bounded-cavity-practice'),diag('i43-bounded-cavity-practice'),diag('i44-heel-readout-practice'),diag('i36-pocket-top-practice')),('development_bounded',cached('i44-cavity-control-development'),diag('i44-cavity-control-development'),diag('i44-heel-readout-development'),diag('i36-pocket-top-development'))]
for name,features,control,edited,ref in specs:
    y=features['y'];old=control['z'].argmax(1);new=edited['z'].argmax(1);pred=ref['z'].argmax(1);upper=features['b'][:,4,3,3:].sum(1);lower=features['b'][:,4,4,3:].sum(1)
    masks={'readout_rescued':(old!=y)&(new==y),'readout_regressed':(old==y)&(new!=y)}
    for true,predicted in [(5,5),(5,7),(7,7),(7,9),(9,9),(9,7)]:masks[f'{LABELS[true]}_as_{LABELS[predicted]}']=(y==true)&(pred==predicted)
    groups={}
    for label,mask in masks.items():
        if not mask.any():
            groups[label]={'count':0,'upper_mean':None,'lower_mean':None,'lower_minus_upper_mean':None,'lower_minus_upper_quantiles':[]}
            continue
        groups[label]={'count':int(mask.sum()),'upper_mean':float(upper[mask].mean()),'lower_mean':float(lower[mask].mean()),'lower_minus_upper_mean':float((lower-upper)[mask].mean()),'lower_minus_upper_quantiles':(lower-upper)[mask].quantile(torch.tensor([.25,.5,.75])).tolist()}
        if label.startswith('readout_'):groups[label].update(ids=features['ids'][mask].tolist(),upper=upper[mask].tolist(),lower=lower[mask].tolist())
    report['datasets'][name]=groups
write('diagnostics/i54-heel-opening-height.json',report);print('HEEL_OPENING_HEIGHT',json.dumps({name:{k:{a:b for a,b in v.items() if a not in ['ids','upper','lower']} for k,v in groups.items()} for name,groups in report['datasets'].items()}))
it.finish(it.base,'Resumed saved54 features after empty-group quantile failure; compared fixed upper/lower rows on prior readout rescues/regressions. No new weight formula, location sweep or candidate scoring.')
r=read('research-state.json');r.update(iteration=54,next_iteration=55,incumbent='iter-54.pt',incumbent_hash=sha('iter-54.pt'),updated_unix=time.time(),next='Inspect54 natural row3/row4 heel responses. Original-layer synthetic closed stripe responds both rows; bounded-dark stripe onlyrow3. Lower-minus-upper would encode bottom opening but can erase deep heels. Author one fixed readout only if natural error groups support this mechanism, with all branch costs retained. Otherwise close it. Audits through51 need update for52/53; formula53 mean_a support is already added locally.');write('research-state.json',r)
