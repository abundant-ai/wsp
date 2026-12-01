from lab import *
it=Iteration(94,__file__)
audit=read('diagnostics/selection-audit.json');assert sha(it.base)==audit['current_hash'];bindings=audit['initial_to_current_bindings']
report={'scope':'One predeclared 4bit intensityquantization nuisance: round(x*15)/15, no otherbitdepth ornoiselevel. Compare suppliedinitial andcurrentselected84 onidentical editorrows, using existingcleanoutputs. Quantizedscores arediagnostic only, nevercheckpointselection; labels retained but no claim of universal semanticinvariance underquantization. No weightschanged, transformedmeanrestoration, fitting orclassifiersearch.','datasets':{}}
for name,n in [('practice',4000),('development',50000)]:
    it.use_data(name+'.pt');clean_initial=diag(bindings['practice_initial' if name=='practice' else 'development_initial']['probe']);clean_current=diag('i84-centered-forefoot-'+name);assert torch.equal(clean_initial['ids'],torch.arange(n))
    outputs={}
    for label,checkpoint in [('initial','initial.pt'),('current',it.base)]:outputs[label]=it.probe(checkpoint,tag='four-bit-'+label+'-'+name,ids=torch.arange(n),transform=lambda x:torch.round(x*15)/15)
    data=it.data['x'];maxchange=float((torch.round(data*15)/15-data).abs().max());assert maxchange<=1/30+1e-7
    groups={}
    for label,clean in [('initial',clean_initial),('current',clean_current)]:
        out=outputs[label];p=clean['z'].argmax(1);q=out['z'].argmax(1);groups[label]={'clean_accuracy':metrics(clean['z'],clean['y'])['accuracy'],'quantized_accuracy':metrics(out['z'],out['y'])['accuracy'],'paired_quantized_vs_clean':paired(clean,out),'prediction_changes':int((p!=q).sum()),'mean_logit_drift':(out['z']-clean['z']).mean(0).tolist()}
    report['datasets'][name]={'max_pixel_change':maxchange,'models':groups,'quantized_current_vs_initial':paired(outputs['initial'],outputs['current'])};print('QUANTIZATION_CONTROL',name,json.dumps(report['datasets'][name]))
write('diagnostics/i94-four-bit-quantization-control.json',report)
it.finish(it.base,'Diagnostic-only fixed4bitquantization comparison ofinitial/current onall editorrows. No candidate edits orselection; current84 retained regardlessof transformed scores.')
r=read('research-state.json');r.update(iteration=94,next_iteration=95,incumbent='iter-94.pt',incumbent_hash=sha('iter-94.pt'),updated_unix=time.time(),next='Inspect94 fixed4bitrobustness diagnostic, neverselect ontransformeddata.93 cubicgaincontrol failedconfirm79.9667/dev80.266; closeextrapolation withno otherpowers/factors/layer/seed searches. Current84 stays through94. Refresh77formula/provenance/selection/analysis audits and new93caches. Continueuntil20:27:31UTC; watchdogsolefinalizer.')
write('research-state.json',r)
