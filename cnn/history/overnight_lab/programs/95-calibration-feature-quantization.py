from lab import *
it=Iteration(95,__file__)
initial=state('initial.pt');offset=state('iter-17.pt')
for k in initial:
    if k!='head.bias':assert torch.equal(initial[k],offset[k])
bias_delta=offset['head.bias']-initial['head.bias'];expected=torch.tensor([0.,0.,.25,-.25,-.5,.25,0.,0.,0.,-.25]);assert torch.allclose(bias_delta,expected,atol=1e-7,rtol=0)
audit=read('diagnostics/selection-audit.json');assert sha(it.base)==audit['current_hash'];bindings=audit['initial_to_current_bindings']
report={'scope':'Diagnostic decomposition of acceptededitor trajectory into bias-only stage17 and laterpocket/parity/forefoot sequence includingitsmean-preservation offsets. Stage17 differsfrominitial onlybyfive classbiases. Useexistingclean outputs and94quantizedinitial/current outputs; runstage17 onceunderexactlysame4bit transform. No additionalbitdepth, weights, candidate search, transformedselection orwithheld data. Sequentialnetgains are not standalonecausal attribution ofeachfeature and notindependentgeneralizationevidence.','bias_delta':bias_delta.tolist(),'datasets':{}}
for name,n in [('practice',4000),('development',50000)]:
    it.use_data(name+'.pt');q17=it.probe('iter-17.pt',tag='four-bit-offset-'+name,ids=torch.arange(n),transform=lambda x:torch.round(x*15)/15)
    clean={'initial':diag(bindings['practice_initial' if name=='practice' else 'development_initial']['probe']),'bias_only':diag('i17-footwear-offset-'+name),'current':diag('i84-centered-forefoot-'+name)}
    quant={'initial':diag('i94-four-bit-initial-'+name),'bias_only':q17,'current':diag('i94-four-bit-current-'+name)};groups={}
    for domain,values in [('natural',clean),('four_bit',quant)]:
        d={'accuracy':{k:metrics(a['z'],a['y'])['accuracy'] for k,a in values.items()},'bias_stage_vs_initial':paired(values['initial'],values['bias_only']),'post_bias_sequence_vs_bias_stage':paired(values['bias_only'],values['current']),'current_vs_initial':paired(values['initial'],values['current'])}
        if name=='practice':
            ix=split_ids('confirm');d['confirmation_accuracy']={k:metrics(a['z'][ix],a['y'][ix])['accuracy'] for k,a in values.items()}
        groups[domain]=d
    report['datasets'][name]=groups;print('CALIBRATION_FEATURE_SEQUENCE',name,json.dumps(groups))
write('diagnostics/i95-calibration-feature-quantization.json',report)
it.finish(it.base,'Diagnostic stage17 bias-only versuspost-bias sequence decomposition onclean andfixed4bit editorimages. No weightschanged, no checkpointselection, no independentfeature-generalization claim.')
r=read('research-state.json');r.update(iteration=95,next_iteration=96,incumbent='iter-95.pt',incumbent_hash=sha('iter-95.pt'),updated_unix=time.time(),next='Inspect95 calibration-versus-postbias sequence undernatural/fixed4bit inputs. Naturalacceptedtrajectory: biases+306/50000development, latersequence+21; confirmation+15/3000and+5. Thisisadaptivestagewiseevidence, notstandalonefeaturecausality orwithheldfeaturevalidation. Current84 remains; finalauditorsgated andwatchdogowns20:27:31freeze. Nextmodel96, audit95newprobes pending.')
write('research-state.json',r)
