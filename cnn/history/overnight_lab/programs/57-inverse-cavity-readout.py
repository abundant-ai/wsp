from lab import *
it=Iteration(57,__file__)
def inverse_cavity_readout(s):
    s['head.weight'].view(10,16,5,5)[7,4,3:,3:]=-2.
p=it.edit('inverse-cavity-sneaker-readout',inverse_cavity_readout,base='i56-disconnected-inverse-brightness-cavity.pt',reason='The inverse-brightness conjunction rejects synthetic closed stripes, uniform fields and missing right heels; actual heels activate, although weakly. Natural correct sneakers have feature mean0.00046 versus0.00433 for missed boots; prior heel-readout rescues mean0.01747 versus regressions0.000335. Test exactly the previous -2 lower-right sneaker penalty, with unchanged gain and locations. This conservative feature sacrifices coverage, and the replaced pocket costs4 development/1confirmation examples; all costs remain in acceptance.')
ref=cached('i36-pocket-top-practice');control=cached('i56-inverse-cavity-practice');ix=split_ids('confirm')
out=it.probe(p,tag='inverse-readout-practice',split='all',cache='i56-inverse-cavity-practice',keep=True)
print('PRACTICE_TOTAL',paired(ref,out));print('PRACTICE_READOUT_ONLY',paired(control,out))
it.use_data('development.pt');dev=it.probe(p,tag='inverse-readout-development',ids=torch.arange(50000),cache='i56-inverse-cavity-development',keep=True)
base=diag('i36-pocket-top-development');control_dev=diag('i56-inverse-cavity-development');print('DEVELOPMENT_TOTAL',paired(base,dev));print('DEVELOPMENT_READOUT_ONLY',paired(control_dev,dev))
report={}
for name,a,b in [('practice',ref,out),('development',base,dev),('development_readout',control_dev,dev)]:
    old=a['z'].argmax(1);new=b['z'].argmax(1);y=a['y'];changed=old!=new
    report[name]={'changed':int(changed.sum()),'rescues_by_class':torch.bincount(y[changed&(new==y)],minlength=10).tolist(),'regressions_by_class':torch.bincount(y[changed&(old==y)],minlength=10).tolist(),'changed_ids':a['ids'][changed].tolist()}
write('diagnostics/i57-inverse-readout-changes.json',report);print('CHANGED_CLASSES',json.dumps({k:{x:v for x,v in d.items() if x!='changed_ids'} for k,d in report.items()}))
baseacc=metrics(ref['z'][ix],ref['y'][ix])['accuracy'];editacc=metrics(out['z'][ix],out['y'][ix])['accuracy'];devbase=metrics(base['z'],base['y'])['accuracy'];devedit=metrics(dev['z'],dev['y'])['accuracy'];selected=p if editacc>baseacc and devedit>=devbase else it.base
it.finish(selected,f'Fixed -2 sneaker penalty on conservative inverse-brightness cavity. Confirmation {baseacc:.4f}->{editacc:.4f}; development {devbase:.4f}->{devedit:.4f}. Full removed-pocket cost included; no gain/location sweep.')
r=read('research-state.json');r.update(iteration=57,next_iteration=58,incumbent='iter-57.pt',incumbent_hash=sha('iter-57.pt'),updated_unix=time.time(),next='Inspect57 inverse-cavity readout result and changed examples; no gain/location sweep. Run portable formula/provenance audits including52/53/55/56/57, then preserve current status and next mechanism. All first-layer tensors remain initial.')
if selected==p:
    r.update(accepted_candidate=p,accepted_changes='Five head biases from17 (pullover+.25,dress-.25,coat-.5,sandal+.25,boot-.25). Conv2 channel4 is inverse-brightness heel cavity from56; all its head weights zero except sneaker lower-right2x2=-2 from57. Former top-pocket feature removed. All conv1 tensors remain initial.',metrics={'practice_confirmation':editacc,'all_practice':metrics(out['z'],out['y'])['accuracy'],'development':devedit,'initial_confirmation':83.833333,'initial_development':83.24},reference_artifacts={'practice_cache':'i57-inverse-readout-practice','development_diagnostic':'i57-inverse-readout-development','full_current_development_cache':'i57-inverse-readout-development','compatible_initial_a_cache':'i02-development-baseline'})
else:r['recent_negative_results'].append(f'57 fixed inverse-cavity readout: confirmation{editacc:.4f}, development{devedit:.4f}; rejected.')
write('research-state.json',r)
