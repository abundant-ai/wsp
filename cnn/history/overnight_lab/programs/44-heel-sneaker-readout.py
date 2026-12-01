from lab import *

it=Iteration(44,__file__)
def heel_against_sneaker(s):
    s['head.weight'].view(10,16,5,5)[7,4,3:,3:]=-2.
p=it.edit('heel-against-sneaker',heel_against_sneaker,base='i43-disconnected-bounded-dark-cavity.pt',reason='The bounded-darkness branch substantially reduces printed-sole responses and its strongest natural responders show actual heels. Heels also occur in sandals, so add negative sneaker evidence rather than forcing a boot label: fixed coefficient-2 at the lower-right four cavity cells. Closed stripes and some low sneaker contours remain known confounds. This single readout trial must overcome the full consolidation and removed-pocket cost; no gain sweep.')
ref=cached('i36-pocket-top-practice');control=cached('i43-bounded-cavity-practice');ix=split_ids('confirm')
out=it.probe(p,tag='heel-readout-practice',split='all',keep=True)
print('PRACTICE_TOTAL',paired(ref,out));print('PRACTICE_READOUT_ONLY',paired(control,out))
it.use_data('development.pt')
control_dev=it.probe('i43-disconnected-bounded-dark-cavity.pt',tag='cavity-control-development',ids=torch.arange(50000),keep=True)
dev=it.probe(p,tag='heel-readout-development',ids=torch.arange(50000),cache='i44-cavity-control-development')
base=diag('i36-pocket-top-development');print('DEVELOPMENT_BRANCH_COST',paired(base,control_dev));print('DEVELOPMENT_READOUT_ONLY',paired(control_dev,dev));print('DEVELOPMENT_TOTAL',paired(base,dev))
report={}
for name,a,b in [('practice',ref,out),('development',base,dev),('development_readout',control_dev,dev)]:
    old=a['z'].argmax(1);new=b['z'].argmax(1);y=a['y'];changed=old!=new
    report[name]={'changed':int(changed.sum()),'rescues_by_class':torch.bincount(y[changed&(new==y)],minlength=10).tolist(),'regressions_by_class':torch.bincount(y[changed&(old==y)],minlength=10).tolist(),'changed_ids':a['ids'][changed].tolist()}
write('diagnostics/i44-heel-readout-changes.json',report);print('CHANGED_CLASSES',json.dumps({k:{x:v for x,v in d.items() if x!='changed_ids'} for k,d in report.items()}))
baseacc=metrics(ref['z'][ix],ref['y'][ix])['accuracy'];editacc=metrics(out['z'][ix],out['y'][ix])['accuracy'];devbase=metrics(base['z'],base['y'])['accuracy'];devedit=metrics(dev['z'],dev['y'])['accuracy']
selected=p if editacc>baseacc and devedit>=devbase else it.base
it.finish(selected,f'One fixed heel-cavity penalty against sneaker. Confirmation {baseacc:.4f} -> {editacc:.4f}; development {devbase:.4f} -> {devedit:.4f}. Disconnected branch is measured separately to expose consolidation/pocket cost; no hidden evaluation or gain sweep.')
r=read('research-state.json');r.update(iteration=44,next_iteration=45,incumbent='iter-44.pt',incumbent_hash=sha('iter-44.pt'),updated_unix=time.time(),next='Inspect readout-only and total branch results. If the feature helps but consolidation loses, report both rather than claiming net improvement; do not sweep the readout gain. If selected, refresh accepted-change/cache metadata before further work.');write('research-state.json',r)
