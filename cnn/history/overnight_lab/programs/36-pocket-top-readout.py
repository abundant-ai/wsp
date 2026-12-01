from lab import *

it=Iteration(36,__file__)
def top_readout(s):
    s['head.weight'].view(10,16,5,5)[0,4,1,2]=2.
p=it.edit('pocket-top-readout',top_readout,base='i35-disconnected-upper-pocket.pt',reason='Synthetic upper-pocket termination lands at final row1 center. Natural response there is larger for tops (mean0.0178) than competing clothing groups (~0.004-0.005); tops mistaken as shirts exceed shirts mistaken as tops (0.0166 vs0.00254). Add one fixed positive top readout of 2 to that exact location. Absence of response adds no evidence. This tests a semantic deep-neck cue, without a gain sweep or fitted threshold.')
ref=cached('i17-footwear-offset-practice');ix=split_ids('confirm')
out=it.probe(p,tag='pocket-top-practice',split='all',keep=True)
print('PRACTICE_PAIRED',paired(ref,out))
it.use_data('development.pt');dev=it.probe(p,tag='pocket-top-development',ids=torch.arange(50000),cache='i02-development-baseline')
base=diag('i17-footwear-offset-development');print('DEVELOPMENT_PAIRED',paired(base,dev))
report={}
for name,a,b in [('practice',ref,out),('development',base,dev)]:
    old=a['z'].argmax(1);new=b['z'].argmax(1);y=a['y'];changed=old!=new
    report[name]={'changed':int(changed.sum()),'rescues_by_class':torch.bincount(y[changed&(new==y)],minlength=10).tolist(),'regressions_by_class':torch.bincount(y[changed&(old==y)],minlength=10).tolist(),'changed_ids':a['ids'][changed].tolist()}
write('diagnostics/i36-pocket-top-changes.json',report);print('CHANGED_CLASSES',json.dumps({k:{x:v for x,v in d.items() if x!='changed_ids'} for k,d in report.items()}))
baseacc=metrics(ref['z'][ix],ref['y'][ix])['accuracy'];editacc=metrics(out['z'][ix],out['y'][ix])['accuracy'];devbase=metrics(base['z'],base['y'])['accuracy'];devedit=metrics(dev['z'],dev['y'])['accuracy']
it.finish(p if editacc>baseacc and devedit>=devbase else it.base,f'One fixed upper-pocket top readout. Natural confirmation {baseacc:.4f} -> {editacc:.4f}; development {devbase:.4f} -> {devedit:.4f}. Selection requires strict confirmation gain and nonregressing development.')
write('research-state.json',{'iteration':36,'incumbent':'iter-36.pt','next':'Inspect changed images and whether the top-pocket cue actually resolved neckline errors. No strength sweep. A separate pending hypothesis is mean-preactivation compensation for brightness-channel consolidation.'})
