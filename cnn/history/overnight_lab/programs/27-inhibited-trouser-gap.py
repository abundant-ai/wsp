from lab import *

it=Iteration(27,__file__)
def trouser_gap(s):
    s['head.weight'].view(10,16,5,5)[1,4,2:5,2]=3.
p=it.edit('inhibited-trouser-gap',trouser_gap,base='i25-disconnected-edge-inhibited-valley.pt',reason='Natural diagnostics show the inhibited feature retains lower-central responses on hard trousers (mean 0.063) while eliminating most dress and generic edge responses. Add three times each of the bottom three center cells as trouser evidence, with no class offset. Typical hard-case evidence is around half a logit. Compare against consolidation-only to separate the circuit contribution from its capacity cost.')
ref=cached('i17-footwear-offset-practice');control=cached('i23-current-consolidation-practice');ix=split_ids('confirm')
out=it.probe(p,tag='inhibited-gap-practice',split='all',keep=True)
print('PRACTICE_PAIRED',paired(ref,out));print('CIRCUIT_ONLY_PAIRED',paired(control,out))
other=[c for c in range(10) if c!=1];print('OTHER_LOGIT_MAX',float((out['z'][:,other]-control['z'][:,other]).abs().max()))
it.use_data('development.pt');dev=it.probe(p,tag='inhibited-gap-development',ids=torch.arange(50000))
base=diag('i17-footwear-offset-development');condev=diag('i24-current-consolidation-development')
print('DEVELOPMENT_PAIRED',paired(base,dev));print('DEVELOPMENT_CIRCUIT_ONLY_PAIRED',paired(condev,dev))
baseacc=metrics(ref['z'][ix],ref['y'][ix])['accuracy'];editacc=metrics(out['z'][ix],out['y'][ix])['accuracy'];devbase=metrics(base['z'],base['y'])['accuracy'];devedit=metrics(dev['z'],dev['y'])['accuracy']
it.finish(p if editacc>baseacc and devedit>=devbase else it.base,f'Edge-inhibited dark-gap circuit with a manually specified trouser readout. Confirmation {baseacc:.4f} -> {editacc:.4f}; development {devbase:.4f} -> {devedit:.4f}. Explicit matched control reports the feature contribution separately from consolidation.')
write('research-state.json',{'iteration':27,'incumbent':'iter-27.pt','next':'If retained, verify the gap circuit with spatial/contrast controls and inspect residual errors. If not, distinguish failure of the cue from consolidation cost rather than tuning gains blindly.'})
