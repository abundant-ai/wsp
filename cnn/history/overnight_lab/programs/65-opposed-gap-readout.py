from lab import *
it=Iteration(65,__file__)
def gap_readout(s):
    s['head.weight'].view(10,16,5,5)[1,4,2:5,2]=2/3
    s['head.bias'][1]-=.3
p=it.edit('opposed-gap-trouser-readout',gap_readout,base='i64-disconnected-opposed-edge-coincidence.pt',reason='Synthetic64 verifies narrow1-3pixel gap coincidence and rejects tested single edges/stripes. Correct trousers have lower-center mean0.642, correct dresses0.00356, dresses called trousers0.0164; missed trousers mostly remain weak. Transfer exactly the previously authored readout6: two times the lower-three-center mean minus0.3. The absence penalty targets false trouser predictions, while actual gap supports correct trousers. No gain/offset/location sweep; this representation comparison has no first-layer capacity cost but must repay removed pocket benefit. Natural confirmation/development decide.')
# The disconnected64 model is exactly output-equivalent to already measured61:
# only an unused conv2 output differs, and every readout of that channel is zero.
a=state('i64-disconnected-opposed-edge-coincidence.pt');b=state('i61-pocket-after-parity-ablation.pt')
for key in a:
    if key in ['conv2.weight','conv2.bias']:
        ix=[k for k in range(16) if k!=4];assert torch.equal(a[key][ix],b[key][ix])
    else:assert torch.equal(a[key],b[key])
assert torch.count_nonzero(a['head.weight'].view(10,16,5,5)[:,4])==0
ref=cached('i59-centered-parity-practice');control=diag('i64-opposed-coincidence-practice');ix=split_ids('confirm');out=it.probe(p,tag='opposed-gap-readout-practice',split='all',cache='i59-centered-parity-practice',keep=True)
print('PRACTICE_TOTAL',paired(ref,out));print('PRACTICE_READOUT_ONLY',paired(control,out))
it.use_data('development.pt');dev=it.probe(p,tag='opposed-gap-readout-development',ids=torch.arange(50000),cache='i59-centered-parity-development',keep=True)
base=diag('i59-centered-parity-development');control_dev=diag('i61-pocket-ablation-development');print('DEVELOPMENT_TOTAL',paired(base,dev));print('DEVELOPMENT_READOUT_ONLY',paired(control_dev,dev))
y=dev['y'];op=base['z'].argmax(1);np=dev['z'].argmax(1);report={'rescues':torch.bincount(y[(op!=y)&(np==y)],minlength=10).tolist(),'regressions':torch.bincount(y[(op==y)&(np!=y)],minlength=10).tolist(),'control_equivalence':{'disconnected64_hash':sha('i64-disconnected-opposed-edge-coincidence.pt'),'measured61_hash':sha('i61-pocket-after-parity-ablation.pt'),'proof':'All tensors equal except unused conv2 output4; all head4 weights exactlyzero.','control_diagnostic_hash':sha('diagnostics/i61-pocket-ablation-development.pt')}};write('diagnostics/i65-opposed-gap-readout-changes.json',report);print('DEVELOPMENT_CLASS_CHANGES',json.dumps(report))
baseacc=metrics(ref['z'][ix],ref['y'][ix])['accuracy'];editacc=metrics(out['z'][ix],out['y'][ix])['accuracy'];devbase=metrics(base['z'],base['y'])['accuracy'];devedit=metrics(dev['z'],dev['y'])['accuracy'];selected=p if editacc>baseacc and devedit>=devbase else it.base
it.finish(selected,f'Fixed earlier gap readout on new normalized edge coincidence. Confirmation {baseacc:.4f}->{editacc:.4f}; development {devbase:.4f}->{devedit:.4f}. Pocket loss included; disconnected control equivalence proved by tensors. No coefficient search.')
r=read('research-state.json');r.update(iteration=65,next_iteration=66,incumbent='iter-65.pt',incumbent_hash=sha('iter-65.pt'),updated_unix=time.time(),next='Inspect65 normalized opposing-edge gap readout including its absence penalty. No gain/location/offset sweep. If selected, new B caches65 required; first layer remains parity59-compatible. If rejected, preserve synthetic success versus natural failure. Update audits and cache backup manifest.')
if selected==p:
    r.update(accepted_candidate=p,accepted_changes='Five head bias changes17, diagonal-gap first-filter5 half-turn parity and unconditional mean-logit compensation59. Conv2 channel4 replaced by normalized vertically sustained opposing-edge coincidence64, with trouser lower-three-center head weights2/3 and additional trouser bias-0.3 from65. Former top pocket readout removed.',metrics={'practice_confirmation':editacc,'all_practice':metrics(out['z'],out['y'])['accuracy'],'development':devedit,'initial_confirmation':83.833333,'initial_development':83.24},reference_artifacts={'practice_cache':'i65-opposed-gap-readout-practice','development_diagnostic':'i65-opposed-gap-readout-development','full_current_development_cache':'i65-opposed-gap-readout-development','compatible_a_cache':'i59-centered-parity-development'},conv1_unchanged=False)
else:r['recent_negative_results'].append(f'65 opposed-gap readout: confirmation{editacc:.4f}, development{devedit:.4f}; rejected.')
write('research-state.json',r)
