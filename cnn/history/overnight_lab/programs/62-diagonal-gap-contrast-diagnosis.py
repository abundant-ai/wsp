from lab import *
it=Iteration(62,__file__)
ref=cached('i59-centered-parity-practice');s=state(it.base);bias=s['conv1.bias'][5];assert bias<0
out=it.probe(tag='half-intensity-practice',split='all',transform=lambda x:x*.5,keep=True)
# For negative bias and alpha<=1, even inactive original sites remain inactive:
# maxpool ReLU(alpha*u+b)=ReLU(alpha*A+(1-alpha)*b).
expected=F.relu(.5*ref['a'][:,5]+.5*bias);error=out['a'][:,5]-expected
assert float(error.abs().max())<2e-6
report={'factor':.5,'first_filter5_bias':float(bias),'exact_pooled_response_formula':'ReLU(alpha*A+(1-alpha)*bias), valid here because bias<0 and alpha<=1','formula_max_error':float(error.abs().max()),'all_active_before':float((ref['a'][:,5]>0).float().mean()),'all_active_after':float((out['a'][:,5]>0).float().mean()),'relative_positive_homogeneity_error':float((out['a'][:,5]-.5*ref['a'][:,5]).square().mean().sqrt()),'natural_accuracy':metrics(ref['z'],ref['y'])['accuracy'],'half_intensity_accuracy':metrics(out['z'],out['y'])['accuracy'],'paired':paired(ref,out),'classes':{}}
y=ref['y'];old=ref['z'].argmax(1);new=out['z'].argmax(1)
for k in range(10):
    mask=y==k;original=ref['a'][mask,5];dim=out['a'][mask,5]
    report['classes'][LABELS[k]]={'count':int(mask.sum()),'active_before':float((original>0).float().mean()),'active_after':float((dim>0).float().mean()),'mean_original':float(original.mean()),'mean_dimmed':float(dim.mean()),'rescues':int(((old!=y)&(new==y)&mask).sum()),'regressions':int(((old==y)&(new!=y)&mask).sum())}
write('diagnostics/i62-diagonal-gap-contrast.json',report);print('DIAGONAL_GAP_CONTRAST',json.dumps(report))
it.finish(it.base,'Measured fixed half-intensity response and verified exact negative-bias pooled threshold formula for first-filter5. This diagnoses contrast-dependent feature loss; transformed scores do not select checkpoints and do not isolate whole-model accuracy loss to this filter.')
r=read('research-state.json');r.update(iteration=62,next_iteration=63,incumbent='iter-62.pt',incumbent_hash=sha('iter-62.pt'),updated_unix=time.time(),next='Inspect62 negative-bias contrast response. A zero bias would make the selected diagonal-gap filter positively homogeneous and retain faint geometric responses, but may admit noise. If justified, test one zero-bias edit with predeclared unconditional mean-logit preservation; raw intermediate only supplies that mean and is not eligible for selection. No threshold/gain sweep; natural confirmation/development decide.')
r['recent_negative_results'].append('61d ankle-height contrast reinforces footwear confusions: development missedboot B14contrast2.537,heightΔ6.30 vs falseboot sneaker3.007,heightΔ7.83. No height amplification.')
write('research-state.json',r)
