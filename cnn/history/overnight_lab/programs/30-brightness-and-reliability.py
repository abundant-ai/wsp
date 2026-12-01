from lab import *

it=Iteration(30,__file__)
ref=cached('i17-footwear-offset-practice')
dim=it.probe(tag='dim-current',split='all',transform=lambda x:x*.75,keep=True)
# Values up to 1.25 deliberately isolate positive input scaling; this is a causal
# probe, not a claim about natural image accuracy or a proposed preprocessing step.
bright=it.probe(tag='bright-current',split='all',transform=lambda x:x*1.25,keep=True)
zero=it.probe(tag='zero-input-current',ids=[0],transform=lambda x:torch.zeros_like(x),keep=True)
report={'zero_input_logits':zero['z'][0].tolist(),'views':{},'reliability':{}}
intensity=it.data['x'].mean((1,2,3));edges=intensity.quantile(torch.tensor([0.,.25,.5,.75,1.]))
for name,scale,out in [('dim',.75,dim),('bright',1.25,bright)]:
    intercept=(out['z']-scale*ref['z'])/(1-scale)
    report['views'][name]={'paired':paired(ref,out),'class_accuracy':metrics(out['z'],out['y'])['class_accuracy'],'affine_intercept_mean':intercept.mean(0).tolist(),'affine_intercept_std':intercept.std(0).tolist(),'distance_to_zero_logits_rms':float((intercept-zero['z']).square().mean().sqrt()),'intensity_quartiles':[]}
    for j in range(4):
        mask=(intensity>=edges[j])&((intensity<edges[j+1]) if j<3 else (intensity<=edges[j+1]))
        report['views'][name]['intensity_quartiles'].append({'count':int(mask.sum()),'baseline_accuracy':metrics(ref['z'][mask],ref['y'][mask])['accuracy'],'view_accuracy':metrics(out['z'][mask],out['y'][mask])['accuracy']})
for name,out in [('practice',ref),('development',diag('i17-footwear-offset-development'))]:
    probs=out['z'].softmax(1);p=probs[:,6];bins=[0.,.1,.2,.4,.6,.8,1.00001]
    entry={'mean_probabilities_percent':(probs.mean(0)*100).tolist(),'predicted_counts':torch.bincount(out['z'].argmax(1),minlength=10).tolist(),'shirt_reliability':[]}
    for low,high in zip(bins[:-1],bins[1:]):
        mask=(p>=low)&(p<high)
        entry['shirt_reliability'].append({'range':[low,high],'count':int(mask.sum()),'mean_probability':float(p[mask].mean()),'observed_shirt_fraction':float((out['y'][mask]==6).float().mean())})
    report['reliability'][name]=entry
write('diagnostics/i30-brightness-reliability.json',report);print('BRIGHTNESS_RELIABILITY',json.dumps(report))
it.finish(it.base,'Measured positive input-scaling responses and zero-input logits, plus reliability of existing shirt probabilities. These diagnose why argmax class counts need not match class frequencies. No numerical calibration fit, gradient, or new weight edit.')
write('research-state.json',{'iteration':30,'incumbent':'iter-30.pt','next':'Interpret brightness scaling residuals and shirt probability reliability before proposing any conditional calibration or bias-homogenization edit. Argmax-count correction alone failed in iteration 29.'})
