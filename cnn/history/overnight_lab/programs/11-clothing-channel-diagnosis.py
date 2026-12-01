from lab import *

it=Iteration(11,__file__)
ref=cached('i03-coat-offset-practice')
dev=cached('i02-development-baseline')
mean_b=dev['b'].mean(0).cuda()
report={}
# These three channels were identified in iteration 3's explicit margin decomposition:
# channel 0 is dominant positive coat evidence, 8 has opposing spatial evidence,
# and 15 is a strong negative coat contribution. These are causal diagnostics, not edits.
for channel in [0,8,15]:
    def remove_variation(b,c=channel):
        b=b.clone();b[:,c]=mean_b[c];return b
    out=it.probe(tag=f'channel-{channel}-constant',split='all',intervention=('b',remove_variation))
    y=out['y'];pred=ref['z'].argmax(1)
    entry={'paired':paired(ref,out),'classes':metrics(out['z'],y)['class_accuracy'],'groups':{}}
    for true,predicted in [(2,2),(2,4),(4,4),(4,2),(6,6),(6,4),(4,6),(0,0),(0,6),(6,0)]:
        mask=(y==true)&(pred==predicted)
        entry['groups'][f'{LABELS[true]}_as_{LABELS[predicted]}']={'count':int(mask.sum()),'correct_after':int((out['z'][mask].argmax(1)==true).sum()),'coat_pullover_margin_change':float(((out['z'][:,4]-out['z'][:,2])-(ref['z'][:,4]-ref['z'][:,2]))[mask].mean()),'coat_shirt_margin_change':float(((out['z'][:,4]-out['z'][:,6])-(ref['z'][:,4]-ref['z'][:,6]))[mask].mean())}
    report[str(channel)]=entry
write('diagnostics/i11-channel-causality.json',report);print('CAUSALITY',json.dumps(report))
it.finish(it.base,'Replaced image-dependent activations of channels 0, 8 and 15 with unconditional development mean maps. These are targeted causal probes of previously identified coat evidence, not a search over candidate weight changes. Incumbent preserved.')
write('research-state.json',{'iteration':11,'incumbent':'iter-11.pt','next':'Interpret channel-0/8/15 causal effects and inspect exact spatial contributions; retain the distinction between feature selectivity and score calibration.'})
