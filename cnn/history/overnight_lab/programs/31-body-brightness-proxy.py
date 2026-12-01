from lab import *

it=Iteration(31,__file__)
def brightness_proxy(s):
    dc=s['conv1.weight'][3].sum()
    s['conv2.weight'][4].zero_();s['conv2.weight'][4,3,1,1]=1/dc
    s['conv2.bias'][4]=-s['conv1.bias'][3]/dc
    s['head.weight'].view(10,16,5,5)[:,4].zero_()
p=it.edit('disconnected-body-brightness',brightness_proxy,reason='Inspect an explicit local brightness measurement before any conditional score correction. Normalize the existing positive brightness channel by its exact DC gain and bias, copy it through unused channel 4, and leave all readout weights zero. The middle-column torso cells can measure fabric brightness with less silhouette-area dependence than whole-image intensity.')
report={}
def summarize(out,data):
    y=out['y'];pred=out['z'].argmax(1);level=out['b'][:,4,1:4,2].mean(1)
    cloth=(y==0)|(y==2)|(y==3)|(y==4)|(y==6)
    entry={'overall_mean':float(level.mean()),'clothing_mean':float(level[cloth].mean()),'class_means':[float(level[y==c].mean()) for c in range(10)],'groups':{}}
    for c,q in [(4,4),(6,4),(2,4),(4,6),(4,2),(6,6),(2,2),(6,0),(0,0)]:
        mask=(y==c)&(pred==q)
        entry['groups'][f'{LABELS[c]}_as_{LABELS[q]}']={'count':int(mask.sum()),'mean':float(level[mask].mean()),'quartiles':level[mask].quantile(torch.tensor([.25,.5,.75])).tolist()}
    raw=data['x'][:,0,6:22,10:16].mean((1,2))
    a=level-level.mean();b=raw-raw.mean();entry['raw_torso_correlation']=float((a*b).sum()/(a.norm()*b.norm()))
    return entry
out=it.probe(p,tag='body-brightness-practice',split='all',keep=True)
print('PRACTICE_LOGIT_MAX',float((out['z']-cached('i17-footwear-offset-practice')['z']).abs().max()))
report['practice']=summarize(out,it.data)
zero=it.probe(p,tag='body-brightness-zero',ids=[0],transform=lambda x:torch.zeros_like(x),keep=True)
report['zero_input_logits']=zero['z'][0].tolist();report['zero_proxy_level']=float(zero['b'][0,4].mean())
it.use_data('development.pt');dev=it.probe(p,tag='body-brightness-development',ids=torch.arange(50000),cache='i02-development-baseline',keep=True)
print('DEVELOPMENT_LOGIT_MAX',float((dev['z']-diag('i17-footwear-offset-development')['z']).abs().max()))
report['development']=summarize(dev,it.data)
write('diagnostics/i31-brightness-proxy.json',report);print('BODY_BRIGHTNESS',json.dumps(report))
it.finish(it.base,'Inspected a disconnected, analytically normalized torso-brightness feature on practice and development. Zero-input scores are recorded explicitly. No regression, fitted calibration curve, or behavioral change.')
write('research-state.json',{'iteration':31,'incumbent':'iter-31.pt','next':'Decide whether a centered conditional coat correction is justified by the brightness proxy and exact zero-input bias contrast. Do not fit scaling-residual coefficients or reliability curves.'})
