"""Correct the seam probe's normalization population before rejecting it.
Other classes (bags/trousers) dominated the global threshold. Use the CNN's
own shirt/pullover predictions to set thresholds, never runtime labels.
"""
from common import *
guard();s=load('input/base.pt');base=load_model('input/base.pt').cuda();d=dataset('discovery');o=forward(base,d['x'],keep=True);c=load('cache/spatial.pt');p=o['z'].argmax(1);relevant=(p==2)|(p==6);kernel=torch.tensor([[.5,-1,.5]]*3)/3
raw=F.max_pool2d(F.conv2d(o['a'].cuda()[:,3:4],kernel.cuda()[None,None]),2)[:,0].cpu();v=raw[relevant,0,2];paths=[];descriptions={}
for quantile in [.5,.75]:
 threshold=float(torch.quantile(v,quantile));tail=float(torch.quantile((v-threshold).clamp_min(0),.99));scale=.5/max(tail,.01)
 t={k:v.clone() for k,v in s.items()};t['conv2.weight'][4]=0;t['conv2.weight'][4,3]=kernel;t['conv2.bias'][4]=-threshold
 H=t['head.weight'].reshape(10,16,5,5);H[:,4]=0;H[6,4,0,2]=.5*scale;H[2,4,0,2]=-.5*scale;t['head.bias']+=c['mean4']
 name='dark_seam_neck_relevant_q'+str(int(quantile*100));paths.append((name,save_candidate(name,t,'Dark central seam with threshold calibrated on base-predicted shirt/pullover subset; q'+str(quantile)+';0.5margin99th percentile; no runtime gate',__file__)))
 effect=(raw[:,0,2]-threshold).clamp_min(0)*scale;y=d['y'];coh={'error_shirt_pullover':(y==6)&(p==2),'correct_shirt':(y==6)&(p==6),'correct_pullover':(y==2)&(p==2)};descriptions[name]={'threshold':threshold,'scale':scale,'mean_margin_effect':{k:float(effect[v].mean()) for k,v in coh.items()},'active_fraction':{k:float((effect[v]>0).float().mean()) for k,v in coh.items()}};print(name,descriptions[name],flush=True)
report={'descriptions':descriptions,'sets':{}}
for split in ['discovery','diagnose','practice']:
 d=dataset(split);z=forward(base,d['x'])['z'];report['sets'][split]={'base':metrics(z,d['y']),'candidates':{}}
 for name,path in paths:
  zz=forward(load_model(path).cuda(),d['x'])['z'];r=metrics(zz,d['y'],z);report['sets'][split]['candidates'][name]=r;print(split,name,json.dumps(r),flush=True)
 record('candidate_full_forwards',len(d['y'])*(1+len(paths)),__file__,split+' two relevant-population context candidates')
write('relevant-context-results.json',report)
