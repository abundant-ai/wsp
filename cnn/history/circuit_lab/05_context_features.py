"""Hand-authored opposing-edge conjunctions, compiled into occupied conv2 slot4.
Magnitude/threshold normalization is label-free. No fitted classifier or runtime gate.
"""
from common import *
guard();s=load('input/base.pt');base=load_model('input/base.pt').cuda();d=dataset('discovery');o=forward(base,d['x'],keep=True);c=load('cache/spatial.pt');W=s['head.weight'].reshape(10,16,5,5);mean4=c['mean4'];a=o['a'].cuda();paths=[];descriptions={}
# source3 is predominantly a positive brightness filter. Opposite-signed columns
# detect a thin central seam rather than a single silhouette edge.
vertical=torch.tensor([[.5,-1,.5],[.5,-1,.5],[.5,-1,.5]])/3
horizontal=vertical.T.contiguous()
for feature,kernel in [('dark_seam',vertical),('bright_seam',-vertical),('horizontal_valley_control',horizontal)]:
 for region in ['neck','torso']:
  mask=torch.zeros(5,5)
  if region=='neck':mask[0,2]=1
  else:mask[1:4,2]=1/3
  raw=F.conv2d(a[:,3:4],kernel.cuda()[None,None]);pooled=F.max_pool2d(raw,2)[:,0].cpu();active=mask!=0;v=pooled[:,active].flatten()
  threshold=float(torch.quantile(v,.90));tail=float(torch.quantile((pooled-threshold).clamp_min(0)[:,active].flatten(),.99));scale=.5/max(tail,.01)
  t={k:v.clone() for k,v in s.items()};t['conv2.weight'][4]=0;t['conv2.weight'][4,3]=kernel;t['conv2.bias'][4]=-threshold
  H=t['head.weight'].reshape(10,16,5,5);H[:,4]=0;H[6,4]=scale*mask*.5;H[2,4]=-scale*mask*.5;t['head.bias']+=mean4
  name=feature+'_'+region;path=save_candidate(name,t,'Handwritten '+feature+' on brightness channel3, '+region+' readout; label-free90th-percentile ReLU threshold and99th-tail0.5margin scaling; original slot4 mean compensation',__file__);paths.append((name,path))
  feat=(pooled-threshold).clamp_min(0);effect=(feat*mask).sum((1,2))*scale;p=o['z'].argmax(1);y=d['y'];coh={'error_shirt_pullover':(y==6)&(p==2),'correct_shirt':(y==6)&(p==6),'correct_pullover':(y==2)&(p==2),'error_pullover_shirt':(y==2)&(p==6)}
  descriptions[name]={'kernel':kernel.tolist(),'threshold':threshold,'scale':scale,'mean_margin_effect':{k:float(effect[v].mean()) for k,v in coh.items()},'active_fraction':{k:float((effect[v]>0).float().mean()) for k,v in coh.items()}}
  print('FEATURE',name,json.dumps(descriptions[name]),flush=True)
report={'feature_descriptions':descriptions,'sets':{}}
for split in ['discovery','diagnose','practice']:
 d=dataset(split);z=forward(base,d['x'])['z'];report['sets'][split]={'base':metrics(z,d['y']),'candidates':{}}
 for name,path in paths:
  zz=forward(load_model(path).cuda(),d['x'])['z'];r=metrics(zz,d['y'],z);report['sets'][split]['candidates'][name]=r;print(split,name,json.dumps(r),flush=True)
 record('candidate_full_forwards',len(d['y'])*(1+len(paths)),__file__,split+' six handwritten contextual features, including orientation controls')
write('context-feature-results.json',report)
