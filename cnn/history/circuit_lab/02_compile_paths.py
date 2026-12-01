"""Compile spatially routed counterfactuals into existing conv2 slot4."""
from common import *
guard();s=load('input/base.pt');cache=load('cache/spatial.pt');W=s['head.weight'].reshape(10,16,5,5);mean4=cache['mean4'];paths=[]
# Candidate families explicitly authored before evaluation. No parameter fitting.
# Remove existing pocket slot4, retain its discovery mean contribution as a bias.
for region in ['neck_cell','upper_middle','center_column']:
 mask=torch.zeros(5,5)
 if region=='neck_cell':mask[0,2]=1
 elif region=='upper_middle':mask[0,1:4]=1
 else:mask[:,2]=1
 for route in ['all_outputs','pair_margin']:
  t={k:v.clone() for k,v in s.items()};t['conv2.weight'][4]=s['conv2.weight'][5];t['conv2.bias'][4]=s['conv2.bias'][5];t['conv2.weight'][4,3]=0
  R=W[:,5].clone()*mask
  if route=='pair_margin':
   margin=(R[6]-R[2])/2;R.zero_();R[6]=margin;R[2]=-margin
  H=t['head.weight'].reshape(10,16,5,5);H[:,4]=R;H[:,5]-=R;t['head.bias']+=mean4
  name=region+'_'+route;path=save_candidate(name,t,'Copy conv2 ch5 into occupied ch4; remove incoming source3; route modified-minus-original response at '+region+' to '+route+'; compensate displaced pocket mean',__file__);paths.append((name,path))
# Controls distinguish loss of old pocket from the actual counterfactual edit.
t={k:v.clone() for k,v in s.items()};t['head.weight'].reshape(10,16,5,5)[:,4]=0;t['head.bias']+=mean4
paths.append(('slot4_control',save_candidate('slot4_control',t,'Remove pocket ch4 readout and compensate its discovery mean, no new computation',__file__)))
report={};base=load_model('input/base.pt').cuda()
for split in ['discovery','diagnose','practice']:
 d=dataset(split);z=forward(base,d['x'])['z'];report[split]={'base':metrics(z,d['y']),'candidates':{}}
 for name,path in paths:
  m=load_model(path).cuda();zz=forward(m,d['x'])['z'];r=metrics(zz,d['y'],z);report[split]['candidates'][name]=r
  if split=='discovery' and name!='slot4_control':
   H=m.head.weight.detach().cpu().reshape(10,16,5,5);expected=cache['z']-cache['old4']+mean4+torch.einsum('nhw,khw->nk',cache['variants']['source3_all']['delta'],H[:,4]);r['compilation_max_logit_error']=float((expected-zz).abs().max());r['compilation_prediction_disagreements']=int((expected.argmax(1)!=zz.argmax(1)).sum())
  print(split,name,json.dumps(r),flush=True)
 record('candidate_full_forwards',len(d['y'])*(1+len(paths)),__file__,split+'; seven weight-only candidates, fixed5258parameter architecture')
write('compiled-path-results.json',report)
