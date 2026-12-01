from common import *
guard();s=load('input/base.pt');cache=load('cache/centered-circuits.pt');paths=[]
# Authored choices: best discovery net repair; only top-ranked CE improvement;
# largest shirt-specific change; original3->5 pathway as mechanistic control.
for src,dst in [(0,0),(2,8),(3,8),(3,5)]:
 t={k:v.clone() for k,v in s.items()};t['conv2.weight'][dst,src]=0;t['head.bias']-=cache['edges'][f'{src}-{dst}']['mean'];name=f'centered_edge_{src}_{dst}';paths.append((name,save_candidate(name,t,'Remove one9weight pathway and subtract its unconditional mean discovery logit change; preserves mean scores',__file__)))
# Attenuate the upper-middle candidate's routed difference, retaining exact architecture.
t=load('candidates/upper_middle_all_outputs.pt');W=t['head.weight'].reshape(10,16,5,5);R=W[:,4].clone();W[:,4]*=.5;W[:,5]+=.5*R
paths.append(('upper_middle_half',save_candidate('upper_middle_half',t,'Half-strength routed upper-neckline counterfactual, to limit collateral changes',__file__)))
report={};base=load_model('input/base.pt').cuda()
for split in ['discovery','diagnose','practice']:
 d=dataset(split);z=forward(base,d['x'])['z'];report[split]={'base':metrics(z,d['y']),'candidates':{}}
 for name,path in paths:
  zz=forward(load_model(path).cuda(),d['x'])['z'];r=metrics(zz,d['y'],z);report[split]['candidates'][name]=r;print(split,name,json.dumps(r),flush=True)
 record('candidate_full_forwards',len(d['y'])*(1+len(paths)),__file__,split+' five centered/path candidates')
write('centered-candidate-results.json',report)
