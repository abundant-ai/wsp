from common import *
guard();base=load_model('input/base.pt').cuda();names=['upper_middle_all_outputs','upper_middle_pair_margin','upper_middle_half','dark_seam_neck_relevant_q50','dark_seam_neck_relevant_q75'];models={name:load_model('candidates/'+name+'.pt').cuda() for name in names};report={};all_d=load('input/development.pt');split_ids=load('input/split.pt')['derive'][4096:];d={'x':all_d['x'][split_ids],'y':all_d['y'][split_ids],'ids':split_ids};W=base.head.weight.detach().cpu().reshape(10,16,5,5);mean4=load('cache/spatial.pt')['mean4']
for split in ['replication','diagnose','practice']:
 if split!='replication':d=dataset(split)
 out=forward(base,d['x'],keep=True);z=out['z'];y=d['y'];old4=torch.einsum('nhw,khw->nk',out['b'][:,4],W[:,4]);report[split]={'base':metrics(z,y),'candidates':{}};preds={'base':z,'y':y,'ids':d['ids']}
 for name,m in models.items():
  zz=forward(m,d['x'])['z'];r=metrics(zz,y,z);r['per_class']={str(c):metrics(zz[y==c],y[y==c],z[y==c]) for c in range(10)}
  if name=='upper_middle_all_outputs':
   r['ideal_patch_with_original_slot4_restored']=metrics(zz+old4-mean4,y,z)
   changed=zz.argmax(1);old=z.argmax(1);pairs=[]
   for truth in range(10):
    for wrong in range(10):
     if truth==wrong:continue
     nr=int(((y==truth)&(old==wrong)&(changed==truth)).sum());nb=int(((y==truth)&(old==truth)&(changed==wrong)).sum())
     if nr or nb:pairs.append({'true_class':truth,'wrong_class':wrong,'rescues':nr,'regressions':nb})
   r['confusion_transitions']=pairs
  report[split]['candidates'][name]=r;preds[name]=zz;print(split,name,{k:v for k,v in r.items() if k not in ['per_class','confusion_transitions']},flush=True)
 torch.save(preds,'replication-'+split+'-predictions.pt');record('replication_full_forwards',len(y)*(1+len(models)),__file__,split+' five finalists; no new candidates')
write('replication-results.json',report)
