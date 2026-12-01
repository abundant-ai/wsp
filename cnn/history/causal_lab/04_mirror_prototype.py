from common import *
guard();m=load_model('input/base.pt').cuda();report={}
for split in ['discovery','diagnose']:
    d=dataset(split);base=load('cache/discovery-clean.pt') if split=='discovery' else forward(m,d['x'])
    reflected=forward(m,d['x'],'mirror',keep=split=='discovery')
    if split=='discovery':torch.save(reflected,'cache/discovery-mirror.pt')
    record('full_forward',len(d['y'])*(1 if split=='discovery' else 2),__file__,{'split':split,'views':['clean','mirror']})
    z=base['z'];zf=reflected['z'];gap=z.topk(2,dim=1).values;gate=(gap[:,0]-gap[:,1])<1
    average=(z+zf)/2;conditional=torch.where(gate[:,None],average,z)
    r={'baseline':metrics(z,d['y']),'mirror_alone':metrics(zf,d['y'],z),'average':metrics(average,d['y'],z),'conditional':metrics(conditional,d['y'],z),'gated_examples':int(gate.sum()),'valid_weight_submission':False,'inference':'one or two full model forwards'}
    report[split]=r;torch.save({'z':z,'mirror_z':zf,'y':d['y'],'ids':d['ids']},'mirror04-'+split+'.pt');print(split,json.dumps(r),flush=True)
w=m.conv1.weight.detach().cpu().flatten(1);wf=m.conv1.weight.detach().cpu().flip(-1).flatten(1)
cos=F.normalize(w,dim=1)@F.normalize(wf,dim=1).T
report['conv1_mirror_cosine']=cos.tolist();write('mirror-prototype04.json',report);print('KERNEL_MIRROR_COSINE',cos.tolist(),flush=True)
