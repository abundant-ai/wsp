"""Separate each pathway's constant logit shift from example-dependent evidence."""
from common import *
guard();m=load_model('input/base.pt').cuda();d=dataset('discovery');o=forward(m,d['x'],keep=True);a=o['a'].cuda();pre=o['pre2'].cuda();b=o['b'].cuda();z=o['z'].cuda();y=d['y'].cuda();W=m.head.weight.reshape(10,16,5,5);rows=[];details={}
for src in range(8):
 for dst in range(16):
  guard();incoming=F.conv2d(a[:,src:src+1],m.conv2.weight[dst:dst+1,src:src+1]);bb=F.max_pool2d(F.relu(pre[:,dst:dst+1]-incoming),2)[:,0];delta=bb-b[:,dst];dz=torch.einsum('nhw,khw->nk',delta,W[:,dst]);mean=dz.mean(0);zz=z+dz-mean
  r={'src':src,'dst':dst,'uncentered':metrics(z+dz,y,z),'centered':metrics(zz,y,z),'mean_logit_change':mean.cpu().tolist(),'effect_rms':float(dz.square().mean().sqrt()),'centered_effect_rms':float((dz-mean).square().mean().sqrt()),'class_effects':{str(c):metrics(zz[y==c],y[y==c],z[y==c]) for c in range(10)}};rows.append(r);details[f'{src}-{dst}']={'dz':dz.cpu(),'mean':mean.cpu(),'delta':delta.cpu()}
write('centered-circuit-audit.json',{'baseline':metrics(z,y),'edges':rows});torch.save({'edges':details,'z':z.cpu(),'y':y.cpu(),'ids':d['ids']},'cache/centered-circuits.pt');record('centered_edge_probes',len(y)*128,__file__,'Discovery128 exact single-path removals, with constant-logit compensation; diagnostic candidate survey')
for r in sorted(rows,key=lambda r:r['centered']['gain_pp'],reverse=True)[:12]:print(json.dumps(r),flush=True)
