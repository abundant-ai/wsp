"""Exact forward causal tracing; no fitting, gradients, or held-out data."""
from common import *
guard();m=load_model('input/base.pt').cuda();d=dataset('discovery');o=forward(m,d['x'],keep=True);y=d['y'];z=o['z'];p=z.argmax(1);W=m.head.weight.detach().cpu().reshape(10,16,5,5)
coh={'error_shirt_pullover':(y==6)&(p==2),'correct_shirt':(y==6)&(p==6),'correct_pullover':(y==2)&(p==2),'error_pullover_shirt':(y==2)&(p==6)}
report={'base':metrics(z,y),'cohort_sizes':{k:int(v.sum()) for k,v in coh.items()},'variants':{}}
# Existing channel4 is occupied; document its displacement cost.
old4=torch.einsum('nhw,khw->nk',o['b'][:,4],W[:,4]);mean4=old4.mean(0);zdrop=z-old4+mean4
report['slot4_cost']=metrics(zdrop,y,z)
cache={'y':y,'ids':d['ids'],'z':z,'b':o['b'],'old4':old4,'mean4':mean4,'variants':{}}
k=m.conv2.weight[5:6,3:4].detach();dc=k.mean()*torch.ones_like(k)
for name,remove in [('source3_all',k),('source3_dc',dc),('source3_spatial',k-dc)]:
    bb=[]
    for a,pre in zip(o['a'].split(512),o['pre2'].split(512)):
        a=a.cuda();pre=pre.cuda();v=pre[:,5:6]-F.conv2d(a[:,3:4],remove);bb.append(F.max_pool2d(F.relu(v),2).cpu()[:,0])
    new=torch.cat(bb);delta=new-o['b'][:,5];margin_delta=delta*(W[6,5]-W[2,5]);rows=[]
    for pos in range(25):
        rr,cc=divmod(pos,5);dz=delta[:,rr,cc,None]*W[:,5,rr,cc][None]
        zz=z+dz;pp=zz.argmax(1)
        rows.append({'row':rr,'col':cc,**metrics(zz,y,z),'shirt_rescue':int((coh['error_shirt_pullover']&(pp==6)).sum()),'pullover_damage':int((coh['correct_pullover']&(pp!=2)).sum()),'mean_margin_shift':{c:float(margin_delta[v,rr,cc].mean()) for c,v in coh.items()}})
    report['variants'][name]={'all':metrics(z+torch.einsum('nhw,khw->nk',delta,W[:,5]),y,z),'cells':rows,'mean_margin_maps':{c:margin_delta[v].mean(0).tolist() for c,v in coh.items()},'mean_response_delta':{c:delta[v].mean(0).tolist() for c,v in coh.items()}}
    cache['variants'][name]={'b':new,'delta':delta}
# Examine spatial coefficient maps and raw activations for interpreting hypotheses.
report['head_margin_map']=(W[6,5]-W[2,5]).tolist();report['source3_kernel']=k.cpu().tolist();report['source3_kernel_mean']=float(k.mean())
write('spatial-audit.json',report);pathlib.Path('cache').mkdir(exist_ok=True);torch.save(cache,'cache/spatial.pt');record('causal_spatial_audit',len(y)*76,__file__,'3 source-kernel interventions localized to25 spatial cells; discovery only')
print('BASE',report['base'],'SLOT4',report['slot4_cost'])
for name,v in report['variants'].items():
 print(name,'full',v['all']);print('error margin map',v['mean_margin_maps']['error_shirt_pullover']);print('correct pullover margin map',v['mean_margin_maps']['correct_pullover']);print('cells with positive net effect', [{k:r[k] for k in ['row','col','rescues','regressions','shirt_rescue','pullover_damage']} for r in v['cells'] if r['rescues']>r['regressions']])
