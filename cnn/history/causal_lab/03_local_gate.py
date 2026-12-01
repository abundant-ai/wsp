from common import *
guard();m=load_model('input/base.pt').cuda();reports={}
def collect(split):
    d=dataset(split);patches=[];zs=[];zd=[];old=[]
    for x in d['x'].split(512):
        guard();x=x.cuda();a=F.max_pool2d(F.relu(m.conv1(x)),2);pre=m.conv2(a);b=F.max_pool2d(F.relu(pre),2)
        # Four conv2 receptive fields competing for pooled cell(row0,col2).
        pp=F.unfold(a,3).reshape(len(x),72,11,11)[:,:,0:2,4:6].reshape(len(x),72,4).transpose(1,2)
        winner=pre[:,8,0:2,4:6].reshape(len(x),4).argmax(1)
        patches.append({'all':pp.cpu(),'winner':winner.cpu()});zs.append(m.head(b.flatten(1)).cpu());old.append(b[:,4].cpu())
        ad=F.max_pool2d(F.relu(m.conv1(shift(x,dy=1))),2);bd=F.max_pool2d(F.relu(m.conv2(ad)),2);zd.append(m.head(bd.flatten(1)).cpu())
    out={'patch':torch.cat([p['all'] for p in patches]),'winner':torch.cat([p['winner'] for p in patches]),'z':torch.cat(zs),'down_z':torch.cat(zd),'old_b4':torch.cat(old),'y':d['y'],'ids':d['ids']}
    torch.save(out,'cache/gate03-'+split+'.pt');record('full_forward',2*len(d['y']),__file__,{'split':split,'views':['clean','down'],'purpose':'paired gate construction'});return out
d=collect('derive');y=d['y'];p=d['z'].argmax(1);pd=d['down_z'].argmax(1)
pos=(y==6)&(p==2)&(pd==6);hardneg=(y==2)&(p==2)&(pd==6)
picked=d['patch'][torch.arange(len(y)),d['winner']]
delta=picked[pos].mean(0)-picked[hardneg].mean(0)
# Same-image translation preserves brightness; focus on spatial arrangement by
# removing each input channel's constant 3x3 component from the contrast.
v=delta.reshape(8,9);v=v-v.mean(1,keepdim=True);v=v.flatten();v=v/v.norm()
q=(d['patch']@v).amax(1)
safe=(p==y)&(y!=6);threshold=torch.quantile(q[safe],.95)
gate=F.relu(q-threshold);scale=gate[pos].mean().clamp_min(1e-6)
torch.save({'v':v,'threshold':threshold,'scale':scale,'positive_ids':d['ids'][pos],'hardnegative_ids':d['ids'][hardneg]},'gate03.pt')
def describe(dd):
    yy=dd['y'];pp=dd['z'].argmax(1);dp=dd['down_z'].argmax(1);qq=(dd['patch']@v).amax(1);gg=F.relu(qq-threshold)/scale
    rr={'cohorts':{}}
    groups={'paired_rescue':(yy==6)&(pp==2)&(dp==6),'paired_harm':(yy==2)&(pp==2)&(dp==6),'correct_nonshirt':(pp==yy)&(yy!=6)}
    for name,mask in groups.items():rr['cohorts'][name]={'n':int(mask.sum()),'active_fraction':float((qq[mask]>threshold).float().mean()),'mean_gate':float(gg[mask].mean())}
    # Valid input-only activation prototype: no labels or donor view in its rule.
    z=dd['z'].clone();z[:,6]+=.5*gg;rr['ungated_class_context']=metrics(z,yy,dd['z'])
    # Separate richer prototype: output context cannot automatically be compiled
    # into the original local conv2 channel, so mark its representability separately.
    top=dd['z'].topk(2,dim=1);context=((top.indices[:,0]==2)&(top.indices[:,1]==6))|((top.indices[:,0]==6)&(top.indices[:,1]==2))
    z2=dd['z'].clone();z2[:,6]+=.5*gg*context
    rr['with_pair_context']=metrics(z2,yy,dd['z']);return rr
reports['derive']=describe(d);reports['diagnose']=describe(collect('diagnose'))
reports['definition']={'threshold':float(threshold),'scale':float(scale),'local_site':[0,2],'existing_donor_channel':8,'head_correction':'+0.5 normalized gate to class6','labels_at_inference':False,'donor_at_inference':False,'local_gate_compilable':True,'pair_context_requires_extra_global_gating':True}
write('gate-prototype03.json',reports);print(json.dumps(reports,indent=2),flush=True)
