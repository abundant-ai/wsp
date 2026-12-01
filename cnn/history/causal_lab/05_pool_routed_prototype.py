from common import *
guard();s=load('input/base.pt');params=load('gate03.pt');v=params['v'];base=load('cache/gate03-derive.pt')
y=base['y'];p=base['z'].argmax(1);pd=base['down_z'].argmax(1)
pos=(y==6)&(p==2)&(pd==6);neg=(y==2)&(p==2)&(pd==6)
picked=(base['patch']@v)[torch.arange(len(y)),base['winner']]
center=(picked[pos].mean()+picked[neg].mean())/2
scale=picked[pos|neg].std().clamp_min(.05)
lam=.1*s['conv2.weight'][8].norm()
oldhead=s['head.weight'].reshape(10,16,25)[:,4,:]
oldmean=base['old_b4'].flatten(1).mean(0);compensation=oldhead@oldmean
report={}
for split in ['derive','diagnose']:
    d=load('cache/gate03-'+split+'.pt');patch=d['patch'];pre=patch@s['conv2.weight'][8].flatten()+s['conv2.bias'][8]
    added=lam*((patch@v)-center);old=F.relu(pre.amax(1));new=F.relu((pre+added).amax(1));feature=(new-old)/lam/scale
    raw=d['z'].clone();raw[:,6]+=.5*feature
    # Capacity accounting: channel4 must be repurposed. Its old output contribution
    # is removed and only its unconditional derive mean is restored.
    compiled=d['z']-d['old_b4'].flatten(1)@oldhead.T+compensation
    compiled[:,6]+=.5*feature
    top=d['z'].topk(2,dim=1);gate=(((top.indices[:,0]==2)&(top.indices[:,1]==6))|((top.indices[:,0]==6)&(top.indices[:,1]==2)))&((top.values[:,0]-top.values[:,1])<1)
    context=d['z'].clone();context[:,6]+=.5*feature*gate
    pp=d['z'].argmax(1);dd=d['down_z'].argmax(1);yy=d['y'];a=(yy==6)&(pp==2)&(dd==6);b=(yy==2)&(pp==2)&(dd==6)
    r={'local_routed_feature':metrics(raw,yy,d['z']),'including_channel_reuse':metrics(compiled,yy,d['z']),'extra_global_pair_gate':metrics(context,yy,d['z']),'paired_feature_means':[float(feature[a].mean()),float(feature[b].mean())],'pool_winner_changed_fraction':float((pre.argmax(1)!=(pre+added).argmax(1)).float().mean())}
    report[split]=r;torch.save({'z':compiled,'local_z':raw,'context_z':context,'y':yy,'ids':d['ids']},'prototype05-'+split+'.pt');record('exact_local_activation_prototype',len(yy),__file__,{'split':split,'single_pass_compilable_without_global_gate':True});print(split,json.dumps(r),flush=True)
torch.save({'v':v,'center':center,'scale':scale,'lambda':lam,'old_b4_mean':oldmean},'pool-route05.pt')
report['construction']={'lambda':float(lam),'scale':float(scale),'center':float(center),'normalizer':'standard deviation over both paired cohorts, floored at0.05; avoids03 near-zero rescue mean','capacity':'reuse conv2 channel4; compare its response to original channel8 at(0,2)','exactly_compilable_local_variant':True,'extra_global_pair_gate_compilable':False}
write('pool-routed05.json',report)
