from common import *
guard();s=load('input/base.pt');split=load('input/split.pt');full=load('input/development-features.pt')
ids=split['derive'];h=full['h'][ids].reshape(-1,16,5,5);z=full['z'][ids];y=full['y'][ids]
#06 shows rescue cases have TOO LITTLE channel8 evidence; down-shifting increases
# it. A cap would have the wrong sign. Strengthen only the high-response regime.
threshold=torch.quantile(h[(z.argmax(1)==2)&(y==2),8,0,2],.75)
w=s['head.weight'].reshape(10,16,5,5);readout=w[:,8,0,2].clone();pair=torch.zeros(10);pair[6]=(readout[6]-readout[2])/2;pair[2]=-pair[6]
oldread=w[:,4].flatten(1);oldmean=h[:,4].flatten(1).mean(0);restore=oldread@oldmean
params={'threshold':threshold,'readout_all':readout,'readout_pair':pair,'old_mean':oldmean,'channel':8,'site':[0,2]};torch.save(params,'threshold07.pt')
report={'threshold':float(threshold),'readout_all':readout.tolist(),'readout_pair':pair.tolist(),'why':'Matched rescues increase this positive shirt-vs-pullover feature; strengthen its tail, do not cap it.'}
for name in ['derive','diagnose']:
    ix=split[name];hh=full['h'][ix].reshape(-1,16,5,5);zz=full['z'][ix];yy=full['y'][ix]
    excess=F.relu(hh[:,8,0,2]-threshold)
    costed=zz-hh[:,4].flatten(1)@oldread.T+restore
    rr={'base':metrics(zz,yy),'capacity_reclaim_only':metrics(costed,yy,zz)}
    for label,r in [('existing_feature_readout',readout),('target_pair_readout',pair)]:
        pure=zz+excess[:,None]*r;compiled=costed+excess[:,None]*r
        rr[label]={'pure_prototype':metrics(pure,yy,zz),'including_capacity_cost':metrics(compiled,yy,zz)}
        torch.save({'z':compiled,'pure_z':pure,'y':yy,'ids':ix},f'threshold07-{label}-{name}.pt')
    record('single_pass_compilable_prototype',len(ix),__file__,{'split':name,'variants':2,'conditional':'ReLU(B8[0,2]-threshold)'});report[name]=rr;print(name,json.dumps(rr),flush=True)
write('threshold-prototype07.json',report)
