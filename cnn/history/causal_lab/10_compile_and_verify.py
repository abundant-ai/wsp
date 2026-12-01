from common import *
guard();s=load('input/base.pt');p=load('threshold07.pt');edit={k:v.clone() for k,v in s.items()};oldhead=s['head.weight'].reshape(10,16,25)[:,4]
edit['conv2.weight'][4]=s['conv2.weight'][8]
edit['conv2.bias'][4]=s['conv2.bias'][8]-p['threshold']
edit['head.weight'].reshape(10,16,5,5)[:,4]=0
edit['head.weight'].reshape(10,16,5,5)[:,4,0,2]=p['readout_pair']
edit['head.bias']+=oldhead@p['old_mean']
path=save_candidate('10-threshold-circuit',edit,'Compiler verification control: exact realization of the unsuccessful07 conditional response prototype, including channel4 reuse cost. Not an accepted performance improvement.',__file__)
report={};d=dataset('diagnose');ix=load('input/split.pt')['diagnose'];cache=load('input/development-features.pt');h=cache['h'][ix];base=cache['z'][ix]
for candidate in ['09-centroid-head','09-blended-centroid-head','10-threshold-circuit']:
    state=load('candidates/'+candidate+'.pt');m=load_model('candidates/'+candidate+'.pt').cuda();actual=forward(m,d['x'])['z']
    if candidate=='10-threshold-circuit':expected=load('threshold07-target_pair_readout-diagnose.pt')['z']
    else:expected=F.linear(h,state['head.weight'],state['head.bias'])
    error=float((actual-expected).abs().max());disagreements=int((actual.argmax(1)!=expected.argmax(1)).sum());assert error<5e-4 and disagreements==0
    r={'max_logit_error':error,'prediction_disagreements':disagreements,'actual_forward_metrics':metrics(actual,d['y'],base),'parameter_count':sum(v.numel() for v in state.values())};report[candidate]=r
    torch.save({'z':actual,'y':d['y'],'ids':d['ids']},'verified10-'+candidate+'.pt');record('full_forward',len(d['y']),__file__,{'candidate':candidate,'purpose':'independent compiler verification'});print(candidate,json.dumps(r),flush=True)
write('compiler-verification10.json',{'passed':True,'candidates':report})
