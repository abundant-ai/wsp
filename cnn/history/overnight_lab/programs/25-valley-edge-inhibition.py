from lab import *

it=Iteration(25,__file__)
def inhibited_valley(s):
    w=s['conv1.weight'][:,0];dc=w.sum((1,2))
    g1=(w[1,:,0].sum()-w[1,:,2].sum())/2
    g6=(w[6,:,2].sum()-w[6,:,0].sum())/2
    dc_norm=dc[1]/g1+dc[6]/g6;bias_norm=s['conv1.bias'][1]/g1+s['conv1.bias'][6]/g6
    ratio=dc_norm/dc[3]
    s['conv1.weight'][2,0]=torch.tensor([[.5,-1,.5]]*3)/3;s['conv1.bias'][2]=-.03
    s['conv2.weight'][4].zero_()
    for c,coef in [(2,1.),(1,-.5/g1),(6,-.5/g6),(3,.5*ratio)]:
        s['conv2.weight'][4,c,:,1]=coef/3
    s['conv2.bias'][4]=.5*bias_norm-.5*ratio*s['conv1.bias'][3]-.02
    s['head.weight'].view(10,16,5,5)[:,4].zero_()
p=it.edit('disconnected-edge-inhibited-valley',inhibited_valley,base='i23-current-consolidation.pt',reason='A simple valley filter responds at the flanks of bright lines and single edges after max pooling. For ideal contrasts, subtracting half the absolute left-right gradient cancels those flanks while retaining a two-sided dark valley. Approximate absolute gradient with the existing opposite edge channels, normalized by their algebraic horizontal gains and corrected for DC/bias. First test explicit synthetic counterexamples; no readout or fitting.')
patterns=torch.zeros(8,1,28,28)
patterns[1].fill_(.7)
patterns[2,:,:,:14]=.7;patterns[3,:,:,14:]=.7
patterns[4].fill_(.7);patterns[4,:,:,14]=0
patterns[5,:,:,14]=.7
patterns[6].fill_(.7);patterns[6,:,:,14]=.5
patterns[7].fill_(.5);patterns[7,:,:,14]=.7
names=['black','uniform-gray','bright-left-edge','bright-right-edge','dark-line','bright-line','weak-dark-line','weak-bright-line']
def synthetic(x):return patterns.to(x.device)
# The wrapper's inherited class labels are irrelevant on these explicit synthetic
# images. Only feature responses are interpreted; the forward work is still logged.
old=it.probe('i09-disconnected-fine-valley.pt',tag='synthetic-old-valley',ids=torch.arange(8),transform=synthetic,keep=True)
new=it.probe(p,tag='synthetic-inhibited-valley',ids=torch.arange(8),transform=synthetic,keep=True)
report={name:{'old_peak':float(old['b'][i,4].max()),'new_peak':float(new['b'][i,4].max()),'old_map':old['b'][i,4].tolist(),'new_map':new['b'][i,4].tolist()} for i,name in enumerate(names)}
write('diagnostics/i25-synthetic-valley.json',{'warning':'Synthetic feature tests, not classification accuracy measurements','patterns':report})
print('SYNTHETIC_FEATURE_RESPONSES',json.dumps({k:{kk:vv for kk,vv in v.items() if kk.endswith('peak')} for k,v in report.items()}))
it.finish(it.base,'Tested a manually derived edge-inhibited valley circuit only on eight explicit synthetic inputs. Wrapper class scores are not interpreted for these inputs. Incumbent preserved; assess the actual computation before natural-image probes.')
write('research-state.json',{'iteration':25,'incumbent':'iter-25.pt','next':'Inspect synthetic dark/bright line and edge responses. Only proceed to garment analysis if the inhibition gives the intended selectivity; preserve weak-contrast and pooling-phase caveats.'})
