from lab import *

it=Iteration(12,__file__)
ref=cached('i03-coat-offset-practice')
report={}
for name,dy,dx in [('left',0,-1),('right',0,1),('up',-1,0),('down',1,0)]:
    def shift(x,dy=dy,dx=dx):
        padded=F.pad(x,(1,1,1,1))
        return padded[:,:,1-dy:29-dy,1-dx:29-dx]
    out=it.probe(tag=f'shift-{name}',split='all',transform=shift)
    y=ref['y'];z=ref['z'];p=z.argmax(1)
    met=metrics(out['z'],y)
    true_margin=lambda q:q.gather(1,y[:,None]).squeeze(1)-q.masked_fill(F.one_hot(y,10).bool(),-torch.inf).amax(1)
    delta=true_margin(out['z'])-true_margin(z)
    report[name]={'paired':paired(ref,out),'class_accuracy':met['class_accuracy'],'true_margin_change_by_class':[float(delta[y==c].mean()) for c in range(10)],'coat_predictions':int((out['z'].argmax(1)==4).sum()),'clothing_errors_rescued':int(((p!=y)&(out['z'].argmax(1)==y)&((y==0)|(y==2)|(y==3)|(y==4)|(y==6))).sum())}
print('TRANSLATION',json.dumps(report));write('diagnostics/i12-translation.json',report)
w=state(it.base)['head.weight'].view(10,16,5,5)
smooth=F.avg_pool2d(F.pad(w,(1,1,1,1),mode='replicate'),3,stride=1)
print('READOUT_ROUGHNESS',json.dumps({'total_norm':float(w.norm()),'rough_component_norm':float((w-smooth).norm()),'class_rough_fraction':[((w[c]-smooth[c]).norm()/w[c].norm()).item() for c in range(10)]}))
it.finish(it.base,'Four single-pixel translation probes measure sensitivity to object position and pooling phase, with per-class true-margin changes. Readout spatial roughness measured without changing weights. No candidate selected.')
write('research-state.json',{'iteration':12,'incumbent':'iter-12.pt','next':'Use translation results to decide whether a small spatial readout smoothing edit is justified; test its natural and shifted behavior separately.'})
