from lab import *

it=Iteration(15,__file__)
ref=cached('i03-coat-offset-practice');report={}
for name,dy,cache_name in [('up',-1,'i14-up-features'),('down',1,'i14-down-features')]:
    cursor=[0]
    def shift(x,dy=dy):return F.pad(x,(1,1,1,1))[:,:,1-dy:29-dy,1:29]
    def restore_top(b):
        start=cursor[0];cursor[0]+=len(b)
        b=b.clone();b[:,:,0]=ref['b'][start:cursor[0],:,0].cuda();return b
    out=it.probe(tag=f'{name}-restore-top-row',split='all',transform=shift,intervention=('b',restore_top))
    moved=cached(cache_name);y=out['y'];h=state(it.base)['head.weight'].view(10,16,5,5)
    delta=moved['b']-ref['b'];wd=h[4]-h[2]
    top=(delta[:,:,0]*wd[:,0]).sum((1,2));all_rows=(delta*wd).sum((1,2,3))
    report[name]={'paired_against_shift':paired(moved,out),'paired_against_natural':paired(ref,out),'class_accuracy':metrics(out['z'],y)['class_accuracy'],'coat_pullover_shift_by_class':[float(all_rows[y==c].mean()) for c in range(10)],'top_row_part_by_class':[float(top[y==c].mean()) for c in range(10)]}
print('TOP_BOUNDARY',json.dumps(report));write('diagnostics/i15-top-boundary.json',report)
it.finish(it.base,'Causal patch restored the unshifted top feature row during shifted inference. This is a diagnostic using paired input views, not a deployable classifier. Global translation-direction removal was not attempted because iteration 14 showed substantial class information along that direction.')
write('research-state.json',{'iteration':15,'incumbent':'iter-15.pt','next':'Close position-sensitivity investigation after top-boundary attribution; prioritize natural clothing errors. Global translation projection and vertical smoothing are not selected.'})
