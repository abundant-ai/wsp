"""Audit saved selection decisions and descriptive paired differences; no forwards."""
from lab import *
ledger=read('ledger.json');records=[];errors=[];memo={}
closed=sorted(Path('.').glob('iter-*.json'),key=lambda p:int(p.stem.split('-')[1]))
def natural(checkpoint_hash,dataset,through):
    key=(checkpoint_hash,dataset,through)
    if key in memo:return memo[key]
    expected=4000 if dataset=='practice.pt' else 50000
    rows=[r for r in ledger if r['iteration']<=through and r['hash']==checkpoint_hash and r.get('status')=='complete' and r['data_path']==dataset and r['examples']==expected and r.get('transform')=='None' and r.get('intervention')=='None']
    for r in reversed(rows):
        path='diagnostics/'+r['name']+'.pt';a=torch.load(path,weights_only=True)
        if torch.equal(a['ids'],torch.arange(expected)):
            value=(a,{'probe':r['name'],'probe_iteration':r['iteration'],'checkpoint_hash':r['hash'],'diagnostic_hash':sha(path),'data_hash':r['data_hash'],'source_hash':r['source_hash']});memo[key]=value;return value
    raise ValueError('No complete natural output for '+str(key))
def accuracy(a,ids=None):
    z=a['z'] if ids is None else a['z'][ids];y=a['y'] if ids is None else a['y'][ids]
    return float((z.argmax(1)==y).double().mean()*100)
def paired_report(a,b,ids=None):
    assert torch.equal(a['ids'],b['ids']) and torch.equal(a['y'],b['y'])
    aa=a['z'].argmax(1)==a['y'];bb=b['z'].argmax(1)==b['y']
    if ids is not None:aa=aa[ids];bb=bb[ids]
    n=len(aa);resc=int((~aa&bb).sum());reg=int((aa&~bb).sum());delta=(resc-reg)/n;se=math.sqrt(max(0,(resc+reg)/n-delta*delta)/(n-1))
    return {'n':n,'initial_correct':int(aa.sum()),'final_correct':int(bb.sum()),'rescued':resc,'regressed':reg,'gain_percentage_points':100*delta,'conditional_normal_95_interval_percentage_points':[100*(delta-1.96*se),100*(delta+1.96*se)],'interval_scope':'Descriptive paired normal interval conditional on these checkpoints and samples. Not corrected for repeated adaptive selection; development is original training data, not independent validation.'}
initial_hash=sha('initial.pt');previous=initial_hash
for path in closed:
    row=read(path);n=row['iteration'];current=sha(path.with_suffix('.pt'))
    try:
        assert current==row['hash'] and sha(row['selected'])==current
        if current==previous:records.append({'iteration':n,'retained':True,'hash':current})
        else:
            bp,binding_bp=natural(previous,'practice.pt',n);np,binding_np=natural(current,'practice.pt',n);bd,binding_bd=natural(previous,'development.pt',n);nd,binding_nd=natural(current,'development.pt',n)
            ix=split_ids('confirm');beforep=accuracy(bp,ix);afterp=accuracy(np,ix);befored=accuracy(bd);afterd=accuracy(nd)
            assert afterp>beforep and afterd>=befored,'Selected transition violates strict confirmation gain/nonregressing development'
            meta=Path(row['selected']+'.json')
            if meta.exists():assert 'Calibration-only intermediate' not in read(meta).get('reason',''),'Selected explicitly ineligible intermediate'
            records.append({'iteration':n,'retained':False,'hash':current,'selected':row['selected'],'confirmation_before':beforep,'confirmation_after':afterp,'development_before':befored,'development_after':afterd,'practice_paired':paired_report(bp,np),'confirmation_paired':paired_report(bp,np,ix),'development_paired':paired_report(bd,nd),'bindings':{'practice_before':binding_bp,'practice_after':binding_np,'development_before':binding_bd,'development_after':binding_nd}})
    except Exception as exc:errors.append({'iteration':n,'error':str(exc)})
    previous=current
last=read(closed[-1])['iteration'];bp,bpi=natural(initial_hash,'practice.pt',last);np,npi=natural(previous,'practice.pt',last);bd,bdi=natural(initial_hash,'development.pt',last);nd,ndi=natural(previous,'development.pt',last)
a=state('initial.pt');b=state(closed[-1].with_suffix('.pt'));changes={k:{'changed_elements':int((a[k]!=b[k]).sum()),'delta_norm':float((b[k]-a[k]).norm())} for k in a if not torch.equal(a[k],b[k])}
report={'at_unix':time.time(),'source_hash':sha(__file__),'through_iteration':last,'closed_iterations':len(closed),'selected_changes':sum(not r['retained'] for r in records),'errors':errors,'scope':'Reconstruct every accepted checkpoint transition from prior/current saved natural predictions, excluding transforms/interventions and requiring complete canonical IDs. Verify strict practice-confirmation gain and nonregressing development. Retained decisions are not claims that every alternative was exhausted. No model execution, no author/reference access.','parameter_count':sum(v.numel() for v in b.values()),'current_hash':previous,'current_tensor_changes':changes,'initial_to_current':{'practice':paired_report(bp,np),'screen':paired_report(bp,np,split_ids('screen')),'confirmation':paired_report(bp,np,split_ids('confirm')),'development':paired_report(bd,nd)},'initial_to_current_bindings':{'practice_initial':bpi,'practice_current':npi,'development_initial':bdi,'development_current':ndi},'records':records}
write('diagnostics/selection-audit.json',report);print(json.dumps({k:v for k,v in report.items() if k not in ['records','initial_to_current_bindings']}))
if errors:raise RuntimeError('Selection audit failed')
