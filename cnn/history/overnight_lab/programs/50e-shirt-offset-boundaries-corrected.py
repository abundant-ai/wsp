# Corrects50d: exclude the shirt self-transition, which counted unchanged predictions. Other competitor rows are unchanged.
from lab import *
check_open()
r={}
for name,base_name,edit_name in [('practice','i17-footwear-offset-practice','i29-shirt-offset-practice'),('development','i17-footwear-offset-development','i29-shirt-offset-development')]:
    a=diag(base_name);b=diag(edit_name);old=a['z'].argmax(1);new=b['z'].argmax(1);y=a['y'];g={}
    for competitor in range(10):
        if competitor==6:continue
        changed=(old==competitor)&(new==6)
        if not changed.any():continue
        g[LABELS[competitor]]={'changed':int(changed.sum()),'rescued_shirts':int((changed&(y==6)).sum()),'regressed_competitor':int((changed&(y==competitor)).sum()),'still_wrong':int((changed&(y!=6)&(y!=competitor)).sum()),'true_class_counts':torch.bincount(y[changed],minlength=10).tolist()}
    r[name]=g
write('diagnostics/i50e-shirt-offset-boundaries.json',r);print('SHIRT_OFFSET_BOUNDARIES',json.dumps(r))
p=Path('analysis-ledger.json');rows=read(p) if p.exists() else [];rows.append({'name':'i50e-shirt-offset-boundaries','source':__file__,'source_hash':sha(__file__),'inputs':{x:sha('diagnostics/'+x+'.pt') for x in ['i17-footwear-offset-practice','i29-shirt-offset-practice','i17-footwear-offset-development','i29-shirt-offset-development']},'new_model_evaluations':0,'cached_score_operations':'Decomposition of an already-measured fixed offset by prior winning class; no new scores, thresholds or candidate search.'});write(p,rows)
r=read('research-state.json');r.update(updated_unix=time.time(),next='Inspect failed shirt-offset boundary decomposition. Existing B2 sleeve-height contrast reinforces hard top/shirt errors, so no readout added. Do not infer class bias from aggregate directed counts alone; use this already-observed control to decide whether any narrower hypothesis is supported.');write('research-state.json',r)
