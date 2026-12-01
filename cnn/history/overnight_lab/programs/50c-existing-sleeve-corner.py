from lab import *
check_open()
s=state('iter-50.pt');h=s['head.weight'].view(10,16,5,5)
r={'feature':'B[channel2,row2,col4] minus B[channel2,row4,col4]; same learned right-side ending at mid-height versus lower hem','top_minus_shirt_head_map':(h[0,2]-h[6,2]).tolist(),'datasets':{}}
for name,cachename in [('practice','i36-pocket-top-practice'),('development','i50-pocket-footwear-development')]:
    a=cached(cachename);y=a['y'];pred=a['z'].argmax(1);upper=a['b'][:,2,2,4];lower=a['b'][:,2,4,4];v=upper-lower
    g={}
    for true,predicted in [(0,0),(0,6),(6,6),(6,0),(2,2),(2,0),(3,3),(3,0),(4,4),(4,0)]:
        mask=(y==true)&(pred==predicted)
        if not mask.any():continue
        g[f'{LABELS[true]}_as_{LABELS[predicted]}']={'count':int(mask.sum()),'contrast_mean':float(v[mask].mean()),'contrast_quartiles':v[mask].quantile(torch.tensor([.25,.5,.75])).tolist(),'upper_mean':float(upper[mask].mean()),'lower_mean':float(lower[mask].mean()),'top_minus_shirt_margin':float((a['z'][:,0]-a['z'][:,6])[mask].mean())}
    r['datasets'][name]={'global_contrast_mean':float(v.mean()),'global_contrast_std':float(v.std()),'groups':g}
write('diagnostics/i50c-existing-sleeve-corner.json',r);print('EXISTING_SLEEVE_CORNER',json.dumps(r))
p=Path('analysis-ledger.json');rows=read(p) if p.exists() else [];rows.append({'name':'i50c-existing-sleeve-corner','source':__file__,'source_hash':sha(__file__),'inputs':{'checkpoint':sha('iter-50.pt'),'practice_cache':sha('cache/i36-pocket-top-practice.pt'),'development_current_cache':sha('cache/i50-pocket-footwear-development.pt')},'new_model_evaluations':0,'cached_score_operations':'Existing spatial feature contrast and head-map inspection only; no candidate scoring or coefficient fitting.'});write(p,rows)
r=read('research-state.json');r.update(updated_unix=time.time(),next='Inspect existing B2 right-sleeve-ending height contrast on hard top/shirt groups. Atlas shows a clear short-sleeve corner response, but only hard-group evidence can justify a modest centered readout. No layer/capacity change or head coefficient has been selected yet.');write('research-state.json',r)
