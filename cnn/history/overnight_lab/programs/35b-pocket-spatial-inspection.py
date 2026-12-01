from lab import *
check_open()
a=cached('i35-upper-pocket-practice');ref=cached('i17-footwear-offset-practice');syn=cached('i35-upper-pocket-synthetic');y=a['y'];pred=ref['z'].argmax(1)
r={'synthetic_maps':syn['b'][:,4].tolist(),'class_mean_maps':{LABELS[c]:a['b'][y==c,4].mean(0).tolist() for c in [0,2,3,4,6]},'groups':{}}
# The synthetic pocket bottom lands at row1, so examine it explicitly instead
# of inferring collar selectivity from the row0 top-edge response.
for true,wrong in [(6,6),(6,0),(6,2),(6,4),(0,0),(0,6),(2,2),(2,6),(4,4),(4,6)]:
    mask=(y==true)&(pred==wrong);v=a['b'][mask,4,1,2]
    r['groups'][f'{LABELS[true]}_as_{LABELS[wrong]}']={'count':int(mask.sum()),'row1_center_mean':float(v.mean()),'active_fraction':float((v>0).float().mean()),'mean_map':a['b'][mask,4].mean(0).tolist()}
write('diagnostics/i35b-pocket-spatial.json',r);print('POCKET_SPATIAL',json.dumps(r))
p=Path('analysis-ledger.json');rows=read(p) if p.exists() else [];rows.append({'name':'i35b-pocket-spatial-inspection','source':__file__,'source_hash':sha(__file__),'inputs':{x:sha('cache/'+x+'.pt') for x in ['i35-upper-pocket-practice','i17-footwear-offset-practice','i35-upper-pocket-synthetic']},'new_model_evaluations':0,'cached_score_operations':'None; feature statistics only.'});write(p,rows)
write('research-state.json',{'iteration':35,'incumbent':'iter-35.pt','next':'Inspect pocket response at the synthetic notch-bottom location, not merely the upper silhouette edge. No readout is justified unless hard-group evidence supports it.'})
