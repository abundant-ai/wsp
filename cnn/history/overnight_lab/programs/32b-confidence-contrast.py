"""Diagnose cached decision changes; no weight fitting or new model scoring."""
from lab import *

check_open();report={}
for name,base_tag,changed_tag in [('practice','i17-footwear-offset-practice','i29-shirt-offset-practice'),('development','i17-footwear-offset-development','i29-shirt-offset-development')]:
    base=diag(base_tag);edited=diag(changed_tag);z=base['z'];y=base['y'];before=z.argmax(1);after=edited['z'].argmax(1)
    contrast=z[:,6]-z[:,[0,2,3,4]].mean(1)
    family=[0,2,3,4,6];near=(z[:,family]>=z.max(1).values[:,None]-1.).sum(1)
    p=z.softmax(1)[:,6]
    groups={'rescued':(before!=y)&(after==y),'regressed':(before==y)&(after!=y),'changed_still_wrong':(before!=after)&(before!=y)&(after!=y)}
    entry={'groups':{},'competing_classes':{}}
    for group,mask in groups.items():
        entry['groups'][group]={'count':int(mask.sum()),'contrast_mean':float(contrast[mask].mean()),'contrast_quartiles':contrast[mask].quantile(torch.tensor([.25,.5,.75])).tolist(),'shirt_probability_mean':float(p[mask].mean()),'mean_nearby_family_classes':float(near[mask].float().mean())}
    for count in [1,2,3,4,5]:
        mask=(before!=after)&(near==count)
        entry['competing_classes'][str(count)]={'changed':int(mask.sum()),'rescued':int((mask&groups['rescued']).sum()),'regressed':int((mask&groups['regressed']).sum()),'changed_still_wrong':int((mask&groups['changed_still_wrong']).sum())}
    report[name]=entry
write('diagnostics/i32b-confidence-contrast.json',report);print('CONFIDENCE_CONTRAST',json.dumps(report))
log=read('analysis-ledger.json') if Path('analysis-ledger.json').exists() else []
log.append({'at_unix':time.time(),'source':__file__,'source_hash':sha(__file__),'inputs':{f'diagnostics/{p}.pt':sha(f'diagnostics/{p}.pt') for p in ['i17-footwear-offset-practice','i29-shirt-offset-practice','i17-footwear-offset-development','i29-shirt-offset-development']},'kind':'cached confidence/competition statistics only; no candidate score recomputation','new_model_evaluations':0})
write('analysis-ledger.json',log)
