from common import *
guard();m=load_model('input/base.pt').cuda();base=load('cache/discovery-clean.pt');y=base['y'];p=base['z'].argmax(1);rows={}
for view in ['down','up']:
    donor=load('cache/discovery-'+view+'.pt');rescue=(p!=y)&(donor['z'].argmax(1)==y)
    rows[view]={}
    for layer,n in [('a',8),('b',16)]:
        rows[view][layer]=[]
        for c in range(n):
            h=base[layer].cuda().clone();h[:,c]=donor[layer][:,c].cuda()
            if layer=='a':h=F.max_pool2d(F.relu(m.conv2(h)),2)
            z=m.head(h.flatten(1)).cpu();r=metrics(z,y,base['z']);r['channel']=c;r['donor_rescuable_recovered']=int(((z.argmax(1)==y)&rescue).sum());rows[view][layer].append(r)
            record('diagnostic_partial_forward',len(y),__file__,{'donor_view':view,'layer':layer,'channel':c,'oracle_donor_not_weight_submission':True})
    print(view,json.dumps(rows[view]),flush=True)
write('localization02.json',rows)
# Concrete conditional reference, with gates determined only by current predictions.
# This is deployable as a multi-pass wrapper, not yet a weight-space edit.
top=base['z'].topk(2,dim=1);gap=top.values[:,0]-top.values[:,1]
down=load('cache/discovery-down.pt')['z'];up=load('cache/discovery-up.pt')['z'];report={}
gate_down=(top.indices[:,0]==2)&(top.indices[:,1]==6)&(gap<1)
gate_up=(top.indices[:,0]==6)&(top.indices[:,1]==2)&(gap<1)
for name,gate,donor in [('down_on_2_vs_6',gate_down,down),('up_on_6_vs_2',gate_up,up)]:
    out=torch.where(gate[:,None],(base['z']+donor)/2,base['z']);report[name]=metrics(out,y,base['z'])|{'gated_examples':int(gate.sum())}
combo=torch.where(gate_down[:,None],(base['z']+down)/2,base['z']);combo=torch.where(gate_up[:,None],(base['z']+up)/2,combo)
report['combined']=metrics(combo,y,base['z'])|{'gated_examples':int((gate_down|gate_up).sum())}
write('conditional-reference02.json',report);print('CONDITIONAL',json.dumps(report),flush=True)
# Label-informed localization only: which channel/location changes carry the
# corrected 6-versus2 margin for the matched original2->down6 rescue cohort?
donor=load('cache/discovery-down.pt');cohort=(y==6)&(p==2)&(donor['z'].argmax(1)==6)
w=(m.head.weight[6]-m.head.weight[2]).reshape(16,5,5).cpu();effect=(donor['b']-base['b'])*w
mean=effect[cohort].mean(0);vals,ix=mean.flatten().topk(12)
report={'cohort_n':int(cohort.sum()),'mean_margin_change':float(mean.sum()),'top_components':[{'channel':int(i//25),'row':int(i%25//5),'col':int(i%5),'mean_margin_contribution':float(v)} for i,v in zip(ix,vals)]}
write('paired-margin02.json',report);print('PAIRED_MARGIN',json.dumps(report),flush=True)
