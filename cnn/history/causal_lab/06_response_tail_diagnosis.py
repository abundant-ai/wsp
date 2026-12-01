from common import *
guard();s=load('input/base.pt');report={}
base=load('cache/discovery-clean.pt');down=load('cache/discovery-down.pt');y=base['y'];p=base['z'].argmax(1);pd=down['z'].argmax(1)
groups={'paired_shirt_rescue':(y==6)&(p==2)&(pd==6),'paired_pullover_harm':(y==2)&(p==2)&(pd==6),'correct_shirt':(y==6)&(p==6),'correct_pullover':(y==2)&(p==2)}
w=s['head.weight'].reshape(10,16,5,5)
for c,r,k in [(8,0,2),(0,0,3),(0,0,1),(11,0,3)]:
    entry={'margin_weight_6_minus_2':float(w[6,c,r,k]-w[2,c,r,k]),'output_weights':w[:,c,r,k].tolist(),'groups':{}}
    for name,mask in groups.items():
        old=base['b'][mask,c,r,k];new=down['b'][mask,c,r,k]
        entry['groups'][name]={'n':len(old),'original_mean':float(old.mean()),'down_mean':float(new.mean()),'original_q25_q50_q75_q95':torch.quantile(old,torch.tensor([.25,.5,.75,.95])).tolist()}
    report[f'{c}-{r}-{k}']=entry
write('response-tail06.json',report);print(json.dumps(report,indent=2),flush=True)
