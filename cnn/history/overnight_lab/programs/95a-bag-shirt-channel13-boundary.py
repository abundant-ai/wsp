from lab import *
check_open()
s=state('iter-95.pt');h=s['head.weight'].view(10,16,5,5);w=h[8,13]-h[6,13];mu=cached('i84-centered-forefoot-development')['b'][:,13].mean(0)
report={'scope':'One channel grounded in89c existing bag-minus-shirt attribution:13 mean+.727 onfalse-bag shirts versus+.196 onmissedbags.81 controls show broadfallingedge/upperleftcorner selectivity, notuniquebagidentity. Inspect fixedmargin<1 cohorts and exactexisting centeredchannel13 contribution before anypairwise ablation. Allchosen cohorts include actualprediction and nearestcompetitor where applicable; no alternatechannels, locations, fittedcoefficients or editedscores. Attributionisnotcausalproof.','datasets':{}}
inputs={'current_checkpoint':sha('iter-95.pt'),'shape_controls':sha('diagnostics/i81-second-layer-shape-controls.json'),'prior_attribution':sha('diagnostics/i89c-bag-shirt-margin-atlas.json')}
for name in ['practice','development']:
    a=cached('i84-centered-forefoot-'+name);z=a['z'];y=a['y'];pred=z.argmax(1);order=z.argsort(dim=1,descending=True,stable=True);runner=order[:,1];margin=z[:,8]-z[:,6];v=((a['b'][:,13]-mu)*w).sum((1,2));groups={}
    masks={'near_correct_bag':(y==8)&(pred==8)&(runner==6)&(margin<1),'near_false_bag_shirt':(y==6)&(pred==8)&(margin<1),'near_missed_bag_as_shirt':(y==8)&(pred==6)&(margin>-1),'near_correct_shirt':(y==6)&(pred==6)&(runner==8)&(margin>-1),'all_bag_as_shirt':(y==8)&(pred==6),'all_shirt_as_bag':(y==6)&(pred==8)}
    for label,m in masks.items():
        vv=v[m];groups[label]={'count':int(m.sum()),'mean_margin':float(margin[m].mean()) if len(vv) else None,'mean_channel_margin':float(vv.mean()) if len(vv) else None,'positive_contribution_count':int((vv>0).sum()),'contribution_quartiles':vv.quantile(torch.tensor([.25,.5,.75])).tolist() if len(vv) else [],'first8_ids':a['ids'][m][:8].tolist(),'first8_margins':margin[m][:8].tolist(),'first8_contributions':vv[:8].tolist()}
    report['datasets'][name]=groups;inputs[name+'_current_cache']=sha('cache/i84-centered-forefoot-'+name+'.pt')
write('diagnostics/i95a-bag-shirt-channel13-boundary.json',report);print('BAG_SHIRT_CHANNEL13_BOUNDARY',json.dumps(report))
p=Path('analysis-ledger.json');rows=read(p);rows.append({'name':'i95a-bag-shirt-channel13-boundary','source':__file__,'source_hash':sha(__file__),'inputs':inputs,'new_model_evaluations':0,'cached_score_operations':'Existingchannel13 contrast in fixednearboundarycohorts only; no counterfactualclassifier logits orfitting.'});write(p,rows)
r=read('research-state.json');r.update(updated_unix=time.time(),next='Inspect95a nearcorrectbags/shirts versusreciprocalerrors before anychannel13 pairwiseablation. No channel/location sweep.95 confirmedpostbiassequence adds21development underbothnatural/4bit, only+1practiceclean and0fourbit; adaptiveeditorresultsnotwithheldfeatureproof. Current84 through95; nextmodel96.')
write('research-state.json',r)
