from common import *
guard();split=load('input/split.pt');d=load('input/development-features.pt');bankids=split['derive'];bank=d['h'][bankids].cuda();banky=d['y'][bankids].cuda();mu=bank.mean(0)
# Fixed activation-space neighborhood reference, no optimized model parameters.
# It requires an external labeled memory and therefore is NOT a fixed-CNN edit.
bank=F.normalize(bank-mu,dim=1)
report={}
for name,ids in [('discovery',bankids[:4096]),('diagnose',split['diagnose'])]:
    hs=d['h'][ids];zs=d['z'][ids];ys=d['y'][ids];votes=[];counts=[];neighbors=[];similarities=[]
    for start in range(0,len(ids),256):
        guard();q=F.normalize(hs[start:start+256].cuda()-mu,dim=1);sim=q@bank.T
        # Exclude identical source IDs for the discovery queries in the bank.
        matches=ids[start:start+256,None].cuda()==bankids[None,:].cuda();sim[ matches ]=-torch.inf
        values,ii=sim.topk(5,dim=1);labels=banky[ii];vc=F.one_hot(labels,10).sum(1);n,p=vc.max(1)
        votes.append(p.cpu());counts.append(n.cpu());neighbors.append(bankids[ii.cpu()]);similarities.append(values.cpu())
    vote=torch.cat(votes);count=torch.cat(counts);nn=torch.cat(neighbors);sim=torch.cat(similarities)
    top=zs.topk(2,dim=1);gate=(count>=4)&((top.values[:,0]-top.values[:,1])<1)
    old=zs.argmax(1);prediction=torch.where(gate,vote,old);ok=prediction==ys;prev=old==ys
    r={'n':len(ids),'baseline_accuracy':float(prev.double().mean()*100),'conditional_accuracy':float(ok.double().mean()*100),'gain_pp':float((ok.double()-prev.double()).mean()*100),'rescues':int((~prev&ok).sum()),'regressions':int((prev&~ok).sum()),'gate_n':int(gate.sum()),'changed_predictions':int((prediction!=old).sum()),'raw_5nn_accuracy':float((vote==ys).double().mean()*100)}
    report[name]=r;torch.save({'ids':ids,'y':ys,'base_z':zs,'neighbor_ids':nn,'neighbor_similarity':sim,'vote':vote,'vote_count':count,'gate':gate,'prediction':prediction},'neighborhood08-'+name+'.pt');record('activation_memory_query',len(ids),__file__,{'bank':40000,'neighbors':5,'exclude_identical_source_id':True,'weight_submission':False});print(name,json.dumps(r),flush=True)
report['limitations']=['Uses a40k labeled activation memory at inference, not a fixed-architecture model.','Diagnostic queries are disjoint from the bank by source ID.','No final evaluation or practice data used.','No fitted regression, weight optimizer or automatic coefficient search.']
write('neighborhood-prototype08.json',report)
