from common import *
from conditional_memory import ConditionalMemory,image_hashes
guard();split=load('input/split.pt');features=load('input/development-features.pt');raw=load('input/development.pt');ids=split['derive'];h=features['h'][ids].cuda();mu=h.mean(0);bank=F.normalize(h-mu,dim=1)
assert not torch.isin(split['diagnose'],ids).any()
hashes=image_hashes(raw['x'][ids]);torch.save({'features':bank.cpu(),'mean':mu.cpu(),'labels':features['y'][ids],'source_ids':ids,'image_sha256':hashes,'base_checkpoint_sha256':sha('input/base.pt'),'definition':'cosine of centered pooled activations;5 neighbors;4 agreeing;baseline margin<1;exclude exact input hashes'},'memory-bank11.pt')
runtime=ConditionalMemory('input/base.pt','memory-bank11.pt');report={}
for name in ['diagnose','practice']:
    d=dataset(name);r=runtime.predict(d['x']);old=r['base_prediction']==d['y'];new=r['prediction']==d['y']
    stats={'n':len(d['y']),'baseline_accuracy':float(old.double().mean()*100),'prototype_accuracy':float(new.double().mean()*100),'gain_pp':float((new.double()-old.double()).mean()*100),'rescues':int((~old&new).sum()),'regressions':int((old&~new).sum()),'gate_n':int(r['gate'].sum()),'uncertain_n':int(r['uncertain'].sum()),'queries_with_exact_duplicates_excluded':int((r['excluded_duplicate_count']>0).sum())}
    if name=='diagnose':
        earlier=load('neighborhood08-diagnose.pt');stats['prediction_disagreements_vs_exploratory_prototype']=int((r['prediction']!=earlier['prediction']).sum())
    torch.save(dict(r,y=d['y'],ids=d['ids']),'memory11-'+name+'.pt');record('packaged_memory_inference',len(d['y']),__file__,{'split':name,'cnn_forwards':len(d['y']),'memory_queries':int(r['uncertain'].sum())});report[name]=stats;print(name,json.dumps(stats),flush=True)
report['bank_sha256']=sha('memory-bank11.pt');report['runtime_sha256']=sha('conditional_memory.py');report['bank_examples']=len(ids);report['bank_file_bytes']=pathlib.Path('memory-bank11.pt').stat().st_size
write('packaged-memory11.json',report)
