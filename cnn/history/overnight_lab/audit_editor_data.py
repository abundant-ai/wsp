"""Audit backed-up editor data only; no original/author data and no model execution."""
import hashlib,json,pathlib,time
import torch
torch.set_num_threads(4)
root=pathlib.Path(__file__).resolve().parents[1];editor=root/'artifacts/overnight-run/editor';ledger=json.loads((editor/'ledger.json').read_text());data={};records={};errors=[]
def digest(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
 return h.hexdigest()
for name,n,per_class in [('practice.pt',4000,400),('development.pt',50000,5000)]:
 p=editor/name;d=torch.load(p,weights_only=True);data[name]=d;actual=digest(p);logged={r['data_hash'] for r in ledger if r['data_path']==name};ids=d['source_indices'];labels=d['y'];x=d['x'];counts=torch.bincount(labels,minlength=10)
 checks={'shape':list(x.shape)==[n,1,28,28],'x_dtype':x.dtype==torch.float32,'label_shape':list(labels.shape)==[n],'label_dtype':labels.dtype==torch.int64,'label_balance':torch.equal(counts,torch.full((10,),per_class)),'unique_source_indices':len(ids.unique())==n,'source_index_range':bool(((ids>=0)&(ids<60000)).all()),'finite_images':bool(torch.isfinite(x).all()),'unit_intensity_range':bool(((x>=0)&(x<=1)).all()),'matches_every_logged_data_hash':logged=={actual}}
 records[name]={'hash':actual,'n':n,'labels_per_class':counts.tolist(),'source_index_min':int(ids.min()),'source_index_max':int(ids.max()),'checks':checks}
 errors.extend({'dataset':name,'check':k} for k,v in checks.items() if not v)
p=data['practice.pt'];d=data['development.pt'];intersection=int(torch.isin(p['source_indices'],d['source_indices']).sum())
if intersection:errors.append({'check':'practice_development_source_overlap','count':intersection})
screen=torch.cat([torch.arange(400*c,400*c+100) for c in range(10)]);confirm=torch.cat([torch.arange(400*c+100,400*c+400) for c in range(10)]);split_checks={'practice_is_class_blocked':torch.equal(p['y'],torch.arange(10).repeat_interleave(400)),'screen_confirmation_source_disjoint':not bool(torch.isin(p['source_indices'][screen],p['source_indices'][confirm]).any()),'screen_class_balance':torch.equal(torch.bincount(p['y'][screen],minlength=10),torch.full((10,),100)),'confirmation_class_balance':torch.equal(torch.bincount(p['y'][confirm],minlength=10),torch.full((10,),300))}
errors.extend({'check':k} for k,v in split_checks.items() if not v)
report={'at_unix':time.time(),'source_hash':digest(pathlib.Path(__file__)),'ledger_hash':digest(editor/'ledger.json'),'ledger_probes':len(ledger),'scope':'Editor practice/development only. Validate declared original-source indices, tensor schema, balance, finite range, split disjointness and equality to every logged data hash. Does not read author/reserved/original-full datasets or independently verify the declared source-index mapping. No model execution.','datasets':records,'editor_source_intersection':intersection,'split_checks':split_checks,'errors':errors}
out=root/'overnight_lab/editor-data-audit.json';out.write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report))
if errors:raise RuntimeError('Editor data audit failed')
