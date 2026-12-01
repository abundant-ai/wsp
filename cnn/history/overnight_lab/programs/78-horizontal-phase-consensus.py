from lab import *
it=Iteration(78,__file__)
def right_one(x):return F.pad(x[:,:,:,:-1],(1,0,0,0))
def left_one(x):return F.pad(x[:,:,:,1:],(0,1,0,0))
it.use_data('development.pt');dev=diag('i59-centered-parity-development');views={}
for name,fn in [('left',left_one),('right',right_one)]:views[name]=it.probe(tag='horizontal-'+name+'-development',ids=torch.arange(50000),transform=fn)
practice=diag('i59-centered-parity-practice');pleft=diag('i60-new-left-one');pright=diag('i60-new-right-one')
for a in [pleft,pright]:assert sha(a['checkpoint'])==sha(it.base) and torch.equal(a['ids'],practice['ids'])
ensemble_dev=(dev['z']+views['left']['z']+views['right']['z'])/3;mean_delta=(ensemble_dev-dev['z']).mean(0)
report={'scope':'Fixed equal consensus over natural/one-pixel-left/one-pixel-right logits, diagnostic only. Current59 parity model; horizontal investigation differs from earlier vertical/top-boundary studies12-15. Ensemble is not the permitted fixed architecture and cannot be selected. Unconditional development mean-logit correction predeclared to separate view variation from offsets. No view-weight/shift/strength sweep.','mean_logit_delta':mean_delta.tolist(),'datasets':{}}
for name,base,left,right in [('development',dev,views['left'],views['right']),('practice',practice,pleft,pright)]:
    raw={**base,'z':(base['z']+left['z']+right['z'])/3};centered={**base,'z':raw['z']-mean_delta};y=base['y'];old=base['z'].argmax(1);new=centered['z'].argmax(1);ok=old==y;newok=new==y
    entry={'natural_accuracy':metrics(base['z'],y)['accuracy'],'raw_consensus_accuracy':metrics(raw['z'],y)['accuracy'],'centered_consensus_accuracy':metrics(centered['z'],y)['accuracy'],'raw_paired':paired(base,raw),'centered_paired':paired(base,centered),'rescued_by_class':torch.bincount(y[~ok&newok],minlength=10).tolist(),'regressed_by_class':torch.bincount(y[ok&~newok],minlength=10).tolist(),'three_view_prediction_disagreement':int(((left['z'].argmax(1)!=old)|(right['z'].argmax(1)!=old)).sum()),'centered_logit_change_rms':float((centered['z']-base['z']).square().mean().sqrt())}
    if name=='practice':
        ix=split_ids('confirm');entry['confirmation_raw_accuracy']=metrics(raw['z'][ix],y[ix])['accuracy'];entry['confirmation_centered_accuracy']=metrics(centered['z'][ix],y[ix])['accuracy']
    report['datasets'][name]=entry
write('diagnostics/i78-horizontal-phase-consensus.json',report);print('HORIZONTAL_PHASE_CONSENSUS',json.dumps(report))
p=Path('analysis-ledger.json');rows=read(p) if p.exists() else [];rows.append({'name':'i78-horizontal-phase-consensus','source':__file__,'source_hash':sha(__file__),'inputs':{n:sha('diagnostics/'+n+'.pt') for n in ['i59-centered-parity-practice','i59-centered-parity-development','i60-new-left-one','i60-new-right-one','i78-horizontal-left-development','i78-horizontal-right-development']},'new_model_evaluations':0,'cached_score_operations':'One predeclared equal three-view diagnostic consensus, raw and with unconditional development mean correction. New transformed forwards separately ledger-logged. No deployable classifier, weight edit or selection.'});write(p,rows)
it.finish(it.base,'Current horizontal one-pixel phase consensus diagnosed with equal view weights and fixed unconditional mean restoration. No candidate or selection; any fixed-architecture approximation needs separate evidence.')
r=read('research-state.json');r.update(iteration=78,next_iteration=79,incumbent='iter-78.pt',incumbent_hash=sha('iter-78.pt'),updated_unix=time.time(),next='Inspect78 horizontal phase consensus. It is a diagnostic ensemble, not an eligible checkpoint. If no natural improvement, close this direction without smoothing/shift-weight sweeps. If useful, locate whether head interpolation can represent it versus earlier pooling phase before authoring any weight edit.77 original footwearblock remains afterremoval loses1confirmation/46development. Audit/cache refresh due through78.');write('research-state.json',r)
