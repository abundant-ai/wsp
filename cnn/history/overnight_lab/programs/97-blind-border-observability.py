from lab import *
from collections import defaultdict,Counter
it=Iteration(97,__file__)
# RF starts0, jump1, width1. Conv3,pool2,conv3,pool2 with validpadding.
jump=1;width=1;size=28;geometry=[]
for kind,kernel,stride in [('conv1',3,1),('pool1',2,2),('conv2',3,1),('pool2',2,2)]:
    width+=(kernel-1)*jump;jump*=stride;size=(size-kernel)//stride+1;geometry.append({'layer':kind,'size':size,'receptive_width':width,'jump':jump})
assert size==5 and width==10 and jump==4 and (size-1)*jump+width==26
report={'scope':'Weights-independent support ofvalidconv3/pool2/conv3/pool2: final5x5 cells have10x10RF andstride4, unioninput0..25. Probe currentmodel withlasttwo rows/columns replacedbywhite, usingfullforwards ratherthancachedA. Inspectexact26x26 pixelcollisiongroups andblindborderintensitymass oneditor data only. Thiscanboundidenticalvisibleinput conflicts, notlabelambiguity orBayeserror fornonidenticalimages. No weightedit, crop/preprocessing change ineligible model, fitting orselection.','geometry':geometry,'datasets':{}}
groups=defaultdict(list);datasets={};inputs={'checkpoint':sha(it.base)}
def white_blind_border(x):
    y=x.clone();y[:,:,26:,:]=1.;y[:,:,:,26:]=1.;return y
for name,n in [('practice',4000),('development',50000)]:
    it.use_data(name+'.pt');d=it.data;datasets[name]=d;ref=diag('i84-centered-forefoot-'+name);out=it.probe(tag='white-blind-border-'+name,ids=torch.arange(n),transform=white_blind_border);assert torch.equal(out['z'],ref['z'])
    x=d['x'];total=x.sum((1,2,3));visible=x[:,:,:26,:26].sum((1,2,3));fraction=(total-visible)/total.clamp_min(1e-6);correct=ref['z'].argmax(1)==d['y'];byclass={}
    for c in range(10):
        per={}
        for label,m in [('correct',(d['y']==c)&correct),('wrong',(d['y']==c)&~correct)]:
            v=fraction[m];per[label]={'count':int(m.sum()),'mean_blind_mass_fraction':float(v.mean()) if len(v) else None,'quartiles':v.quantile(torch.tensor([.25,.5,.75])).tolist() if len(v) else []}
        byclass[LABELS[c]]=per
    for i in range(n):
        key=hashlib.sha256(x[i,:,:26,:26].contiguous().numpy().tobytes()).hexdigest();groups[key].append({'dataset':name,'id':i,'truth':int(d['y'][i])})
    report['datasets'][name]={'logits_bitexact_under_white_blind_border':True,'mean_blind_mass_fraction':float(fraction.mean()),'max_blind_mass_fraction':float(fraction.max()),'classes':byclass};inputs[name+'_images']=sha(name+'.pt');inputs[name+'_current_logits']=sha('diagnostics/i84-centered-forefoot-'+name+'.pt');print('BLIND_BORDER',name,json.dumps({'logits_bitexact':True,'mean_mass_fraction':float(fraction.mean()),'max_mass_fraction':float(fraction.max())}))
repeated=[];conflicts=[];minimum_errors=0
for key,entries in groups.items():
    if len(entries)<2:continue
    first=entries[0];visible=datasets[first['dataset']]['x'][first['id'],:,:26,:26];assert all(torch.equal(visible,datasets[e['dataset']]['x'][e['id'],:,:26,:26]) for e in entries);counts=Counter(e['truth'] for e in entries);minimum=len(entries)-max(counts.values());minimum_errors+=minimum;item={'visible_image_hash':key,'label_counts':dict(counts),'minimum_errors':minimum,'entries':entries};repeated.append(item)
    if len(counts)>1:conflicts.append(item)
report['exact_visible_collisions']={'combined_n':54000,'repeated_groups':len(repeated),'conflicting_groups':len(conflicts),'minimum_errors_from_identical_visible_inputs':minimum_errors,'finite_sample_visible_input_accuracy_ceiling_pct':100*(54000-minimum_errors)/54000,'conflict_records':conflicts};write('diagnostics/i97-blind-border-observability.json',report);print('VISIBLE_COLLISIONS',json.dumps(report['exact_visible_collisions']))
p=Path('analysis-ledger.json');rows=read(p);rows.append({'name':'i97-blind-border-observability','source':__file__,'source_hash':sha(__file__),'inputs':inputs,'new_model_evaluations':'Two loggedfull currentmodel forwardprobes replacingonlyarchitecturallyblindborder withwhite; noextra execution.','cached_score_operations':'Exactvisiblecrop pixelidentity andlabelconflict counts, borderintensityfractionstats, existingoutput equality. No fittedclassifier orselection.'});write(p,rows)
it.finish(it.base,'Structuralblindborder invariant verifiedbitexact on54000editorimages; exactvisible-input collisions andmass summarized. No weights orpreprocessing changed forsubmission, no selection.')
r=read('research-state.json');r.update(iteration=97,next_iteration=98,incumbent='iter-97.pt',incumbent_hash=sha('iter-97.pt'),updated_unix=time.time(),next='Inspect97 structuralblindborder evidence withoutclaimingothererrorsirreducible.96 showedtexture5-to-B13 pathalreadyreduces false-bagshirt evidence (nearfalse-.0312vsnearcorrectbag-.0222), so no routeablation/amplification. Current84 remains; auditsneed95-97probes and95a/96/97analysisrows, no newcachefiles. Continueuntil20:27:31UTC, watchdogsolefinalizer.')
write('research-state.json',r)
