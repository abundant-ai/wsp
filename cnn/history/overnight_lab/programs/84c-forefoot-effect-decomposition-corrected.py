from lab import *
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
check_open()
mean_forefoot=torch.load('diagnostics/replay-inputs/i84-mean-forefoot.pt',weights_only=True)['mean_forefoot'];report={'scope':'Corrected numerical check after immutable84a/84b, no repeated forwards. Exact decomposition of the already-selected84 head edit, with all paired changes preserved. No proposed scores, fitting, new model execution or reselection. Inspect regressions before proposing any distinct feature mechanism.','datasets':{}}
for name in ['practice','development']:
    old=cached('i59-centered-parity-'+name);new=cached('i84-centered-forefoot-'+name);assert torch.equal(old['ids'],new['ids']);assert torch.equal(old['a'],new['a']) and torch.equal(old['b'],new['b'])
    cue=new['b'][:,4,2:4,1:3].mean((1,2));expected=2*(cue-mean_forefoot);actual=new['z'][:,5]-old['z'][:,5];others=[0,1,2,3,4,6,7,8,9]
    error=float((actual-expected).abs().max());other_error=float((new['z'][:,others]-old['z'][:,others]).abs().max())
    #84a's2e-6 absolute tolerance was too tight for differences of400-term
    #float32 dot products near magnitude16. Preserve its source/traceback and84b
    #measurement. Use the standard gamma_n absolute accumulation bound instead.
    hs_old=state(old['checkpoint']);hs_new=state(new['checkpoint']);u=torch.finfo(torch.float32).eps/2;gamma401=401*u/(1-401*u)
    magnitude=old['b'].double().flatten(1)@(hs_old['head.weight'][5].double().abs()+hs_new['head.weight'][5].double().abs())
    magnitude+=hs_old['head.bias'][5].double().abs()+hs_new['head.bias'][5].double().abs()
    bias_representation_error=(hs_new['head.bias'][5].double()-hs_old['head.bias'][5].double()+2*mean_forefoot.double()).abs()
    roundoff_bound=gamma401*magnitude+8*u*(1+actual.double().abs()+expected.double().abs())+bias_representation_error
    assert ((actual.double()-expected.double()).abs()<=roundoff_bound).all() and other_error==0

    y=new['y'];op=old['z'].argmax(1);np=new['z'].argmax(1);rescued=(op!=y)&(np==y);regressed=(op==y)&(np!=y);changed=op!=np;groups={}
    for label,m in [('rescued_sandal',rescued&(y==5)),('rescued_other',rescued&(y!=5)),('regressed_sandal',regressed&(y==5)),('regressed_other',regressed&(y!=5))]:
        v=cue[m];groups[label]={'count':int(m.sum()),'cue_mean':float(v.mean()) if len(v) else None,'mean_logit_change':float(actual[m].mean()) if len(v) else None,'ids':new['ids'][m].tolist()}
    changes=[{'id':int(new['ids'][i]),'truth':int(y[i]),'before':int(op[i]),'after':int(np[i]),'cue':float(cue[i]),'sandal_logit_change':float(actual[i]),'old_true_margin':float(old['z'][i,y[i]]-old['z'][i].max()),'new_true_margin':float(new['z'][i,y[i]]-new['z'][i].max())} for i in torch.where(changed)[0]]
    r={'paired':paired(old,new),'head_formula_max_error':error,'float32_accumulation_bound_max':float(roundoff_bound.max()),'max_error_to_bound_ratio':float(((actual.double()-expected.double()).abs()/roundoff_bound).max()),'numeric_correction':'Original84a absolute2e-6 tolerance failed;84b documented3.43e-6 practice/4.05e-6 development. Corrected check uses gamma401 magnitude bound for two existing400-term dot products plus scalar arithmetic and bias representation. No repeated model forwards.','other_class_max_error':other_error,'features_bitexact_unchanged':True,'groups':groups,'changes':changes};report['datasets'][name]=r
    data=torch.load(name+'.pt',weights_only=True);fig,axes=plt.subplots(2,10,figsize=(15,5));samples=[]
    for row,(label,m) in enumerate([('rescued',rescued),('regressed',regressed)]):
        ids=torch.where(m)[0][:10]
        for col in range(10):
            ax=axes[row,col]
            if col>=len(ids):ax.axis('off');continue
            i=ids[col];sid=int(new['ids'][i]);ax.imshow(data['x'][sid,0],cmap='gray',vmin=0,vmax=1);ax.set_title(f'{sid} {LABELS[int(y[i])]}\n{LABELS[int(op[i])]}->{LABELS[int(np[i])]}\nP{float(cue[i]):.3f} d{float(actual[i]):+.3f}',fontsize=7);ax.set_xticks([]);ax.set_yticks([]);samples.append(sid)
        axes[row,0].set_ylabel(label)
    fig.tight_layout();fig.savefig('diagnostics/i84c-forefoot-changes-'+name+'.png',dpi=130);plt.close(fig);r['montage_ids']=samples;r['montage_selection']='First10 canonical IDs per paired outcome, no feature or margin ranking.'
write('diagnostics/i84c-forefoot-effect-decomposition.json',report);print('FOREFOOT_EFFECT',json.dumps({n:{k:v for k,v in r.items() if k not in ['changes','montage_ids','montage_selection']} for n,r in report['datasets'].items()}))
p=Path('analysis-ledger.json');rows=read(p) if p.exists() else [];rows.append({'name':'i84c-forefoot-effect-decomposition-corrected','source':__file__,'source_hash':sha(__file__),'inputs':{**{name:sha('cache/'+name+'.pt') for name in ['i59-centered-parity-practice','i59-centered-parity-development','i84-centered-forefoot-practice','i84-centered-forefoot-development']},'mean_forefoot':sha('diagnostics/replay-inputs/i84-mean-forefoot.pt'),'practice_images':sha('practice.pt'),'development_images':sha('development.pt')},'new_model_evaluations':0,'cached_score_operations':'Exact check of already-selected84 logit delta and preserved activation tensors; paired cohorts and first-ID images only.'});write(p,rows)
r=read('research-state.json');r.update(updated_unix=time.time(),next='Inspect84c exact head-effect decomposition and paired image montage. Current84 selected,66formulas passlocal+remote. No gain/location/offset tuning. If regressions show plain boundary or texture response rather than enclosed openings, a distinct geometric feature diagnosis may be useful; do not infer this from aggregate counts alone. Finish fresh84 audit/cache verification and refresh paired uncertainty.');write('research-state.json',r)
