from lab import *
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
check_open()
controls=read('diagnostics/i81-second-layer-shape-controls.json')
slopes={k:controls['patterns']['white']['center_responses'][k]-controls['patterns']['black']['center_responses'][k] for k in [6,12]}
report={'scope':'One fixed garment centerline contrast motivated by81: channel6 responds to vertical bright bars and channel12 to horizontal bars. Average rows1:4 at centercol2 minus half adjacentcols1/3, each divided by its synthetic uniform black-white response. This is not a learned fit or candidate score. Inspect pullover/coat and shirt/coat errors before any head edit. No spatial, ratio, threshold or channel search.','uniform_slopes':slopes,'datasets':{}}
for name,tag in [('practice','i59-centered-parity-practice'),('development','i59-centered-parity-development')]:
    a=cached(tag);b=a['b'];y=a['y'];pred=a['z'].argmax(1)
    contrasts={k:(b[:,k,1:4,2]-.5*(b[:,k,1:4,1]+b[:,k,1:4,3])).mean(1)/slopes[k] for k in [6,12]}
    shape=contrasts[6]-contrasts[12];groups={}
    for true,called in [(2,2),(2,4),(4,4),(4,2),(6,6),(6,4),(4,6)]:
        m=(y==true)&(pred==called);v=shape[m]
        groups[f'{LABELS[true]}_as_{LABELS[called]}']={'count':int(m.sum()),'shape_mean':float(v.mean()) if len(v) else None,'shape_quartiles':v.quantile(torch.tensor([.25,.5,.75])).tolist() if len(v) else [],'vertical_mean':float(contrasts[6][m].mean()) if len(v) else None,'horizontal_mean':float(contrasts[12][m].mean()) if len(v) else None}
    report['datasets'][name]=groups
    if name=='development':
        data=torch.load('development.pt',weights_only=True);fig,axes=plt.subplots(4,8,figsize=(13,8));samples=[]
        for row,(true,called) in enumerate([(2,4),(4,2),(6,4),(4,6)]):
            margin=a['z'][:,true]-a['z'][:,called];ix=torch.where((y==true)&(pred==called)&(margin.abs()<1))[0][:8]
            for col in range(8):
                ax=axes[row,col]
                if col>=len(ix):ax.axis('off');continue
                i=ix[col];sid=int(a['ids'][i]);ax.imshow(data['x'][sid,0],cmap='gray',vmin=0,vmax=1);ax.set_title(f'{sid} c{float(shape[i]):+.2f}\nm{float(margin[i]):+.2f}',fontsize=7);ax.set_xticks([]);ax.set_yticks([]);samples.append({'id':sid,'true':true,'predicted':called,'shape_contrast':float(shape[i]),'margin':float(margin[i])})
            axes[row,0].set_ylabel(LABELS[true]+'_as_'+LABELS[called],fontsize=7)
        fig.tight_layout();fig.savefig('diagnostics/i81b-centerline-errors.png',dpi=130);plt.close(fig);report['samples']=samples;report['montage_selection']='First8 canonical IDs in each error group with current absolute true-predicted margin<1; not sorted by the proposed contrast.'
write('diagnostics/i81b-centerline-shape.json',report);print('CENTERLINE_SHAPE',json.dumps(report['datasets']))
p=Path('analysis-ledger.json');rows=read(p) if p.exists() else [];rows.append({'name':'i81b-centerline-shape','source':__file__,'source_hash':sha(__file__),'inputs':{'practice_cache':sha('cache/i59-centered-parity-practice.pt'),'development_cache':sha('cache/i59-centered-parity-development.pt'),'development_images':sha('development.pt'),'shape_controls':sha('diagnostics/i81-second-layer-shape-controls.json')},'new_model_evaluations':0,'cached_score_operations':'Current labels/predictions define groups for a single fixed anatomical contrast. No edited class logits, accuracy, fitting or selection.'});write(p,rows)
r=read('research-state.json');r.update(updated_unix=time.time(),next='Inspect81b fixed vertical-minus-horizontal centerline contrast on hard pullover/coat and shirt/coat groups plus first-ID montage.81 shows6/12 strong nonbrightness shape selectivity, so abandon spare-channel brightness replacement. Only consider a head edit if anatomy separates both directions of actual errors. Current59 stays.');r['audits']['editor_data']='Local editor-data-audit.json validates only practice/development schema, ranges, labels, source-index disjointness and logged hashes,173 probes. No reserved or full-original access; source mapping itself not independently verified.';write('research-state.json',r)
