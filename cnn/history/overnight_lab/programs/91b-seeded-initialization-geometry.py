from lab import *
import sys
from model import SmallCNN as EditorCNN
check_open()
root=Path.cwd().parents[2];sys.path.insert(0,str(root));from experiment import SmallCNN as PreparationCNN
with torch.random.fork_rng(devices=[0]):
    torch.manual_seed(505);seed_state={k:v.detach().cpu().clone() for k,v in EditorCNN().state_dict().items()}
    torch.manual_seed(505);preparation_state={k:v.detach().cpu().clone() for k,v in PreparationCNN().state_dict().items()}
assert seed_state.keys()==preparation_state.keys() and all(torch.equal(seed_state[k],preparation_state[k]) for k in seed_state)
compact=Path('diagnostics/replay-inputs/i91b-seed505-state.pt');assert not compact.exists();torch.save({'seed_state':seed_state},compact)
binding={'artifact_hash':sha(compact),'source_hash':sha(__file__),'seed':505,'torch_version':torch.__version__,'editor_model_source_hash':sha('model.py'),'preparation_model_source_hash':sha(root/'experiment.py'),'preparation_driver_source_hash':sha(root/'overnight_lab/prepare.py'),'scope':'Publicseed505 and exposed standardCNN constructor reconstructed without training or forwardscoring. Editor/preparation constructors yield bitidentical tensors on thisruntime. The historical epoch0 state was not separately archived, so this is reproducible construction from the declared seed/code, not comparison against a withheld epoch0 artifact. No author/later checkpoint read.'};write(str(compact)+'.json',binding)
initial=state('initial.pt');report={'scope':binding['scope'],'torch_version':torch.__version__,'constructor_match':True,'seed_artifact_hash':sha(compact),'layers':{}}
for k,v in initial.items():
    start=seed_state[k];delta=v-start;report['layers'][k]={'seed_norm':float(start.norm()),'epoch3_norm':float(v.norm()),'displacement_norm':float(delta.norm()),'displacement_to_epoch3_norm_ratio':float(delta.norm()/v.norm()),'displacement_epoch3_cosine':float((delta.flatten()@v.flatten())/(delta.norm()*v.norm())),'min_doubled_displacement_value':float((v+delta).min()),'max_doubled_displacement_value':float((v+delta).max())}
write('diagnostics/i91b-seeded-initialization-geometry.json',report);print('SEEDED_INITIALIZATION_GEOMETRY',json.dumps(report))
p=Path('analysis-ledger.json');rows=read(p);rows.append({'name':'i91b-seeded-initialization-geometry','source':__file__,'source_hash':sha(__file__),'inputs':{'starting_checkpoint':sha('initial.pt'),'reconstructed_seed_state':sha(compact),'editor_model_source':sha('model.py')},'new_model_evaluations':0,'cached_score_operations':'Parameter geometry and exact constructor-state comparison only. No model forward, training, label-conditioned coefficient, later-checkpoint read or candidate score.'});write(p,rows)
r=read('research-state.json');r.update(updated_unix=time.time(),next='Inspect91b reproducible publicseed505 randominitialization versus suppliedepoch3 parameterdisplacement. Possibleone fixed factor2 extrapolation ofthisdisplacement, withselectedhandfeature/parity reapplication andunconditionalmeanlogitrestoration, no factor/layer/seed sweep. Reconstructedstate isnot anauthorcheckpoint andnoinference/training wasrun.91a foundzeroexactduplicateimages among54000editorrows; noidenticalinputlabelconflicts. Current84 through91.')
write('research-state.json',r)
