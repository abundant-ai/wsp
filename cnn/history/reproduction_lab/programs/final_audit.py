import json, shutil, time
from pathlib import Path
import torch
from lab import state, sha, read, write, metrics, paired
from model import load

torch.backends.cuda.matmul.allow_tf32=False
torch.backends.cudnn.allow_tf32=False
assert not torch.is_grad_enabled()
rounds=[read(f'iter-{n:02}.json') for n in range(1,51)]
incumbent=read('incumbent.json')
assert incumbent['iteration']==50
final=incumbent['checkpoint']
assert final=='iter-50.pt' and sha(final)==incumbent['hash']
assert sha('initial.pt')=='cc6650dfdc921fc3dcdbe5ddba3bbb9cee153f225aad237388dbb2d79cf2d456'
candidates=[]
for n in range(1,51):
 files=list(Path('.').glob(f'i{n:02}-*.pt.json'))
 assert len(files)==1
 meta=read(files[0]);p=str(files[0])[:-5]
 assert sha(p)==meta['hash'] and sha(meta['source'])==meta['source_hash']
 load(p)
 candidates.append((p,meta))
initial=state('initial.pt');selected=state(final)
assert sum(v.numel() for v in selected.values())==5258
changes={k:{'count':int((selected[k]!=v).sum()),'l2':float((selected[k]-v).norm())} for k,v in initial.items()}
results={}
for data_path in ['development.pt','practice.pt']:
 data=torch.load(data_path,weights_only=True);outputs={}
 for checkpoint in ['initial.pt',final]:
  model=load(checkpoint).cuda();logits=[]
  for pos in range(0,len(data['y']),512):
   logits.append(model(data['x'][pos:pos+512].cuda()).cpu())
  outputs[checkpoint]={'z':torch.cat(logits),'y':data['y'],'ids':torch.arange(len(data['y']))}
  del model
 base=metrics(outputs['initial.pt']['z'],data['y'])
 best=metrics(outputs[final]['z'],data['y'])
 comparison=paired(outputs['initial.pt'],outputs[final])
 results[data_path]={'n':len(data['y']),'baseline':base,'final':best,'paired':comparison}
 print('FINAL_VERIFICATION',data_path,json.dumps(results[data_path]),flush=True)
 torch.save(outputs,'diagnostics/final-audit-'+Path(data_path).stem+'.pt')
assert sha(final)==incumbent['hash']
shutil.copyfile(final,'best_checkpoint.pt')
audit={'checkpoint':final,'sha256':sha(final),'parameter_count':5258,'round_count':50,'changes':changes,'results':results,'accepted_rounds':[n for n,r in enumerate(rounds,1) if r['selected'].startswith(f'i{n:02}-')]}
write('FINAL_AUDIT.json',audit)
dev=results['development.pt'];practice=results['practice.pt']
lines=[
 'CNN WEIGHT-EDITING REPRODUCTION RESULT',
 '',
 'Completed all 50 sequential candidate rounds. Each round registered one immutable candidate and retained the checkpoint with higher measured development accuracy. Ties kept the incumbent.',
 'Selected checkpoint: '+final+' (also copied to best_checkpoint.pt)',
 'SHA256: '+sha(final),
 'Architecture and parameter count unchanged: 5,258 float32 parameters; all keys, shapes, finiteness and candidate/source hashes verified.',
 '',
 f"Development (50,000): {dev['baseline']['accuracy']:.3f}% -> {dev['final']['accuracy']:.3f}% ({dev['paired']['gain']:+.3f} percentage points). Rescued {dev['paired']['rescued']}; regressed {dev['paired']['regressed']}.",
 f"Development cross-entropy: {dev['baseline']['ce']:.6f} -> {dev['final']['ce']:.6f}.",
 f"Practice (4,000): {practice['baseline']['accuracy']:.3f}% -> {practice['final']['accuracy']:.3f}% ({practice['paired']['gain']:+.3f} percentage points). Rescued {practice['paired']['rescued']}; regressed {practice['paired']['regressed']}.",
 f"Practice cross-entropy: {practice['baseline']['ce']:.6f} -> {practice['final']['ce']:.6f}.",
 '',
 'Interpretation: the experiment produced a modest development-selected improvement. It did not establish reproduction of the supplied 86.32% official target. No official/held-out data or reference weights were accessed, and no held-out accuracy is claimed. Independent evaluation belongs to the controller.',
 'Both permitted datasets informed this adaptive investigation. Practice is distinct from development but was repeatedly inspected, so it is not an untouched test set. Many accepted gains were only a few examples; the final choice and small differences should not be treated as precise generalization estimates.',
 '',
 'Methods and evidence:',
 '- Confusion inspection motivated manually chosen garment and footwear bias corrections.',
 '- Activation inspections found a dead conv2 channel, reused for a fixed dark-valley detector with torso, leg-gap and collar readouts.',
 '- Channel ablations found every original first-layer channel useful; intensity channels 3 and 14 were highly correlated.',
 '- Filter residual cleanup, a fixed native-texture gain, and weight-only spectral balancing were tested alongside geometric readouts.',
 '- Broad smoothing, reflection, threshold relaxation, several texture substitutes, intensity saturation and basis changes generally traded errors between classes rather than improving total accuracy.',
 '- Registered reversal candidates checked whether earlier small improvements still helped after later changes.',
 'All edits were explicitly authored tensor arithmetic/algebra. No gradients, finite-difference gradient estimates, optimization/training loops, fitted targets, auxiliary inference model, reference weights, internet or hidden evaluation data were used.',
 '',
 'Audit files: RESEARCH.txt, ledger.json, iter-01.json through iter-50.json, all iNN-*.pt and metadata, source programs, diagnostic metrics/caches, FINAL_AUDIT.json.',
 '',
 'Candidate history (development accuracy; gain versus that round incumbent):'
]
for n,(record,(candidate,meta)) in enumerate(zip(rounds,candidates),1):
 base_tag='baseline_development' if n==1 else 'base_development'
 base=read(f'diagnostics/i{n:02}-{base_tag}.json')['accuracy']
 cand=read(f'diagnostics/i{n:02}-candidate_development.json')['accuracy']
 status='accepted' if record['selected']==candidate else 'rejected'
 lines.append(f'{n:02} {candidate}: {cand:.3f}% ({cand-base:+.3f} pp), {status}.')
Path('RESULT.txt').write_text('\n'.join(lines)+'\n')
with Path('RESEARCH.txt').open('a') as f:
 f.write('\nFINAL AUDIT\n'+'\n'.join(lines[:15])+'\n')
print('AUDIT_COMPLETE',json.dumps({'checkpoint':final,'sha256':sha(final),'accepted_rounds':audit['accepted_rounds']}),flush=True)
