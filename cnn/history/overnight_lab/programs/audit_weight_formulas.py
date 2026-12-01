"""Portable, read-only weight-formula replay. Also valid after editing freezes.

Only saved editor checkpoints and source are read. Model forwards and candidate
writes are never performed. Small derived inputs are preserved outside caches.
"""
import ast,traceback
from lab import *

extra_dir=Path('diagnostics/replay-inputs');extra_dir.mkdir(exist_ok=True)
mean_path=extra_dir/'i13-mean-b.pt';mean_meta=extra_dir/'i13-mean-b.json'
if Path('i13-vertical-readout-smoothing.pt.json').exists():
    source_meta=read('i13-vertical-readout-smoothing.pt.json')
    if not mean_path.exists():
        mean_b=cached('i02-development-baseline')['b'].mean(0)
        torch.save({'mean_b':mean_b},mean_path)
        write(mean_meta,{'artifact_hash':sha(mean_path),'source_hash':source_meta['source_hash'],'candidate':'i13-vertical-readout-smoothing.pt','derivation':'Exact CPU mean(0) of saved initial development b activations; same operation as the original candidate source.','original_cache_hash':sha('cache/i02-development-baseline.pt')})
    binding=read(mean_meta)
    if binding['artifact_hash']!=sha(mean_path) or binding['source_hash']!=source_meta['source_hash']:raise ValueError('Derived-input binding mismatch')

records=[];errors=[]
for meta_path in sorted(Path('.').glob('i*.pt.json')):
    try:
        meta=read(meta_path);checkpoint=Path(str(meta_path)[:-5]);source=Path(Path(meta['source']).name)
        if sha(source)!=meta['source_hash'] or sha(meta['base'])!=meta['base_hash'] or sha(checkpoint)!=meta['hash']:raise ValueError('Source/base/candidate hash mismatch')
        name=checkpoint.stem.split('-',1)[1];tree=ast.parse(source.read_text())
        calls=[n for n in ast.walk(tree) if isinstance(n,ast.Call) and isinstance(n.func,ast.Attribute) and n.func.attr=='edit' and len(n.args)>=2 and isinstance(n.args[0],ast.Constant) and n.args[0].value==name]
        if len(calls)!=1 or not isinstance(calls[0].args[1],ast.Name):raise ValueError('Formula call needs explicit audit support')
        fn_name=calls[0].args[1].id
        nodes=[n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name==fn_name]
        if len(nodes)!=1:raise ValueError('Formula definition not unique')
        namespace={'torch':torch,'F':F,'math':math}
        inputs={}
        if checkpoint.name=='i13-vertical-readout-smoothing.pt':
            namespace.update(torch.load(mean_path,weights_only=True));inputs[str(mean_path)]=sha(mean_path)
        if checkpoint.name=='i34-restricted-horizontal-symmetry.pt':
            derived=Path('diagnostics/replay-inputs/i34-mean-b.pt');binding=read(str(derived)+'.json')
            if binding['artifact_hash']!=sha(derived) or binding['source_hash']!=meta['source_hash']:raise ValueError('i34 derived-input binding mismatch')
            namespace.update(torch.load(derived,weights_only=True));inputs[str(derived)]=sha(derived)
        if checkpoint.name=='i37-mean-centered-brightness-consolidation.pt':
            derived=Path('diagnostics/replay-inputs/i37-mean-a.pt');binding=read(str(derived)+'.json')
            if binding['artifact_hash']!=sha(derived) or binding['source_hash']!=meta['source_hash']:raise ValueError('i37 derived-input binding mismatch')
            namespace.update(torch.load(derived,weights_only=True));inputs[str(derived)]=sha(derived)
        if checkpoint.name=='i48-second-brightness-consolidation.pt':
            derived=Path('diagnostics/replay-inputs/i48-mean-b.pt');binding=read(str(derived)+'.json')
            if binding['artifact_hash']!=sha(derived) or binding['source_hash']!=meta['source_hash']:raise ValueError('i48 derived-input binding mismatch')
            namespace.update(torch.load(derived,weights_only=True));inputs[str(derived)]=sha(derived)
        if checkpoint.name=='i49-balanced-brightness-consolidation.pt':
            derived=Path('diagnostics/replay-inputs/i49-merge-inputs.pt');binding=read(str(derived)+'.json')
            if binding['artifact_hash']!=sha(derived) or binding['source_hash']!=meta['source_hash']:raise ValueError('i49 derived-input binding mismatch')
            namespace.update(torch.load(derived,weights_only=True));inputs[str(derived)]=sha(derived)
        if checkpoint.name=='i53-phase-aware-brightness-consolidation.pt':
            derived=Path('diagnostics/replay-inputs/i53-mean-a.pt');binding=read(str(derived)+'.json')
            if binding['artifact_hash']!=sha(derived) or binding['source_hash']!=meta['source_hash']:raise ValueError('i53 derived-input binding mismatch')
            namespace.update(torch.load(derived,weights_only=True));inputs[str(derived)]=sha(derived)
        if checkpoint.name=='i55-mean-preserving-texture-disconnection.pt':
            derived=Path('diagnostics/replay-inputs/i55-mean-a.pt');binding=read(str(derived)+'.json')
            if binding['artifact_hash']!=sha(derived) or binding['source_hash']!=meta['source_hash']:raise ValueError('i55 derived-input binding mismatch')
            namespace.update(torch.load(derived,weights_only=True));inputs[str(derived)]=sha(derived)
        if checkpoint.name=='i59-mean-preserving-diagonal-parity.pt':
            derived=Path('diagnostics/replay-inputs/i59-mean-logit-delta.pt');binding=read(str(derived)+'.json')
            if binding['artifact_hash']!=sha(derived) or binding['source_hash']!=meta['source_hash']:raise ValueError('i59 derived-input binding mismatch')
            namespace.update(torch.load(derived,weights_only=True));inputs[str(derived)]=sha(derived)
        if checkpoint.name=='i63-mean-preserving-homogeneous-diagonal-gap.pt':
            derived=Path('diagnostics/replay-inputs/i63-mean-logit-delta.pt');binding=read(str(derived)+'.json')
            if binding['artifact_hash']!=sha(derived) or binding['source_hash']!=meta['source_hash']:raise ValueError('i63 derived-input binding mismatch')
            namespace.update(torch.load(derived,weights_only=True));inputs[str(derived)]=sha(derived)
        if checkpoint.name=='i68-mean-preserving-reflection-paired-edges.pt':
            derived=Path('diagnostics/replay-inputs/i68-mean-logit-delta.pt');binding=read(str(derived)+'.json')
            if binding['artifact_hash']!=sha(derived) or binding['source_hash']!=meta['source_hash']:raise ValueError('i68 derived-input binding mismatch')
            namespace.update(torch.load(derived,weights_only=True));inputs[str(derived)]=sha(derived)
        if checkpoint.name=='i70-mean-preserving-moment-paired-edges.pt':
            derived=Path('diagnostics/replay-inputs/i70-mean-logit-delta.pt');binding=read(str(derived)+'.json')
            if binding['artifact_hash']!=sha(derived) or binding['source_hash']!=meta['source_hash']:raise ValueError('i70 derived-input binding mismatch')
            namespace.update(torch.load(derived,weights_only=True));inputs[str(derived)]=sha(derived)
        if checkpoint.name=='i71-centered-coat-waist-hem-contrast.pt':
            derived=Path('diagnostics/replay-inputs/i71-mean-flare.pt');binding=read(str(derived)+'.json')
            if binding['artifact_hash']!=sha(derived) or binding['source_hash']!=meta['source_hash']:raise ValueError('i71 derived-input binding mismatch')
            namespace.update(torch.load(derived,weights_only=True));inputs[str(derived)]=sha(derived)
        if checkpoint.name=='i73-mean-preserving-relative-neck.pt':
            derived=Path('diagnostics/replay-inputs/i73-mean-logit-delta.pt');binding=read(str(derived)+'.json')
            if binding['artifact_hash']!=sha(derived) or binding['source_hash']!=meta['source_hash']:raise ValueError('i73 derived-input binding mismatch')
            namespace.update(torch.load(derived,weights_only=True));inputs[str(derived)]=sha(derived)
        if checkpoint.name=='i80-mean-preserving-zero-dc-diagonal-detail.pt':
            derived=Path('diagnostics/replay-inputs/i80-mean-logit-delta.pt');binding=read(str(derived)+'.json')
            if binding['artifact_hash']!=sha(derived) or binding['source_hash']!=meta['source_hash']:raise ValueError('i80 derived-input binding mismatch')
            namespace.update(torch.load(derived,weights_only=True));inputs[str(derived)]=sha(derived)
        if checkpoint.name=='i83-mean-preserving-tangential-lines.pt':
            derived=Path('diagnostics/replay-inputs/i83-mean-logit-delta.pt');binding=read(str(derived)+'.json')
            if binding['artifact_hash']!=sha(derived) or binding['source_hash']!=meta['source_hash']:raise ValueError('i83 derived-input binding mismatch')
            namespace.update(torch.load(derived,weights_only=True));inputs[str(derived)]=sha(derived)
        if checkpoint.name=='i84-centered-forefoot-pocket-readout.pt':
            derived=Path('diagnostics/replay-inputs/i84-mean-forefoot.pt');binding=read(str(derived)+'.json')
            if binding['artifact_hash']!=sha(derived) or binding['source_hash']!=meta['source_hash']:raise ValueError('i84 derived-input binding mismatch')
            namespace.update(torch.load(derived,weights_only=True));inputs[str(derived)]=sha(derived)
        if checkpoint.name=='i85-mean-preserving-monotone-brightness.pt':
            derived=Path('diagnostics/replay-inputs/i85-mean-logit-delta.pt');binding=read(str(derived)+'.json')
            if binding['artifact_hash']!=sha(derived) or binding['source_hash']!=meta['source_hash']:raise ValueError('i85 derived-input binding mismatch')
            namespace.update(torch.load(derived,weights_only=True));inputs[str(derived)]=sha(derived)
        if checkpoint.name=='i88-mean-preserving-class-path-normalization.pt':
            derived=Path('diagnostics/replay-inputs/i88-mean-b.pt');binding=read(str(derived)+'.json')
            if binding['artifact_hash']!=sha(derived) or binding['source_hash']!=meta['source_hash']:raise ValueError('i88 derived-input binding mismatch')
            namespace.update(torch.load(derived,weights_only=True));inputs[str(derived)]=sha(derived)
        if checkpoint.name=='i90-line-pocket-composition.pt':
            derived=Path('diagnostics/replay-inputs/i90-mean-logit-delta.pt');binding=read(str(derived)+'.json')
            if binding['artifact_hash']!=sha(derived) or binding['source_hash']!=meta['source_hash']:raise ValueError('i90 derived-input binding mismatch')
            original=Path('diagnostics/replay-inputs/i83-mean-logit-delta.pt')
            if binding['original_derived_input_hash']!=sha(original) or binding['original_binding_hash']!=sha(str(original)+'.json'):raise ValueError('i90 original input binding mismatch')
            loaded=torch.load(derived,weights_only=True);prior=torch.load(original,weights_only=True)
            assert torch.equal(loaded['mean_logit_delta'],prior['mean_logit_delta'])
            namespace.update(loaded);inputs[str(derived)]=sha(derived);inputs[str(original)]=sha(original)
        if checkpoint.name=='i91-mean-preserving-axis-marginal-lines.pt':
            derived=Path('diagnostics/replay-inputs/i91-mean-logit-delta.pt');binding=read(str(derived)+'.json')
            if binding['artifact_hash']!=sha(derived) or binding['source_hash']!=meta['source_hash']:raise ValueError('i91 derived-input binding mismatch')
            namespace.update(torch.load(derived,weights_only=True));inputs[str(derived)]=sha(derived)
        if checkpoint.name=='i92-double-seeded-displacement.pt':
            derived=Path('diagnostics/replay-inputs/i92-extrapolation-inputs.pt');binding=read(str(derived)+'.json')
            if binding['artifact_hash']!=sha(derived) or binding['source_hash']!=meta['source_hash']:raise ValueError('i92 extrapolation input binding mismatch')
            original=Path('diagnostics/replay-inputs/i91b-seed505-state.pt')
            if binding['seed_input_hash']!=sha(original) or binding['seed_binding_hash']!=sha(str(original)+'.json') or binding['initial_checkpoint_hash']!=sha('initial.pt'):raise ValueError('i92 original seed/initial binding mismatch')
            values=torch.load(derived,weights_only=True);seed=torch.load(original,weights_only=True)['seed_state'];initial=state('initial.pt')
            assert all(torch.equal(values['seed_state'][k],seed[k]) and torch.equal(values['initial_state'][k],initial[k]) for k in initial)
            namespace.update(values);inputs[str(derived)]=sha(derived);inputs[str(original)]=sha(original);inputs['initial.pt']=sha('initial.pt')
        if checkpoint.name=='i92-mean-preserving-seeded-extrapolation.pt':
            derived=Path('diagnostics/replay-inputs/i92-mean-logit-delta.pt');binding=read(str(derived)+'.json')
            if binding['artifact_hash']!=sha(derived) or binding['source_hash']!=meta['source_hash']:raise ValueError('i92 mean input binding mismatch')
            namespace.update(torch.load(derived,weights_only=True));inputs[str(derived)]=sha(derived)
        if checkpoint.name=='i93-cubic-path-gain-control.pt':
            derived=Path('diagnostics/replay-inputs/i93-mean-b.pt');binding=read(str(derived)+'.json')
            if binding['artifact_hash']!=sha(derived) or binding['source_hash']!=meta['source_hash']:raise ValueError('i93 meanB input binding mismatch')
            namespace.update(torch.load(derived,weights_only=True));inputs[str(derived)]=sha(derived)
        module=ast.fix_missing_locations(ast.Module(body=nodes,type_ignores=[]))
        exec(compile(module,str(source),'exec'),namespace)
        actual=state(meta['base']);expected=state(checkpoint)
        real_save=torch.save
        def no_save(*args,**kwargs):raise RuntimeError('Formula attempted a file write')
        try:
            torch.save=no_save;namespace[fn_name](actual)
        finally:torch.save=real_save
        mismatch=[k for k in expected if k not in actual or not torch.equal(actual[k],expected[k])]
        if actual.keys()!=expected.keys():mismatch.append('keys')
        records.append({'checkpoint':str(checkpoint),'hash':meta['hash'],'base_hash':meta['base_hash'],'source_hash':meta['source_hash'],'formula':fn_name,'derived_inputs':inputs,'bit_exact':not mismatch,'mismatching_tensors':mismatch})
        if mismatch:raise ValueError('Tensor mismatch: '+str(mismatch))
    except Exception as exc:errors.append({'metadata':str(meta_path),'error':str(exc),'traceback':traceback.format_exc(limit=3)})
report={'at_unix':time.time(),'expected_candidates':len(list(Path('.').glob('i*.pt.json'))),'verified_candidates':len(records),'new_model_forwards':0,'portable_without_activation_caches':True,'scope':'Candidate tensor formulas and bound compact inputs only; does not replay probe execution or selection logic. Pair with the ledger/source audit.','torch_version':torch.__version__,'records':records,'errors':errors}
write('diagnostics/weight-formula-audit.json',report);print(json.dumps({k:v for k,v in report.items() if k!='records'}))
if errors or len(records)!=report['expected_candidates']:raise RuntimeError('Portable formula audit failed')
