from lab import *
check_open()
r=read('research-state.json');a=read('diagnostics/weight-formula-audit.json');p=read('diagnostics/prefix-audit.json') if Path('diagnostics/prefix-audit.json').exists() else None
# Report fields come from already completed audits, never extrapolated to69.
r['audits'].update(formula_candidates=a['verified_candidates'],formula_errors=a['errors'],prefix_through=68,probes=143,image_evaluations=2568918,analysis_binding_rows=33,analysis_binding_scope='Through67b, before69 causal analysis. Sources and declared hashes only.',compact_inputs='Portable exact means through68 source-bound and formula-replayed.')
r.update(updated_unix=time.time(),next='69 causal dissection: centered edge1-only loses20development examples (shirt -62,coat+46), edge6-only loses1 (shirt+22,top-21), both-36. No isolated component qualifies for a natural candidate from these diagnostics. Next inspect kernel moment changes:68 preserved DC and horizontal first moment but not vertical first moment, so it may alter edge tilt. Separate this structural question from higher-order pattern differences before any new projection. Do not sweep mixing strengths or offsets. Current59 unchanged through69; firstlayer caches i59-centered-parity-* valid.')
r['recent_negative_results'].append('69 diagnostic mean-centered single-edge interventions: edge1 -20development, edge6 -1development; no candidate selection. Both68 -36. Learned differences serve distinct class boundaries.')
write('research-state.json',r);print('RESUME_STATE_SAVED',r['iteration'],r['incumbent_hash'])
