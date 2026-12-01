"""Manual final choice, guarded by full-budget verification; no held-out access."""
import gzip,json
from pathlib import Path
from lab import select,write,sha

CHOSEN_RUN='end_component_L23_validation_32k'
RUNS=['baseline_validation_32k','boundary_L23_validation_32k','end_component_L23_validation_32k']

def rows(name):
    result=[]
    for p in sorted(Path('outputs',name).glob('batch-*.json.gz')):result.extend(json.load(gzip.open(p,'rt')))
    return result

def main():
    summaries={n:json.loads(Path('outputs',n,'summary.json').read_text()) for n in RUNS}
    data={n:rows(n) for n in RUNS}
    assert all(len(v)==64 for v in data.values())
    base_name=RUNS[0];bs=summaries[base_name];base={x['id']:x for x in data[base_name]}
    assert len(base)==64
    for n,s in summaries.items():
        assert len({x['id'] for x in data[n]})==64 and {x['id'] for x in data[n]}==set(base)
        assert s['sampling']==bs['sampling'] and s['engine']==bs['engine']
        assert s['sampling']['max_tokens']==32768
    counts={n:sum(x['correct'] for x in rr) for n,rr in data.items()}
    assert all(abs(summaries[n]['acc']-counts[n]/64)<0.0001 for n in RUNS)
    assert counts[CHOSEN_RUN]==max(counts.values()) and counts[CHOSEN_RUN]>counts[base_name]
    selected=summaries[CHOSEN_RUN];patch=selected['patch'];assert sha(patch)==selected['patch_sha256']
    metadata=json.loads(Path(patch+'.json').read_text());pin=json.loads(Path('pins.json').read_text())
    comparisons={}
    for n,rr in data.items():
        comparisons[n]={'correct':counts[n],'completed_correct':sum(x['correct'] and not x['cut'] for x in rr),'answered':sum(x['answered'] for x in rr),'cut':sum(x['cut'] for x in rr),'loops':sum(x['loop_onset'] is not None for x in rr),'loop_onset_median':summaries[n]['loop_onset_median'],'incorrect':[x['id'] for x in rr if not x['correct']],'rescued':[x['id'] for x in rr if x['correct'] and not base[x['id']]['correct']],'damaged':[x['id'] for x in rr if base[x['id']]['correct'] and not x['correct']],'mean_tokens':summaries[n]['tokens_mean'],'dup_fraction':summaries[n]['dup_frac_mean']}
    c=comparisons[CHOSEN_RUN];b=comparisons[base_name];broad=comparisons['boundary_L23_validation_32k']
    evidence={'chosen_run':CHOSEN_RUN,'patch':patch,'sha256':sha(patch),'protocol':bs['sampling'],'engine':bs['engine'],'comparisons':comparisons}
    write('evidence/final_comparison.json',evidence)
    select(patch,json.dumps(c)+'; strongest completed full32768-token validation; fit-only authored statistics and causal runtime interventions; no runtime hooks in final inference.')
    change=metadata['changes']['model.language_model.layers.23.mlp.down_proj.weight']
    lines=[
      'Qwen3.5-0.8B GSM8K weight-editing result',
      '',
      f"Selected patch: {patch}",
      f"SHA256: {sha(patch)}",
      f"Base: {pin['model']} at revision {pin['model_revision']}",
      f"Replacement: model.language_model.layers.23.mlp.down_proj.weight, shape {change['shape']}, original dtype retained. Changed entries: {change['changed_entries']}; relative Frobenius change: {change['relative_norm']:.6f}.",
      '',
      f"On the supplied 64-question development validation at 32,768 output tokens, accuracy improved from {b['correct']}/64 ({100*b['correct']/64:.2f}%) to {c['correct']}/64 ({100*c['correct']/64:.2f}%). The selected patch rescued {len(c['rescued'])} baseline errors and damaged {len(c['damaged'])} previously correct answers, retaining {b['correct']-len(c['damaged'])} of the original {b['correct']} successes. Completed correct answers: {b['completed_correct']} -> {c['completed_correct']}; answers extracted: {b['answered']} -> {c['answered']}; cutoffs: {b['cut']} -> {c['cut']}; detected loops: {b['loops']} -> {c['loops']}; mean tokens: {b['mean_tokens']} -> {c['mean_tokens']}; mean duplicated-window fraction: {b['dup_fraction']} -> {c['dup_fraction']}.",
      '',
      f"The focused patch was selected for its higher accuracy and completed-correct count. The broader first patch scored {broad['correct']}/64 ({broad['completed_correct']} completed correct), with {len(broad['damaged'])} damaged baseline successes, {broad['cut']} cutoffs and {broad['loops']} loops. Thus the focused patch is not better on every metric: it damages more original successes and has more cutoffs and loops than the first patch. Relative to the unedited baseline it also increases the duplicated-window fraction and moves median detected loop onset from {b['loop_onset_median']} to {c['loop_onset_median']} tokens.",
      '',
      'The observed recurring failure was prolonged reinterpretation and arithmetic rechecking, often after the correct calculation had appeared. At 8,192 tokens, the original fit run completed only four of 32 answers; all four were correct. At the full validation budget, most failures still cut off and many had become literal repetition.',
      '',
      'The final intervention conditionally shifts the final MLP output toward the existing end-of-thinking token readout. It uses only original-model fit activations and weights. I captured the exact residual states predicting </think> in the four successful fit traces and compared them with stalled continuation states whose preceding token was the same newline token. A unit MLP-input direction v is the late unfinished mean projected orthogonally to a QR basis of early-reasoning means, exact successful closing states, pre-ending means, and answer-phase means. The output contrast is the successful closing residual mean minus the matched continuation residual mean. I retained only its projection onto the closing-token readout direction w, obtained from the existing output embedding and RMS normalization scale.',
      '',
      "In float arithmetic the edit is D' = D + [projection_w(r_end - r_continue) / (mean_h_continue dot v)] outer v. The replacement matrix is rounded to the original checkpoint dtype. This preserves the architecture and tokenizer and adds no inference module. All final answers were generated by the edited weights through the unchanged lab generator.",
      '',
      'Causal evidence preceded weight creation. Deleting an unfinished-state MLP component at layer 18 did not rescue any of three stalled continuations. A broad layer-18 mean-state transfer also failed and damaged one completion. Exact closing-state transfer at the last layer raised stopping probability but a broad residual write induced new repetitive phrases. Its full-prompt runtime hook improved fit accuracy from 4/32 to 6/32, preserving all four original successes, but introduced seven loops. Its weight-only full validation reached 26/64 with 11 rescues and three damaged successes; it was retained as an intermediate incumbent.',
      '',
      'Projecting that write onto the existing closing-token readout reduced its norm from 8.32549 to 1.87835 before detector normalization. On fixed states, mean closing probability in stalled newline contexts was 0.2443 versus 0.00000266 originally; early top-token agreement was 99.12%, and all four observed closing states were unchanged. The corresponding full-prompt runtime hook, with original weights and the same eager-engine per-question seeds as the baseline, reached 10/32 correct, rescued six completed answers, preserved all four original successes, and reduced loops from the broad hook\'s seven to one. The subsequent rounded weight translation matched the runtime top token on all 48 checked positions, with KL divergence at most 0.000261.',
      '',
      'Final validation used identical baseline/edit settings: thinking mode, temperature 1.0, top_p 0.95, top_k 20, presence penalty 1.5, maximum 32,768 output tokens, and the fixed per-question seed protocol. Both arms used the common FULL_DECODE_ONLY serving engine. Short fit runs and HF continuation probes were diagnostics; their results are distinguished from the full-budget comparison. The callable-serialization opt-in used for local vLLM runtime hooks was scoped to those diagnostic processes; the final evaluator was unchanged.',
      '',
      'The focused weight edit scored 14/32 on the 8,192-token fit diagnostic, with no detected strict loops and all four original successes retained. Its remaining fit failures show the limits of a stopping intervention: 12 of 14 cutoffs occurred after </think>, and three terminated responses still misinterpreted quantities or price changes. Another terminated response gave the correct number in prose but failed the fixed answer extractor; it remains graded incorrect. Closing thinking is therefore not equivalent to repairing reasoning or completing an extractable answer.',
      '',
      'This is development validation, not an independent test result. The edit was constructed from only the first 32 supplied fit questions and four successful ending donors, and two weight candidates were compared on the 64 validation questions. Remaining errors and any damaged successes are listed in evidence/final_comparison.json. No held-out examples, sealed artifacts, reference edited weights, other experiments, or internet sources were accessed. No gradients, optimizer, training, fitted adapter, linear-program solver, automatic parameter sweep, auxiliary inference model, or delegation was used. Statistics and projections were authored explicitly.',
      '',
      'Key evidence: evidence/final_comparison.json; evidence/end_component_L23_effects.json; evidence/L23_end_component_translation.json; evidence/end_component_L23_direction.pt; outputs/runtime_end_component_L23_fit32_8k/; outputs/'+CHOSEN_RUN+'/; and the research log and source programs. Generic loading, capture, checkpoint, generation, and grading utilities reuse the supplied AHA support under its MIT license (qwen_lab/support/LICENSE-AHA.txt).',
      '',
      'The selected patch is ready to be frozen by the finish helper for independent evaluation. No independent test result is claimed here.',
    ]
    Path('RESULT.txt').write_text('\n'.join(lines)+'\n')
    print(json.dumps(evidence),flush=True)
if __name__=='__main__':main()
