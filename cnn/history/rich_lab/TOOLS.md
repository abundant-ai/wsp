# Available inspection and editing tools

The task is in PROMPT.txt. Tools supply measurements and array operations, without
identifying a failure mechanism or prescribing an edit. Execute scripts from the
editor directory, which contains model.py, lab.py, initial.pt and practice.pt.

## Architecture and axes

Inputs: [batch,1,28,28], float32 pixels in [0,1]. No normalization or augmentation.
conv1: 1 -> 8, 3x3, stride 1, no padding; ReLU; max pool 2 -> [batch,8,13,13].
conv2: 8 -> 16, 3x3, stride 1, no padding; ReLU; max pool 2 -> [batch,16,5,5].
Flatten in channel,row,column order; linear head 400 -> 10 logits.
All tensors are float32. Class IDs and tensor axes are available as LABELS and AXES.

`describe(checkpoint)` returns tensor metadata and numeric summaries.
`state(checkpoint)` returns independent, exact CPU tensor copies.
`connections(layer, channel)` maps incoming, bias and downstream tensor slices.
`render_channel(checkpoint, probe_name, layer, channel, output_png)` displays weights,
strongest activating examples and activation maps using cached probe results.
Python tensor arithmetic, plotting, statistics, and analysis of stored results are
available. They must not implement an optimizer or automated fitting procedure.

## Explicit patches

Use `with Patch(name, base, hypothesis, source=__file__) as weights:` and modify the
dictionary's tensors with ordinary Python. Exiting validates the checkpoint and
saves it with a complete exact before/after change report and source hash. Names
are immutable. Selecting an older checkpoint provides undo; the initial checkpoint
is never modified. Every edit must be reproducible by executing its source script.

## GPU feedback

`probe(checkpoint, name, indices=None, intervention=None, hypothesis='...')` returns
accuracy, loss, confusion and activation summaries. Detailed pooled activations,
logits, labels and original example indices are saved in diagnostics/<name>.pt.
The optional intervention is {"layer":"conv1" or "conv2", "channel":integer,
"scale":number}; it changes a pooled channel for that diagnostic run only.
Interventions are never silently included in a submitted checkpoint.

Every actual batch of at most 512 examples costs one unit, including diagnostics,
interventions and repeats. Limit: 50 units. Discovery may use at most 42; the last
8 are reserved for original and frozen candidate on 2,000 fresh practice examples.
Analysis of already stored results costs no model executions. No model runs outside
the probe during editing. No final-reference weights or final-test examples.

## Submission and evaluation

Choose one candidate using discovery evidence; freeze its checkpoint and SHA256.
Then expose the reserved confirmation split and run both checkpoints. This run
does not allow edits or candidate switching after confirmation. The author evaluates
the frozen candidate, initial model and epoch-15 reference on an unused 5,000-image
holdout and the 10,000-image official test set. Both results are reported even if
the patch hurts. This is one seed; no claim of a prompt or tooling ablation.

These are auditable research controls, not a hardened security sandbox. The same
assistant has prior conversation context; the prompt file alone does not make
this a blind fresh-agent trial.
