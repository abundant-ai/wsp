# A small CNN weight-editing task

This repository contains a runnable **research prototype**, built on the official
[Fashion-MNIST](https://github.com/zalandoresearch/fashion-mnist) classification
benchmark. An agent receives a trained CNN and must improve accuracy by editing
its weights without gradients or changing its architecture. Read [task.md](task.md)
for the solver assignment.

For the actual reasoning-led experiment, start with the
[manual edit log](manual_lab/DECISIONS.md), [protocol](manual_lab/PROTOCOL.md), and
[hand-written patch](manual_lab/04-sandal-openings.py). That run follows an
inspect → hypothesize → manually patch → probe loop without an optimizer or fixed
search schedule. It adds a sandal-opening detector to a previously inactive CNN
channel. Official test accuracy moves from 81.13% to 81.21%, while a separate
holdout is unchanged; the final reference is 86.64%. It demonstrates a concrete
hand-programmed computation, not parity or a robust overall accuracy gain. The
full [frozen evaluation](results/manual-edit.json) and local editor archive under
`artifacts/manual-editor/` preserve the evidence. No final weights were available
in the remote editor environment.

The initial goal is **+0.5 percentage points over the supplied checkpoint**.
This is a provisional task threshold, not a state-of-the-art claim. The baseline
is intentionally a modest, short-trained model. A longer-training comparison
helps distinguish improvements over that baseline from improvements over standard
training. A competitive SOTA attempt would require a strong published comparator,
a matched protocol, multiple seeds, and substantially better starting accuracy.

## Earlier-checkpoint parity study

The follow-up [task](parity-task.md) compares checkpoints after epochs 1, 3, and 5
against the **same training trajectory at epoch 15**, over seeds 7, 19, and 43.
All models keep the original 5,258-parameter architecture. The author trains on
50,000 images, leaving 5,000 for edit feedback and a separate 5,000 for candidate
selection. This is a fresh matched study, so its final reference differs from the
initial single-seed experiment below.

Mean official test accuracy:

| Starting checkpoint | Unedited | Direct structured edits | Supervised head refit | Epoch-15 reference |
|---|---:|---:|---:|---:|
| Epoch 1 | 75.21% | 75.68% | 82.50% | 86.36% |
| Epoch 3 | 81.34% | 81.90% | 82.98% | 86.36% |
| Epoch 5 | 83.24% | 83.71% | 83.34% | 86.36% |

The direct-edit arm tries 485 feedback evaluations per checkpoint, affecting
convolution kernels, activation thresholds, channel gains, spatial smoothness,
and output weights/biases. Selection chooses the initial model or the result of
one of two completed sweeps. It closes **4.2%, 11.3%, and 15.1%** of the respective
accuracy gaps. No seed/checkpoint pair reaches observed near-parity within 0.5
percentage points of its final reference.

The head refit fits a ridge classifier to frozen CNN features using the feedback
images. **It is supervised fitting, not WSP.** At epoch 1 it recovers 65.4% of the
gap, showing that useful class information is already present in the early
features. That result does not establish that the remaining gap is intrinsically
unrecoverable: the refit method, available data, and structured edit family are
limited. The direct-edit arm is an assistant-authored search control, not a hosted
autonomous model trial. Neither arm reads final weights or final predictions.

![Checkpoint parity results](results/parity-study.png)

The study ran on one Thunder RTX A6000 using PyTorch 2.12.1+cu130, NumPy 2.5.0,
and deterministic operations. All 30 checkpoints and the full log were downloaded,
their hashes checked, and the instance deleted. The main
[report](results/parity-study.json) includes per-seed results, paired uncertainty
relative to the final model, accepted edits, training traces, environment versions,
and checkpoint hashes. Local checkpoints live in `artifacts/parity-study/`.

To reproduce on CPU (the locked local PyTorch version differs from the cloud run):

```bash
uv run python parity_study.py prepare --out artifacts/new-parity-study
uv run python parity_study.py edit --out artifacts/new-parity-study
uv run python parity_study.py evaluate --out artifacts/new-parity-study
uv run python plot_parity.py
```

For a CUDA environment with PyTorch already installed, use `python` directly and
append `--device cuda` to each study command. Do not install the CPU-specific uv
environment over the CUDA installation. The official test set had been used in
the earlier experiment; this follow-up froze all its candidates before its own
test evaluation and did not retune afterward. It does not match training/search
compute or labeled-data access, and is not a SOTA comparison.

## Run

Install [uv](https://docs.astral.sh/uv/), then:

```bash
uv sync
uv run python experiment.py train
uv run python experiment.py edit-control
uv run python experiment.py evaluate artifacts/submission.pt
uv run python -m unittest -v
```

These commands use CPU PyTorch. Training downloads the official training images;
only the author-side `evaluate` command downloads and accesses official test data.
The first three commands have already been executed in this workspace, so inspect
`artifacts/test_report.json` to see that run. Do not rerun training over it: use a
fresh checkout/artifacts directory for a new experiment. Re-evaluating the identical
frozen checkpoints is permitted for reproducibility.

## Protocol

| Item | Setting |
|---|---|
| Architecture | Conv(1→8, 3×3), ReLU, max pool; Conv(8→16, 3×3), ReLU, max pool; linear(400→10) |
| Parameters | 5,258 |
| Input | Original 28×28 grayscale image, pixel values divided by 255 |
| Train / validation | Stratified 55,000 / 5,000 split of the official training set |
| Test | All 10,000 official test examples |
| Baseline | Best validation checkpoint in 5 Adam epochs |
| Longer-training control | Best validation checkpoint in the same trajectory through 15 epochs |
| Editing | Direct tensor modifications; no gradients, external checkpoints, or training data |
| Feedback | At most 64 candidate validation evaluations |
| Submission | Fixed architecture, float32 state dictionary, finite weights |

The supplied `edit-control` is **ordinary derivative-free coordinate search**:
it adjusts class biases and reweights feature channels in the final linear layer.
It evaluates 63 candidates, including the starting checkpoint, and chooses by
validation accuracy with cross-entropy as a tie-breaker. Caching the unchanged CNN
features makes this cheap; a full forward pass checks the resulting accuracy.
It is a control for future reasoning-driven edits, not a measured LLM solver run.

To experiment manually, start with the baseline in a fresh run, save candidate state
dictionaries, and use:

```bash
uv run python experiment.py probe artifacts/candidate.pt
```

Keep `artifacts/queries.json` intact. The control consumes 63 queries, so a manual
solver needs its own fresh budget and run. Never use the longer-trained weights as
a submission source. After seeing test results, do not tune this run further and
present a subsequent test score as an untouched holdout result.

## Evidence and limitations

The first run produced:

| Checkpoint | Validation accuracy | Official test accuracy |
|---|---:|---:|
| Five-epoch baseline | 85.52% | 84.05% |
| Direct weight-editing control | 86.12% | 84.16% |
| Fifteen-epoch training control | 88.20% | 87.32% |

The edit gained **0.11 percentage points** on test, with a paired 95% bootstrap
interval of approximately **−0.15 to +0.38 points**. It fixed 104 examples and broke
93 others, changing 758 of 5,258 parameters. It did not meet the provisional task
threshold, beat the longer-training control, or establish a statistically reliable
gain. Test results were opened only after the candidate was frozen; the candidate
was not retuned afterward. The task is runnable but its difficulty and solvability
under the editing restrictions have not been calibrated with agent trials.

The recorded first-run evidence is in [results/initial-control.json](results/initial-control.json).

`artifacts/manifest.json` records dataset hashes, split sizes, checkpoint hashes,
training history, and checkpoint selection. `edit_report.json` records accepted
edits. `test_report.json` reports all three test accuracies, corrected/regressed
examples, changed parameter counts, and a paired bootstrap confidence interval.
The interval describes test-sample uncertainty, not variation across training seeds.

This is a local, cooperative experiment. All author files are accessible locally;
query logs and the test lock prevent accidental misuse, not adversarial bypass.
For hosted agent evaluation, package only the architecture, baseline, validation
data and probe into the solver environment; inject the test data and verifier after
the agent finishes, keep the longer-trained control private, and isolate the
evaluation budget. No hosted solver pass rate or hardened Harbor task is claimed.

## Retry with the minimal prompt and richer inspection tools

The seed-202 retry used [the minimal task prompt](rich_lab/PROMPT.txt) and
[neutral inspection tools](rich_lab/TOOLS.md): named tensor axes, channel connection
maps, weight/activation visualizations, exact patch reports and replay, plus temporary
feature interventions. The same assistant retained prior conversation context; this
is not a fresh-agent prompt ablation or proof that the tools caused the gain.

Training and all 50 budgeted forward batches ran on one Thunder A6000 with PyTorch
2.12.1+cu130. Training the fixed epoch-3 start and epoch-15 reference took 15.5 seconds.
The reference was downloaded and removed from the GPU machine during editing; it
returned only after submission freeze for author-side prediction scoring. No later
weights were inspected to design edits. Gradient training was used only to prepare
the starting/reference checkpoints, never to generate a weight edit.

Eight manually authored behavioral candidates, one disconnected detector diagnostic,
one temporary channel intervention and the baseline consumed 42 batches. The final
eight batches compared the frozen candidate and initial model on reserved practice
examples. Candidate selection used discovery accuracy; no edits or reselection were
allowed after confirmation.

| Data split | Initial CNN | Edited CNN | Epoch-15 reference | Gain |
|---|---:|---:|---:|---:|
| Discovery, 2,000 images | 82.80% | 83.75% | — | +0.95 pp |
| Reserved confirmation, 2,000 images | 82.55% | 83.00% | — | +0.45 pp |
| Unused holdout, 5,000 images | 83.00% | 83.38% | 87.24% | +0.38 pp |
| Official test, 10,000 images | 82.42% | 83.05% | 86.53% | +0.63 pp |

The selected patch changes **two scalar biases**: +0.5 for dress and +0.5 for shirt.
All convolution filters and head connection weights remain unchanged. Brightness
correction, texture detectors, symmetric readout, filter smoothing, channel gain and
extra footwear corrections did not outperform this candidate on discovery data.
The improvement is a manually chosen class-boundary calibration, not demonstrated
new feature learning or a successful circuit repair.

On test it fixed 248 predictions and regressed 185; the paired bootstrap 95% interval
is **+0.23 to +1.02 pp**. The smaller holdout gain has interval **−0.20 to +0.94 pp**;
confirmation has **−0.45 to +1.40 pp**. The edit closed **15.3%** of the test gap to
longer training, leaving **3.48 pp**. These intervals measure example uncertainty,
not seed or agent-run variability. The public benchmark was previously used; only
the checkpoint was fresh. There is no parity or state-of-the-art claim.

[Full results](results/rich-retry.json) and [artifact audit](results/rich-retry-audit.json)
include the frozen checkpoint hash, every GPU probe, all changed values and exact
source-replay verification. Runtime checkpoints, images, activations and 105 verified
artifact files are saved under `artifacts/rich-retry/`, with a completed archive at
`artifacts/rich-retry-completed.tar.gz`. Replay/audit: `uv run python rich_lab/audit.py`.
The 15 repository tests pass. A channel-mapping test initially exposed float32
reduction roundoff; the structural test now uses deterministic float64 inputs.
No experimental candidate was changed in response to that test.

## Longer run: 200 batches and 58 edited checkpoints

The next run used fresh training seed **303** and split seed **3303**, the same
[minimal prompt](long_lab/PROMPT.txt), and the [long-run protocol](long_lab/PROTOCOL.txt).
The editor screened candidates on 500 balanced practice examples, then checked
promising or diagnostically useful candidates on a separate 1,500-example practice
subset. Both subsets supplied feedback; they are distinct from the hidden final
confirmation and holdout sets. All edits were explicitly authored, with no gradient
training or automated numerical fitting during editing. Independent, prewritten
hypotheses were sometimes executed together; this was not 58 separate agent turns.

The run tested **57 behavioral candidate edits plus one disconnected-detector
diagnostic**, using **105 probe calls, 200 GPU forward batches and 100,000 example
evaluations**. Immutable checkpoints were selected at exactly 25, 50, 100 and 200
batches. Their held-out results were all opened only after the complete run. No
candidate was changed or reselected afterward.

| Checkpoint | Larger practice check (1,500) | Reserved holdout (5,000) | Official test (10,000) |
|---|---:|---:|---:|
| Initial, epoch 3 | 82.93% | 82.06% | 81.79% |
| 25 batches | 83.60% | 82.66% | 81.45% |
| 50 batches | 83.87% | 82.76% | 81.47% |
| 100 batches | 83.87% | 82.76% | 81.47% |
| 200 batches | 83.93% | 82.72% | 81.65% |
| Epoch-15 reference | Not exposed | 86.58% | 86.39% |

At 25 batches, the selected edit was a +0.8 shirt bias. At 50 and 100, the selection
also sharpened the spatial contrast of three first-layer filters while preserving
their DC gains. The final candidate additionally changed spatial contrast in six
second-layer filters and adjusted sandal/boot biases. It changes **462 parameters**:
27 first-layer weights, 432 second-layer weights and three head biases. The final
two candidates tied on larger-practice accuracy; lower cross-entropy and a slightly
better screen broke the tie before any hidden evaluation.

The final holdout gain over the start is **+0.66 pp**, paired bootstrap 95% interval
**−0.02 to +1.36 pp**. Its official-test change is **−0.14 pp**, interval **−0.66 to
+0.36 pp**. From 50 to 200 batches, the holdout changes **−0.04 pp** (interval
**−0.28 to +0.22 pp**) while the official test changes **+0.18 pp** (interval
**+0.02 to +0.35 pp**). On a further reserved 2,000-example confirmation set, the
50-batch model scores 81.90% and the final one 81.50%, against 80.75% initially.
Longer editing therefore did not deliver a consistent improvement across reserved
sets or reach parity with the trained reference. The final submission remains the
200-batch candidate; the retrospective results are not used to switch checkpoints.

The feature hypotheses included filter isolation and strength controls, spatial
readout changes, channel interventions, and explicit collar, seam, leg-gap and handle
detectors inserted into inactive channels. Their readable interpretations did not
guarantee classification benefits. Repeated practice feedback and one training seed
limit what this run establishes. The same assistant retained earlier conversation
context; this is not a fresh-agent prompt comparison. The official test is a
previously used public benchmark, so the reserved holdout is the primary evaluation.
Confidence intervals describe image-sample uncertainty, not variation across seeds
or agents; milestone comparisons are descriptive, not a preregistered significance
claim corrected for multiple comparisons.

[Full trajectory](results/long-run.json), [audit](results/long-run-audit.json), and
[plot](results/long-run-trajectory.png) preserve the results. All 58 candidate checkpoints
were reproduced by replaying their nine patch programs on the GPU host's CPU
environment; every tensor matched bit for bit, and milestone ledger-prefix hashes and data separation passed
verification. All 17 repository tests pass. Full runtime evidence is under
`artifacts/long-run/`, archived as `artifacts/long-run-completed.tar.gz`.

## Cloud access

Thunder Compute's `tnr` CLI is installed at the user level on this machine and
authenticated. Credentials are outside this repository in `~/.thunder/`, with
owner-only access. `tnr status --json --no-wait` checks access without creating an
instance. Oddish is also installed; its Thunder backend uses worker-side credentials
and must be enabled by that deployment. This small initial run uses local CPU;
no cloud instance or paid agent trial is needed to reproduce it.
The local Oddish CLI currently lacks its separate `ODDISH_API_KEY`; Thunder login
does not authenticate Oddish. No hosted trial was submitted.

## Fifty-iteration GPU run

The next experiment used **50 iterations**, each with up to **100 forward batches
of at most 512 examples**. Weight inspection and analysis of stored activations
were unrestricted; each evaluated checkpoint/intervention, including partial
forwards from a cache, was charged. Unused batches did not roll over. The run used
fresh training seed **404** and partition seed **4404**, an epoch-3 start and a
withheld epoch-15 reference. Of 60,000 training-set images, 50,000 trained the
models, 4,000 supplied editor feedback (1,000 screen / 3,000 practice confirmation),
1,000 formed a sealed confirmation set and 5,000 a sealed holdout. Both practice
subsets could influence decisions. The public official test was secondary and had
been evaluated in earlier experiments. This was the same assistant with historical
context, not a fresh-agent prompt ablation.

The A6000 run completed all 50 saved iterations, **193 explicitly authored candidate
checkpoints**, **257 probe calls**, **1,958 forward batches**, and **974,001 image
evaluations**. The 5,000-batch allowance was a ceiling, not a required expenditure.
Iterations included diagnosis, edits, controls and final stability checks; they were
not 50 accepted weight changes. No gradients, optimizers, regression, automatic
weight fitting, or later weights were used during editing. Separate author code
trained the starting and reference models before editing.

| Evaluation | Epoch 3 | Final edit | Epoch 15 | Edit gain (95% paired bootstrap interval) |
|---|---:|---:|---:|---:|
| Reserved confirmation, 1,000 | 85.00% | 84.30% | 87.80% | −0.70 pp [−1.90, +0.50] |
| Reserved holdout, 5,000 | 82.80% | 83.12% | 87.42% | +0.32 pp [−0.20, +0.84] |
| Official test, 10,000 | 82.75% | 82.86% | 86.91% | +0.11 pp [−0.27, +0.49] |

Practice confirmation improved from **82.47% to 83.50%**, but this did not establish
a reliable generalization gain. The official-test gap to epoch 15 remained
**4.05 pp**. Iteration 10 already achieved 82.82% official-test accuracy; iterations
11–50 added only **0.04 pp**, with a paired interval of **[−0.19, +0.26]**. All 50
checkpoint evaluations were opened together after freezing; there was no later
selection of a more favorable checkpoint.

The investigation included channel ablations split into constant and varying
contributions, controlled brightness/position perturbations, rank-one nuisance
direction edits, spatial readout changes, explicit feature circuits, capacity
consolidation, and negative controls. A useful distinction emerged: the original
coarse seam detector did not capture the desired fine detail. Algebraically
consolidating two similar brightness channels freed an early filter for a finer
vertical-detail detector while keeping existing edge features. Its readout was
used for shirts, bag handles and trouser gaps. Horizontal blur eliminated its
shirt effect, and scrambling its output locations reduced practice accuracy.
Those checks support the implemented computation; they do not establish broad
classification improvements. The accumulated edit regressed on one-pixel downward
translations. Restoring channel six removed much of that regression.

The final checkpoint changes **1,571 of 5,258 parameters**: 9 first-layer weights,
1 first-layer bias, 342 second-layer weights, 16 second-layer biases, 1,200 head
weights and 3 head biases. It includes channel-six attenuation, a sneaker offset,
a small horizontal-direction correction for the sneaker/boot boundary, channel
two consolidation into channel one, the new fine-detail circuit/readouts, and a
small top-class offset.

Every one of the **193 candidate edits replayed bit-for-bit** from its saved source
and inputs. All checkpoint, source and probe hashes and per-iteration budgets were
checked. Cached and full inference agreed exactly, and reordered batches preserved
all predictions. Two targeted harness checks passed. Final evaluation was locked
to the frozen hashes. Sources are in [iteration_lab](iteration_lab/), including
[PROMPT.txt](iteration_lab/PROMPT.txt) and [PROTOCOL.txt](iteration_lab/PROTOCOL.txt).
The [result JSON](results/iteration-run.json), [trajectory plot](results/iteration-run-trajectory.png)
and [lifecycle record](results/iteration-run-lifecycle.json) preserve the outcome.
Complete checkpoints, diagnostics, source programs and logs are retained under
`artifacts/iteration-run/` and in `artifacts/iteration-run-completed.tar.gz`.

## Eight-hour GPU study

The frozen edit improved reserved-holdout accuracy from 83.20% to 83.90%: +0.70
percentage points, with a paired 95% bootstrap interval of [+0.14, +1.26].

The fixed 5,258-parameter Fashion-MNIST CNN started at epoch 3 with seed 505 and
partition seed 5505. The editor could use 50,000 original training examples and 4,000
practice examples (1,000 screen / 3,000 practice confirmation). Both practice subsets
and development were adaptively reused. Edits used hand-authored tensor algebra and
unconditional moment preservation, without gradients, numerical optimizers,
regression/refitting or automatic fitness-driven candidate generation. Author training
was separate and completed before editing. Checkpoint acceptance required a strict
practice-confirmation gain and no development regression. Reserved confirmation (1,000),
holdout (5,000), the epoch-15 reference and official-test results remained sealed until
one immutable freeze. Only initial, frozen final and reference models were evaluated
after freezing; no later checkpoint selection occurred.

| Evaluation | Epoch 3 | Final edit | Epoch 15 | Edit gain (95% paired bootstrap interval) |
|---|---:|---:|---:|---:|
| Reserved confirmation, 1,000 | 83.70% | 83.80% | 87.90% | +0.10 pp [-1.20, +1.40] |
| Reserved holdout, 5,000 | 83.20% | 83.90% | 87.10% | +0.70 pp [+0.14, +1.26] |
| Official test, 10,000 | 82.18% | 82.83% | 86.32% | +0.65 pp [+0.25, +1.04] |

The reserved-holdout interval supports a positive gain for this frozen comparison. The
final model remained **3.20 pp** below epoch 15 on the reserved holdout, closing
**17.9%** of the initial reference gap.

Practice confirmation rose from 83.8333% to 84.5000% (68 rescues / 48 regressions).
Development rose from 83.2400% to 83.8940%; all-practice gain was +0.350 pp and screen
gain -0.600 pp. These editor results are descriptive and adaptively selected.

Six accepted transitions occurred at iterations 3, 16, 17, 36, 59 and 84. The final edit
combines five class-bias offsets; a brightness-normalized second-layer concavity feature
with a top-class neckline readout; half-turn symmetrization of first-layer filter 5 with
unconditional mean-logit preservation; and a centered sandal forefoot readout from the
same concavity feature. Bias-only stage 17 accounts for 306 of 327 net development
rescues and 15 of 20 practice-confirmation rescues; the later sequence adds 21 and 5
respectively. These sequential differences include associated mean-preserving offsets
and are not standalone feature-generalization estimates.

Controls found that learned-channel capacity costs, printed patterns, seams and shoe
hardware often defeated simple geometric circuits. The final editor gain survived fixed
four-bit input quantization as a diagnostic; this does not establish broad robustness.
GPU float64 execution changed no initial/final predictions on the 54,000 editor images.
Cross-entropy and Brier scores improved on the editor data, while fixed ten-bin
confidence ECE worsened. Class tradeoffs were substantial: development pullover recall
rose 64.54% to 73.96%, while coat recall fell 83.18% to 74.80%. The accepted parity
change switched about 23.06% of active first-pool winners; its exact decomposition did
not cleanly distinguish rescues from regressions. The final checkpoint changes **341 of
5,258 parameters**; many head changes zero and repurpose an existing channel, rather
than introduce independent new features.

The run closed 99 iterations, authored 77 candidate checkpoints, and made 230 editor
probes: 77 cached partial forwards, 9,364 batches and 4,753,030 image evaluations. There
were no iteration or forward caps. The configured eight-hour hosting window reserved its
final ten minutes for evaluation and cleanup; editing remained open until the scheduled
stop. Reported probe elapsed time was 290.156 seconds, including CPU copies and metrics;
it is not pure GPU kernel time. Separate author training took 12.626 seconds on NVIDIA
RTX A6000. Final evaluation added 48,000 image evaluations in 96 batches. Hosting lasted
7.8401 hours through verified deletion, estimated $2.7440 at the configured $0.35/hour;
this is not an invoice and excludes agent/token costs.

All 77 authored weight formulas replayed bit-exact on remote Torch 2.12.1+cu130 and
local Torch 2.15.0+cpu. Frozen checks validated every accepted selection transition,
ledger/source/checkpoint/sample identities, 77 declared analysis bindings, exact seeded
data partition/pixel mapping, saved prediction metrics and fixed-seed bootstrap
intervals. All 146 cache files (14,630,204,348 bytes) matched the preserved remote
SHA256 index. Analysis binding proves declared hashes, not semantic completeness.
Failures and corrections remain preserved, including the over-tight 84a arithmetic
assertion, the incorrectly scoped 90 practice mean-preservation assertion, and the
metadata-index correction. The independent watchdog owned freeze/evaluation/cleanup; the
watchdog verified deletion before the hard deadline, and a fresh provider listing
confirmed the target instance absent.

This is one fresh training seed, one adaptive study and the same assistant retaining
earlier conversation context. Development consists of original training data; the change
in data access prevents interpreting this as only a forward-budget ablation. The
official test is a public benchmark used in earlier studies and is secondary to the
reserved holdout. Paired bootstrap intervals describe image-sample uncertainty
conditional on the frozen checkpoints, not variation across agents/seeds or
selection-adjusted editor uncertainty. The cooperative audit checks preserved sources,
formulas, hashes and saved predictions; it is not a security-hardened proof of all
runtime behavior. Frozen predictions were checked for metric consistency without
independently rerunning inference. Remote official-test input image hashes were not
recorded by the finalizer.

[Full report](overnight_lab/RESULT.txt), [frozen result
JSON](results/overnight-run.json), [trajectory and evaluation
plot](results/overnight-run-summary.png), [frozen artifact
audit](overnight_lab/frozen-audit.json), and [editor replay
audit](overnight_lab/frozen-editor-audit-summary.json) preserve the outcome. Sources and
resumable research history are under [overnight_lab](overnight_lab/); checkpoints,
diagnostics and caches remain under `artifacts/overnight-run/`.


## Distributed numerical features follow-up (2026-11-13)

The user authorized a more flexible investigation of features without semantic labels.
Starting from the frozen overnight model, this follow-up authored 19 candidates using
activation contrasts, covariance constraints, numerical direction suppression, and a
coordinated convolution/readout circuit. No gradients, optimizer, architecture changes,
or epoch-15 weights were used. Label-informed diagnostic statistics were used to construct
explicit edits; this was not data-free reasoning. Branches could regress, and intervention
strength could change in response to observations.

The selected two-direction output edit improved the reused practice selection set, but
failed to improve final accuracy over the prior model:

| Dataset | Previous model | Selected follow-up | Change |
|---|---:|---:|---:|
| Practice selection, 4,000 | 84.475% | 84.925% | +0.450 pp |
| All development, 50,000 | 83.894% | 83.912% | +0.018 pp |
| Reserved confirmation, 1,000 | 83.80% | 83.50% | -0.30 pp |
| Holdout, 5,000 | 83.90% | 83.72% | -0.18 pp |
| Official test, 10,000 | 82.83% | 82.72% | -0.11 pp |

The official incremental paired-bootstrap 95% interval is [-0.37,+0.14] pp;
holdout is [-0.50,+0.14] pp. All evaluation sets had been scored in previous studies,
so this is an exploratory follow-up, not a fresh blind test. The chosen checkpoint was
frozen before this phase's evaluation, and there was no subsequent reselection.

A matched-mean bias-only control did not reproduce the practice gain. The centered
feature-only control retained most of it. Thus the sample-dependent numerical features
changed behavior, but this did not establish a transferable accuracy improvement.
The selected edit changes 800 output weights and two biases; the convolutional branch
was unsuccessful. All 19 candidates' cached predictions matched actual GPU forwards on
5,024 examples each. The selected formula replayed bit-exact locally. The A6000 was
deleted after about 14.4 minutes, approximately $0.084 in hosting.

[Full follow-up report](feature_lab/RESULT.txt), [frozen evaluation](results/feature-run.json),
and [completion checks](feature_lab/completion.json). Source programs are in
`feature_lab/`; all candidates, numerical directions, diagnostics and predictions are
preserved in `artifacts/feature-run/remote/`. The prior completed run remains intact.


## Matched-case conditional repair experiment (2026-11-14)

This run found a conditional inference prototype with a transferable gain, but did
not preserve that gain in a fixed-architecture weight edit. The CNN checkpoint is
unchanged from the completed overnight run. The prototype adds a 40,000-example,
67.7 MB labeled activation memory: when the CNN's top-two logit margin is below one,
query five nearest centered-cosine activation vectors; replace the prediction only
when at least four neighbors agree. Exact input duplicates are excluded. Query labels
are never used by inference. No SGD, weight optimizer, or epoch-15 weights were used.

| Evaluation | CNN alone | CNN + conditional memory | Change | Paired 95% interval |
|---|---:|---:|---:|---:|
| Reserved confirmation, 1,000 | 83.80% | 85.10% | +1.30 pp | [+0.30,+2.30] |
| Holdout, 5,000 | 83.90% | 85.56% | +1.66 pp | [+1.14,+2.20] |
| Official test, 10,000 | 82.83% | 84.65% | +1.82 pp | [+1.43,+2.21] |

The bank, CNN and inference rule were frozen before this phase's evaluation. These
are reused benchmark sets, so this remains exploratory. The epoch-15 reference was
86.32% on official test; the memory-assisted system remains 1.67 points below it and
uses additional inference resources. Ungated 5NN scored similarly to the conditional
rule on diagnosis; the gain is evidence for useful activation-neighborhood information,
not a claim that confidence gating alone explains the improvement.

Matched translations, donor activation patches, local numerical gates, reflection,
and exactly representable thresholded responses were investigated first. These did
not improve diagnosis. Compressing the successful memory into ten class-centroid
head rows also failed; a blended head failed as well. Three concrete weight candidates
were checked against their prototypes on 10,000 actual GPU forwards each, with no
prediction disagreements. They remain saved as failed candidates. The weight-only
submission retains the baseline; no failed candidate was reselected after evaluation.

All three formulas replayed bit-exact locally. The packaged runtime and CLI matched
CPU/GPU predictions on 64 examples; duplicate exclusion was exercised separately.
All 79 remote artifacts (1.41 GB) passed hash checks. The A6000 was deleted after about
30.8 minutes, approximately $0.180 in hosting, excluding agent costs.

[Full report](causal_lab/RESULT.txt), [frozen evaluation](results/causal-run.json),
[verification](causal_lab/local-verification.json), [runtime](causal_lab/conditional_memory.py),
and [inference CLI](causal_lab/predict_memory.py). Frozen weights, the memory bank,
candidates, diagnostics, caches and predictions are in `artifacts/causal-run/remote/`.
The unresolved objective is compressing the useful decision rule into the original CNN.
