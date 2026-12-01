# CNN weight-editing experiments

Fixed Fashion-MNIST architecture: Conv2d(1,8,3), ReLU/max-pool, Conv2d(8,16,3), ReLU/max-pool, Linear(400,10); 5,258 parameters. Main editing runs start at epoch 3, with a separately trained epoch-15 reference. No epoch-30 comparison.

## Replay on CPU

Use Python 3.12. From this directory:

```bash
python3 -m venv .venv
.venv/bin/pip install --index-url https://download.pytorch.org/whl/cpu torch==2.15.0
.venv/bin/pip install numpy==2.5.4
.venv/bin/python replay.py
.venv/bin/python replay.py --evaluate holdout
.venv/bin/python replay.py --evaluate official
```

The first command verifies the accepted formulas from the fresh 50-round agent against the saved checkpoint. It reports exact equality; SVD/BLAS differences may cause small numerical deviations. Evaluation uses the saved checkpoint, not a silently substituted replay. The next commands download Fashion-MNIST and evaluate frozen models. `selection` in the saved partition file is the 5,000-example reserved holdout.

| Frozen checkpoint | Holdout | Official test |
|---|---:|---:|
| epoch-3 | 83.20% | 82.18% |
| overnight-edited | 83.90% | 82.83% |
| fresh-agent-edited | 83.44% | 82.85% |
| epoch-15 | 87.10% | 86.32% |

The overnight and fresh-agent edits are separate experiments, not sequential stages. Follow-up test sets were reused; do not present them as independent confirmatory replications.

## Try a new runnable control

```bash
.venv/bin/python experiment.py train --epochs 5 --long-epochs 15 --seed 7
.venv/bin/python experiment.py edit-control
.venv/bin/python experiment.py evaluate artifacts/submission.pt
```

This is the original automated derivative-free control, **not an autonomous agent run**. Training writes under `artifacts/`; the saved publication checkpoints remain in `checkpoints/`. The training/test isolation is procedural, not a security boundary. See `experiment.py --help`, `parity_study.py --help`, and the historical protocols before making a comparison.

## Inspect the edits

`edits.py` preserves the accepted fresh-agent formulas. Examples: a 3×3 dark-seam detector, geometric classifier readouts, first-layer filter cleanup, texture amplification, class-bias corrections and classifier spectral balancing. `history/reproduction_lab/programs/` retains all 50 candidate programs, including failures. `history/overnight_lab/` records the separate eight-hour investigation. The other historical labs preserve the earlier budget and feature experiments.

Historical cloud launch scripts and large activation/data caches are omitted. These historical programs are evidence, not an unattended end-to-end rerun command. Repeating agent discovery requires a fresh isolated editor, a fresh data protocol, and the tools described in each lab. Do not expose `checkpoints/epoch-15.pt`, final results, or the published edit programs to that editor.

Run contract checks with `.venv/bin/python -m unittest test_experiment test_parity_study`.
