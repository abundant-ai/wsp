# Weight-space programming: experiments and reproduction

We asked agents to edit existing neural-network weights without gradient training. This repository includes the successful edits, failed approaches, evaluation trajectories, and the controls that qualify the results.

| Experiment | Main finding | Details and reproduction |
|---|---|---|
| Fashion-MNIST CNN | Eight-hour run: reserved holdout 83.20% → 83.90%; epoch-15 reference 87.10%. | [CNN](cnn/) |
| Car on a ramp | Fresh one-shot controller: 0/1,024 → 1,024/1,024 nominal successes; 0/256 with an initially leftward velocity. | [Car](car/) |
| Qwen3.5-0.8B / GSM8K | Thinking mode 85/256 → 120/256; unedited nonthinking protocol 123/256. All 53 rescues originally hit the token limit. | [Language models](language-models/) |
| Qwen / Reasoning Gym | Old GSM patch regressed 87/256 → 76/256; a fresh edit reached 104/256. | [Language models](language-models/) |
| Gemma 3 1B IT | 235/510 → 237/510; no convincing improvement, with no-op and longer-output controls. | [Language models](language-models/) |

![Experiment pipeline](brief/figures/02_pipeline.png)

## Start here

- [Visual brief (PDF)](brief/weight-space-programming-visual-brief.pdf), [14 figures](brief/figures/), and [detailed experiment ledger](brief/NOTES.txt).
- [What an agent could see, and what that means](DISCLOSURES.md).
- [Reproduction levels and limitations](REPRODUCIBILITY.md).
- [Publication verification](VALIDATION.txt) and [file manifest](MANIFEST.json).

Quick checks of the archived evidence need no model download or GPU:

```bash
python3 verify_manifest.py
python3 language-models/audit.py
```

The CNN and car directories provide CPU replay checks. Language-model evaluation requires a CUDA environment and separately downloaded model checkpoints; Gemma requires authorized Hugging Face access. No command automatically rents a GPU.

## Reading the evidence

`cnn/history/` contains historical agent programs and investigation logs, including rejected edits. These depend on the original lab harness and are archival; use the documented replay entry points for portable execution. The published CNN test sets were reused across follow-ups; this was exploratory research.

`car/editor/` contains the exact two editor packets and replies. `car/recorded/` contains episode outcomes and representative simulator traces. The task is a car-ramp scene, **not CartPole**.

`language-models/*_lab/recorded/` contains full generated responses and token IDs for the recorded development and final evaluation runs. The editor's research logs and programs are preserved; this is not a complete exported editor conversation. The fixed questions are now public and must not be treated as secret test data in a new discovery run.

The CNN initial control compared epoch 5 with epoch 15. The parity study used epochs 1/3/5 against epoch 15. The main agent runs started at epoch 3 and compared against epoch 15. There is no epoch-30 comparison in this archive.

## Provenance and licensing

These are our saved runs inspired by [Sparks of Weight-Space Programming](https://rikiyat.github.io/blog/weight-space-programming/), not the paper's reported scores. The car evaluator was reconstructed from a pinned Kinetix version. The Qwen GSM8K experiment is not an exact reproduction of a MATH500 evaluation.

New project code is MIT licensed. Third-party notices and dataset/model terms are described in [ATTRIBUTION.md](ATTRIBUTION.md); those terms take precedence for their respective content. Base language-model weights and full replacement embedding matrices are not bundled. Cloud credentials, provider connection records, and large activation caches are excluded. Historical files may refer to these intentionally omitted local paths.

## Updating this archive

After staging intentional changes, run `python3 verify_manifest.py --write`, stage `MANIFEST.json`, and run the checks. The publication manifest covers this export; historical source hashes refer to the original workspace. `brief/verify.py` checks plotted numbers and figure completeness; optional `--source-root` verifies historical source identities when that workspace is available.
