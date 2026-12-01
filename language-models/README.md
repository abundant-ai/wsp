# Language-model weight editing

Experiments: Qwen3.5-0.8B on GSM8K; old-patch transfer and a fresh edit on Reasoning Gym; a fresh Gemma 3 1B IT investigation. The Qwen model is **Qwen/Qwen3.5-0.8B**, not Qwen3-0.6B. Each lab's `pins.json` fixes its model revision.

## Audit recorded evidence without a GPU

```bash
python3 audit.py
python3 inspect_trace.py qwen --id gsm8k_test_260
```

`inspect_trace.py --help` explains listing IDs and choosing an arm. Full text and token IDs are stored in compressed JSON batches under `*_lab/recorded/test/`; development responses are under `recorded/development/`. All outcomes, including regressions, are included. Research logs and authored programs are under `programs/`. We have not included a complete editor conversation export; do not describe the research logs as one.

| Experiment | Original | Edited | Control |
|---|---:|---:|---:|
| GSM8K, 256 questions, 32768 tokens | 85 | 120 | Original nonthinking 123 |
| Gym, 256 questions, 8192 tokens | 87 | 104 | Old GSM edit 76; nonthinking 70 |
| Gemma, 510 questions, 8192 tokens | 235 | 237 | Byte-identical no-op 235 |

Gemma's longer 96-question evaluation scored 41 in every arm. The old Qwen patch regressed on Gym. These controls are part of the result, not optional exclusions.

## Replay an edit and evaluate locally on a CUDA GPU

Use Python 3.12 and a CUDA environment compatible with the historical vLLM stack. The recorded runs used a 48 GB-class GPU. Long generation can take hours; test a small subset first. No cloud account or provisioner is required.

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements-gpu.txt
.venv/bin/python run.py qwen --prepare
.venv/bin/python run.py qwen --arm base_thinking --limit 4 --output outputs/qwen-smoke-base
.venv/bin/python run.py qwen --arm edited_thinking --limit 4 --output outputs/qwen-smoke-edit
```

Omit `--limit` for the fixed full test subset. Run `base_nonthinking` as well. For Gym, replace `qwen` with `gym`; available arms include `legacy_thinking`. Gemma uses `gemma` and arms `original`, `noop`, `edited`.

Gemma preparation requires accepted access to [google/gemma-3-1b-it](https://huggingface.co/google/gemma-3-1b-it) and a local `hf auth login`. Never put a token in a command, commit, or issue. The preparation command downloads the official pinned model; gated weights are not redistributed here.

`run.py --help` lists arm/budget options. Default budgets match primary evaluations. `--budget 32768` selects the predetermined 64-question Gym subset; `--budget 28672` selects the 96-question Gemma subset. The GSM subset stays at 256. Preserve ordering and batching when comparing to archived results. A smoke subset is not a reproduction of the full reported score.

`replay_patch.py` implements the recorded formulas. Qwen GSM uses compact fit-derived rank-one vectors; Gym edits five tied embedding rows; Gemma computes its two-row semantic contrast from the authorized base model. Replayed tensors must match archived tensor hashes. Full replacement matrices are generated locally. The Gemma no-op checkpoint is checked for identity with the original.

## Methods and limitations

The original `*_lab/generate.py` files preserve the final evaluation implementations. Gemma uses corrected native chat token IDs (no duplicate BOS). Qwen nonthinking changes sampling as well as mode. BF16 kernels, versions, batching and sampling can alter responses. CPU checks validate saved evidence and formulas; a fresh GPU evaluation is a separate reproduction step.

The agents received substantial guidance: repeated-text/completion measurements and AHA-derived MLP/loop helpers. No AHA solver or reference edit was supplied. Inspect the exact `PROMPT.txt`, `ENVIRONMENT.txt`, protocols and support code. We report guided agent-authored edits, not discovery from a neutral interface. Gemma's pre-correction diagnostic outputs are retained as history and are not valid final results.

## Rerun agent discovery

The archived programs document the investigation; replaying them is not a new agent run. Create a separate sandbox containing only that lab's permitted inputs and tools. Exclude `test.json`, `recorded/`, recipes, result reports, and previous agent programs. Supply a new editing deadline and independent post-freeze evaluator. Original remote provisioning is intentionally omitted. New agent/model versions and new examples may produce different hypotheses and scores.

See each lab's protocol for feedback budgets, selection, and exclusions. Test subsets are public here for auditing and should be replaced for new discovery claims. Base model licenses apply to reconstructed artifacts; upstream helper licenses remain in `support/`.
