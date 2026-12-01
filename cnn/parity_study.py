"""Earlier-checkpoint parity study: structured edits, a refit diagnostic, final CNN.

Run prepare, edit, then evaluate. Evaluation freezes all candidates before test access.
The edit stage never loads final checkpoints or official test data.
"""
import os
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import argparse
import copy
import json
from pathlib import Path
import platform
import time

import numpy as np
import torch
from torch import nn

from experiment import SmallCNN, get_data, digest, write_json, load_model

EARLY_EPOCHS = (1, 3, 5)
SEEDS = (7, 19, 43)
FINAL_EPOCH = 15


def partition(y):
    rng = np.random.default_rng(901)
    groups = {"train": [], "feedback": [], "selection": []}
    for label in range(10):
        ids = rng.permutation(np.flatnonzero(y.numpy() == label))
        groups["feedback"].extend(ids[:500])
        groups["selection"].extend(ids[500:1000])
        groups["train"].extend(ids[1000:])
    return {k: torch.tensor(rng.permutation(v)) for k, v in groups.items()}


def cpu_state(model):
    return {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}


@torch.inference_mode()
def logits(model, x):
    model.eval()
    return torch.cat([model(b) for b in x.split(512)])


def score(z, y):
    return {"accuracy": float((z.argmax(1) == y).double().mean()),
            "cross_entropy": float(nn.functional.cross_entropy(z, y))}


def rank(result):
    return result["accuracy"], -result["cross_entropy"]


def prepare(args):
    root = args.out
    if (root / "protocol.json").exists():
        raise RuntimeError("Study already prepared; use a fresh output directory")
    root.mkdir(parents=True, exist_ok=True)
    x, y = get_data("train")
    ids = partition(y)
    torch.save(ids, root / "partitions.pt")
    for name in ("feedback", "selection"):
        torch.save({"x": x[ids[name]], "y": y[ids[name]]}, root / f"{name}.pt")
    xt, yt = x[ids["train"]].to(args.device), y[ids["train"]].to(args.device)
    xs, ys = x[ids["selection"]].to(args.device), y[ids["selection"]].to(args.device)
    protocol = {"seeds": list(SEEDS), "early_epochs": list(EARLY_EPOCHS),
                "final_epoch": FINAL_EPOCH, "train_examples": len(xt),
                "feedback_examples": len(ids["feedback"]), "selection_examples": len(xs),
                "method": "Two fixed sweeps of structured, direct, gradient-free edits",
                "selection": "Choose starting checkpoint or completed sweep 1/2 by selection accuracy",
                "diagnostic": "Ridge head refit; ordinary supervised fitting, not WSP",
                "near_parity_margin_pp": 0.5,
                "source_sha256": digest(Path(__file__)),
                "torch": torch.__version__, "numpy": np.__version__,
                "python": platform.python_version(), "device": args.device,
                "gpu": torch.cuda.get_device_name() if args.device == "cuda" else None,
                "data_sha256": {name: digest(root / f"{name}.pt") for name in ("feedback", "selection")},
                "checkpoint_sha256": {}, "training": {}}
    for seed in SEEDS:
        folder = root / f"seed-{seed}"
        folder.mkdir(exist_ok=True)
        torch.manual_seed(seed)
        model = SmallCNN().to(args.device)
        optimizer = torch.optim.Adam(model.parameters(), lr=.001)
        history = []
        started = time.monotonic()
        for epoch in range(1, FINAL_EPOCH + 1):
            model.train()
            # CPU RNG for comparable batch ordering on CPU and GPU.
            order = torch.randperm(len(xt))
            for batch in order.split(256):
                batch = batch.to(args.device)
                optimizer.zero_grad(set_to_none=True)
                loss = nn.functional.cross_entropy(model(xt[batch]), yt[batch])
                loss.backward()
                optimizer.step()
            result = score(logits(model, xs), ys)
            history.append({"epoch": epoch, **result})
            if epoch in (*EARLY_EPOCHS, FINAL_EPOCH):
                path = folder / f"epoch-{epoch}.pt"
                torch.save(cpu_state(model), path)
                protocol["checkpoint_sha256"][str(path.relative_to(root))] = digest(path)
            print(json.dumps({"stage": "train", "seed": seed, **history[-1]}), flush=True)
        protocol["training"][str(seed)] = {"history": history, "seconds": time.monotonic() - started}
    write_json(root / "protocol.json", protocol)


def operations():
    """Fixed schedule of interpretable edits, declared before this study's test access."""
    ops = []
    for step in (1., .5):
        sweep = []
        for i in range(10):
            for sign in (-1, 1):
                sweep.append(("head_bias", i, sign * .15 * step))
        for i in range(16):
            for sign in (-1, 1):
                sweep.append(("head_channel", i, 1 + sign * .15 * step))
        for layer, count in (("conv1", 8), ("conv2", 16)):
            for i in range(count):
                for sign in (-1, 1):
                    sweep.append((layer + "_bias", i, sign * .05 * step))
                    sweep.append((layer + "_gain", i, 1 + sign * .15 * step))
            for sign in (-1, 1):
                sweep.append((layer + "_smooth", 0, sign * .15 * step))
                sweep.append((layer + "_dc", 0, sign * .15 * step))
        for sign in (-1, 1):
            sweep.append(("head_smooth", 0, sign * .15 * step))
        for i in range(10):
            for sign in (-1, 1):
                sweep.append(("head_class", i, 1 + sign * .15 * step))
        # Four spatial directions: horizontal edge, vertical edge, Laplacian, DC.
        for i in range(8):
            for basis in range(4):
                for sign in (-1, 1):
                    sweep.append((f"conv1_basis_{basis}", i, sign * .15 * step))
        ops.append(sweep)
    return ops


def apply_edit(state, operation):
    new = {k: v.clone() for k, v in state.items()}
    kind, i, value = operation
    if kind == "head_bias":
        new["head.bias"][i] += value
    elif kind == "head_channel":
        new["head.weight"][:, i * 25:(i + 1) * 25] *= value
    elif kind == "head_class":
        new["head.weight"][i] *= value
    elif kind == "head_smooth":
        w = new["head.weight"].view(160, 1, 5, 5)
        smooth = nn.functional.avg_pool2d(w, 3, stride=1, padding=1, count_include_pad=False)
        new["head.weight"] = (w + value * (smooth - w)).reshape(10, 400)
    elif "_basis_" in kind:
        bases = torch.tensor([[[1, 0, -1], [2, 0, -2], [1, 0, -1]],
                              [[1, 2, 1], [0, 0, 0], [-1, -2, -1]],
                              [[0, 1, 0], [1, -4, 1], [0, 1, 0]],
                              [[1, 1, 1], [1, 1, 1], [1, 1, 1]]],
                             dtype=new["conv1.weight"].dtype, device=new["conv1.weight"].device)
        direction = bases[int(kind[-1])]
        direction = direction / direction.norm()
        w = new["conv1.weight"][i, 0]
        w.add_(value * w.norm() * direction)
    else:
        layer, op = kind.split("_")
        if op == "bias":
            new[layer + ".bias"][i] += value
        elif op == "gain":
            new[layer + ".weight"][i] *= value
            new[layer + ".bias"][i] *= value
        elif op == "dc":
            w = new[layer + ".weight"]
            w.add_(value * w.mean(dim=(-1, -2), keepdim=True))
        elif op == "smooth":
            w = new[layer + ".weight"]
            shape = w.shape
            smooth = nn.functional.avg_pool2d(w.reshape(-1, 1, 3, 3), 3, stride=1,
                                             padding=1, count_include_pad=False).reshape(shape)
            new[layer + ".weight"] = w + value * (smooth - w)
        else:
            raise ValueError(operation)
    return new


@torch.inference_mode()
def structured_edit(initial, xf, yf, xs, ys):
    # No training gradients, optimizer, final checkpoint, or test data in this function.
    model = SmallCNN().to(xf.device).eval()
    model.requires_grad_(False)
    state = {k: v.to(xf.device).clone() for k, v in initial.items()}
    model.load_state_dict(state)
    best_feedback = score(logits(model, xf), yf)
    best_selection = score(logits(model, xs), ys)
    selected = {k: v.cpu().clone() for k, v in state.items()}
    selected_sweep = 0
    trace = [{"sweep": 0, "feedback": best_feedback, "selection": best_selection}]
    accepted = []
    evaluations = 1
    started = time.monotonic()
    for sweep_index, sweep in enumerate(operations(), 1):
        for operation in sweep:
            candidate = apply_edit(state, operation)
            model.load_state_dict(candidate)
            result = score(logits(model, xf), yf)
            evaluations += 1
            if rank(result) > rank(best_feedback):
                state, best_feedback = candidate, result
                accepted.append({"sweep": sweep_index, "query": evaluations,
                                 "operation": operation, "feedback": result})
        model.load_state_dict(state)
        selection = score(logits(model, xs), ys)
        trace.append({"sweep": sweep_index, "feedback": best_feedback, "selection": selection})
        if rank(selection) > rank(best_selection):
            best_selection, selected_sweep = selection, sweep_index
            selected = cpu_state(model)
        print(json.dumps({"stage": "edit_sweep", "sweep": sweep_index,
                          "feedback_evaluations": evaluations, "selection": selection}), flush=True)
    return selected, {"trace": trace, "accepted": accepted, "selected_sweep": selected_sweep,
                      "feedback_evaluations": evaluations, "selection_evaluations": len(trace),
                      "seconds": time.monotonic() - started}


@torch.inference_mode()
def head_refit(initial, xf, yf, xs, ys):
    """Diagnostic supervised ridge fitting, explicitly NOT the WSP arm."""
    started = time.monotonic()
    model = SmallCNN().to(xf.device).eval()
    model.load_state_dict(initial)
    f = torch.cat([model.features(b) for b in xf.split(512)]).double()
    s = torch.cat([model.features(b) for b in xs.split(512)]).double()
    mean, std = f.mean(0), f.std(0).clamp_min(.01)
    a = torch.cat([(f - mean) / std, torch.ones(len(f), 1, device=f.device)], 1)
    targets = nn.functional.one_hot(yf, 10).double()
    gram, rhs = a.T @ a, a.T @ targets
    regularizer = torch.eye(401, dtype=torch.float64, device=f.device)
    regularizer[-1, -1] = 0
    best_state = copy.deepcopy(initial)
    best = score(logits(model, xs), ys)
    trace = [{"ridge_lambda": None, "selection": best}]
    chosen = None
    for strength in (.1, 1., 10., 100.):
        fitted = torch.linalg.solve(gram + strength * regularizer, rhs)
        weight = (fitted[:-1] / std[:, None]).T.float()
        bias = (fitted[-1] - (mean / std) @ fitted[:-1]).float()
        candidate = copy.deepcopy(initial)
        candidate["head.weight"] = weight.cpu()
        candidate["head.bias"] = bias.cpu()
        model.load_state_dict(candidate)
        result = score(logits(model, xs), ys)
        trace.append({"ridge_lambda": strength, "selection": result})
        if rank(result) > rank(best):
            best, best_state, chosen = result, candidate, strength
    return best_state, {"method": "supervised ridge head refit (not WSP)", "selected_lambda": chosen,
                        "trace": trace, "seconds": time.monotonic() - started}


def editing(args):
    root = args.out
    protocol = json.loads((root / "protocol.json").read_text())
    if (root / "edits.json").exists():
        raise RuntimeError("Edits already completed; preserve this experiment")
    data = {}
    for name in ("feedback", "selection"):
        if digest(root / f"{name}.pt") != protocol["data_sha256"][name]:
            raise ValueError("Feedback or selection data changed")
        d = torch.load(root / f"{name}.pt", weights_only=True)
        data[name] = d["x"].to(args.device), d["y"].to(args.device)
    runs = []
    for seed in protocol["seeds"]:
        for epoch in protocol["early_epochs"]:
            folder = root / f"seed-{seed}"
            initial_path = folder / f"epoch-{epoch}.pt"
            if digest(initial_path) != protocol["checkpoint_sha256"][str(initial_path.relative_to(root))]:
                raise ValueError("Starting checkpoint changed")
            initial = load_model(initial_path).state_dict()
            print(json.dumps({"stage": "editing", "seed": seed, "epoch": epoch}), flush=True)
            edited, edit_trace = structured_edit(initial, *data["feedback"], *data["selection"])
            torch.save(edited, folder / f"edited-{epoch}.pt")
            refitted, fit_trace = head_refit(initial, *data["feedback"], *data["selection"])
            torch.save(refitted, folder / f"refit-{epoch}.pt")
            run = {"seed": seed, "early_epoch": epoch, "edit": edit_trace, "head_refit": fit_trace}
            runs.append(run)
            write_json(root / "edit_progress.json", runs)
    write_json(root / "edits.json", runs)


def comparison(early_ok, candidate_ok, final_ok):
    before = float(early_ok.mean() * 100)
    after = float(candidate_ok.mean() * 100)
    target = float(final_ok.mean() * 100)
    gap = target - before
    delta = candidate_ok.astype(float) - final_ok.astype(float)
    rng = np.random.default_rng(8001)
    boot = [rng.choice(delta, len(delta), replace=True).mean() * 100 for _ in range(2000)]
    interval = np.quantile(boot, [.025, .975]).tolist()
    return {"early_accuracy_pct": before, "candidate_accuracy_pct": after, "final_accuracy_pct": target,
            "gain_pp": after - before, "remaining_gap_pp": target - after,
            "gap_closed_pct": 100 * (after - before) / gap if gap > 0 else None,
            "candidate_minus_final_ci95_pp": interval,
            "within_half_point_on_observed_accuracy": target - after <= .5,
            "ci_supports_half_point_noninferiority": interval[0] >= -.5,
            "prediction_correctness_disagreements": int(np.count_nonzero(candidate_ok != final_ok))}


def evaluate(args):
    root = args.out
    protocol = json.loads((root / "protocol.json").read_text())
    if not (root / "edits.json").exists():
        raise RuntimeError("Complete and freeze all edits before evaluation")
    paths = sorted(root.glob("seed-*/*.pt"))
    hashes = {str(p.relative_to(root)): digest(p) for p in paths}
    for key, value in protocol["checkpoint_sha256"].items():
        if hashes.get(key) != value:
            raise ValueError("Author checkpoint changed")
    lock = root / "test_lock.json"
    if lock.exists() and json.loads(lock.read_text()) != hashes:
        raise RuntimeError("Test already evaluated with different checkpoints")
    write_json(lock, hashes)
    x, y = get_data("test")
    x, y = x.to(args.device), y.to(args.device)
    runs = []
    for seed in protocol["seeds"]:
        folder = root / f"seed-{seed}"
        final = logits(load_model(folder / f"epoch-{protocol['final_epoch']}.pt").to(args.device), x)
        final_ok = (final.argmax(1) == y).cpu().numpy()
        for epoch in protocol["early_epochs"]:
            early = logits(load_model(folder / f"epoch-{epoch}.pt").to(args.device), x)
            early_ok = (early.argmax(1) == y).cpu().numpy()
            for method in ("edited", "refit"):
                path = folder / f"{method}-{epoch}.pt"
                candidate = load_model(path).to(args.device)
                z = logits(candidate, x)
                ok = (z.argmax(1) == y).cpu().numpy()
                initial = load_model(folder / f"epoch-{epoch}.pt").state_dict()
                changed = {k: int((v.cpu() != initial[k]).sum()) for k, v in candidate.state_dict().items()}
                run = {"seed": seed, "early_epoch": epoch, "method": method,
                       **comparison(early_ok, ok, final_ok), "changed_parameters": changed,
                       "prediction_agreement_with_final_pct": float((z.argmax(1) == final.argmax(1)).double().mean() * 100)}
                runs.append(run)
                print(json.dumps({"stage": "test", **run}), flush=True)
    summary = []
    for epoch in protocol["early_epochs"]:
        for method in ("edited", "refit"):
            group = [r for r in runs if r["early_epoch"] == epoch and r["method"] == method]
            keys = ("early_accuracy_pct", "candidate_accuracy_pct", "final_accuracy_pct", "gain_pp", "remaining_gap_pp")
            row = {"early_epoch": epoch, "method": method, "seeds": len(group)}
            for k in keys:
                row[k] = float(np.mean([r[k] for r in group]))
                row[k + "_seed_sd"] = float(np.std([r[k] for r in group], ddof=1))
            initial_gap = row["final_accuracy_pct"] - row["early_accuracy_pct"]
            row["gap_closed_pct"] = 100 * row["gain_pp"] / initial_gap if initial_gap > 0 else None
            summary.append(row)
    report = {"protocol": protocol, "summary": summary, "runs": runs,
              "checkpoint_hashes": hashes, "edits": json.loads((root / "edits.json").read_text()),
              "limitations": ["Structured search authored by the assistant, not a hosted autonomous LLM solver trial.",
                              "Ridge head refitting is ordinary supervised fitting, not weight-space programming.",
                              "Official test set was used in the previous study; this is a follow-up benchmark experiment.",
                              "All candidates in this study were frozen before its test evaluation; no test-driven retuning.",
                              "Three training seeds; per-run confidence intervals measure paired test-sample uncertainty.",
                              "Feedback/search compute is not matched to gradient-training compute."]}
    write_json(root / "report.json", report)
    print(json.dumps({"summary": summary}, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("prepare", "edit", "evaluate"))
    parser.add_argument("--out", type=Path, default=Path("artifacts/parity-study"))
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    {"prepare": prepare, "edit": editing, "evaluate": evaluate}[args.stage](args)


if __name__ == "__main__":
    main()
