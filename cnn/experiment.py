"""CPU Fashion-MNIST weight-editing prototype; author and solver commands are separate."""
import argparse
import copy
import gzip
import hashlib
import json
from pathlib import Path
import struct
import urllib.request

import numpy as np
import torch
from torch import nn

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
OUT = ROOT / "artifacts"
URL = "https://raw.githubusercontent.com/zalandoresearch/fashion-mnist/master/data/fashion/"
BUDGET = 64


class SmallCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 8, 3)
        self.conv2 = nn.Conv2d(8, 16, 3)
        self.head = nn.Linear(16 * 5 * 5, 10)

    def features(self, x):
        x = torch.nn.functional.max_pool2d(torch.relu(self.conv1(x)), 2)
        x = torch.nn.functional.max_pool2d(torch.relu(self.conv2(x)), 2)
        return x.flatten(1)

    def forward(self, x):
        return self.head(self.features(x))


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2) + "\n")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def get_data(split):
    DATA.mkdir(exist_ok=True)
    stem = "train" if split == "train" else "t10k"
    arrays = []
    for kind in ("images-idx3", "labels-idx1"):
        name = f"{stem}-{kind}-ubyte.gz"
        path = DATA / name
        if not path.exists():
            temporary = path.with_suffix(".download")
            urllib.request.urlretrieve(URL + name, temporary)
            temporary.replace(path)
        raw = gzip.decompress(path.read_bytes())
        magic, count = struct.unpack(">II", raw[:8])
        expected_count = 60000 if split == "train" else 10000
        if count != expected_count:
            raise ValueError("Unexpected dataset size")
        if kind.startswith("images"):
            if magic != 2051 or struct.unpack(">II", raw[8:16]) != (28, 28):
                raise ValueError("Invalid image IDX file")
            a = np.frombuffer(raw, np.uint8, offset=16).copy().reshape(count, 1, 28, 28)
            arrays.append(torch.from_numpy(a).float().div_(255))
        else:
            if magic != 2049 or len(raw) != count + 8:
                raise ValueError("Invalid label IDX file")
            arrays.append(torch.from_numpy(np.frombuffer(raw, np.uint8, offset=8).copy()).long())
    return arrays


def split_indices(y, seed=2026):
    rng = np.random.default_rng(seed)
    train, val = [], []
    for label in range(10):
        idx = rng.permutation(np.flatnonzero(y.numpy() == label))
        val.extend(idx[:500])
        train.extend(idx[500:])
    return torch.tensor(rng.permutation(train)), torch.tensor(rng.permutation(val))


@torch.inference_mode()
def predict(model, x):
    model.eval()
    return torch.cat([model(batch) for batch in x.split(512)])


def metrics(logits, y):
    return {"accuracy": float((logits.argmax(1) == y).float().mean()),
            "cross_entropy": float(nn.functional.cross_entropy(logits, y))}


def load_model(path):
    state = torch.load(path, map_location="cpu", weights_only=True)
    expected = SmallCNN().state_dict()
    if not isinstance(state, dict) or state.keys() != expected.keys():
        raise ValueError("Submission must contain exactly the fixed model's tensor keys")
    for key, ref in expected.items():
        value = state[key]
        if not isinstance(value, torch.Tensor) or value.shape != ref.shape or value.dtype != ref.dtype:
            raise ValueError(f"Invalid shape or dtype: {key}")
        if not torch.isfinite(value).all():
            raise ValueError(f"Non-finite values: {key}")
    model = SmallCNN()
    model.load_state_dict(state, strict=True)
    return model.eval()


def train(args):
    OUT.mkdir(exist_ok=True)
    if (OUT / "manifest.json").exists():
        raise RuntimeError("Existing run found. Use a fresh artifacts directory to create another task.")
    torch.manual_seed(args.seed)
    x, y = get_data("train")
    ti, vi = split_indices(y)
    torch.save({"x": x[vi], "y": y[vi]}, OUT / "validation.pt")
    # Preserve indices, allowing an author to audit data separation.
    torch.save({"train": ti, "validation": vi}, OUT / "split_indices.pt")
    xt, yt, xv, yv = x[ti], y[ti], x[vi], y[vi]
    model = SmallCNN()
    opt = torch.optim.Adam(model.parameters(), lr=0.001)
    history = []
    best_short, best_long = (-1., -float("inf")), (-1., -float("inf"))
    short_epoch = long_epoch = None
    for epoch in range(1, args.long_epochs + 1):
        model.train()
        order = torch.randperm(len(xt))
        for indices in order.split(256):
            opt.zero_grad(set_to_none=True)
            loss = nn.functional.cross_entropy(model(xt[indices]), yt[indices])
            loss.backward()
            opt.step()
        result = metrics(predict(model, xv), yv)
        score = (result["accuracy"], -result["cross_entropy"])
        if epoch <= args.epochs and score > best_short:
            best_short, short_epoch = score, epoch
            torch.save(model.state_dict(), OUT / "baseline.pt")
        if score > best_long:
            best_long, long_epoch = score, epoch
            torch.save(model.state_dict(), OUT / "longer_trained.pt")
        history.append({"epoch": epoch, **result})
        print(json.dumps(history[-1]), flush=True)
    manifest = {"dataset": "Fashion-MNIST", "seed": args.seed,
                "train_examples": len(ti), "validation_examples": len(vi),
                "baseline_epoch_limit": args.epochs, "longer_training_epoch_limit": args.long_epochs,
                "baseline_selected_epoch": short_epoch, "longer_selected_epoch": long_epoch,
                "parameters": sum(p.numel() for p in model.parameters()),
                "baseline_sha256": digest(OUT / "baseline.pt"),
                "longer_trained_sha256": digest(OUT / "longer_trained.pt"),
                "validation_sha256": digest(OUT / "validation.pt"),
                "training_data_sha256": {p.name: digest(p) for p in DATA.glob("train-*.gz")},
                "query_budget": BUDGET, "required_gain_pp": 0.5, "history": history}
    write_json(OUT / "manifest.json", manifest)
    print("Prepared baseline and longer-training control; no test images loaded.", flush=True)


def validation():
    manifest = json.loads((OUT / "manifest.json").read_text())
    if digest(OUT / "validation.pt") != manifest["validation_sha256"]:
        raise ValueError("Validation data changed")
    data = torch.load(OUT / "validation.pt", weights_only=True)
    return data["x"], data["y"]


def record_query(checkpoint, result):
    path = OUT / "queries.json"
    history = json.loads(path.read_text()) if path.exists() else []
    if len(history) >= BUDGET:
        raise RuntimeError("Validation query budget exhausted")
    history.append({"query": len(history) + 1, "checkpoint_sha256": digest(checkpoint), **result})
    write_json(path, history)
    return history[-1]


def check_budget():
    path = OUT / "queries.json"
    if path.exists() and len(json.loads(path.read_text())) >= BUDGET:
        raise RuntimeError("Validation query budget exhausted")


def probe(args):
    check_budget()
    model = load_model(args.checkpoint)
    x, y = validation()
    print(json.dumps(record_query(args.checkpoint, metrics(predict(model, x), y)), indent=2))


def edit_control(args):
    """Simple derivative-free control, NOT a demonstrated LLM weight-reasoning solver.

    Tune output biases and reweight the 16 feature channels in the linear head.
    Cached features are exactly equivalent to ordinary forwards for these edits.
    Every evaluated proposal, including the starting point, consumes one query.
    """
    if (OUT / "queries.json").exists():
        raise RuntimeError("Control expects a fresh query budget")
    model = load_model(OUT / "baseline.pt")
    x, y = validation()
    with torch.inference_mode():
        features = torch.cat([model.features(batch) for batch in x.split(512)])
    state = copy.deepcopy(model.state_dict())
    candidate_path = OUT / "candidate.pt"

    def assess(proposal):
        check_budget()
        torch.save(proposal, candidate_path)
        with torch.inference_mode():
            logits = nn.functional.linear(features, proposal["head.weight"], proposal["head.bias"])
        result = metrics(logits, y)
        record_query(candidate_path, result)
        return (result["accuracy"], -result["cross_entropy"])

    best = assess(state)
    starting_score = best
    # A fixed schedule declared before test-set access, not tuned on test results.
    proposals = [("bias", i, delta) for i in range(10) for delta in (-0.15, 0.15)]
    proposals += [("channel", i, scale) for i in range(16) for scale in (0.85, 1.15)]
    proposals += [("bias", i, -0.05) for i in range(10)]
    accepted = []
    for kind, index, value in proposals:
        proposal = copy.deepcopy(state)
        if kind == "bias":
            proposal["head.bias"][index] += value
        else:
            proposal["head.weight"][:, index * 25:(index + 1) * 25] *= value
        score = assess(proposal)
        if score > best:
            state, best = proposal, score
            accepted.append({"kind": kind, "index": index, "value": value,
                             "validation_accuracy": best[0]})
    torch.save(state, OUT / "submission.pt")
    # Independently check that the cached evaluation matches the full CNN.
    full = metrics(predict(load_model(OUT / "submission.pt"), x), y)
    if abs(full["accuracy"] - best[0]) > 1e-7:
        raise AssertionError("Cached-head and full-network predictions disagree")
    result = {"method": "derivative-free coordinate-search control",
              "baseline_validation_accuracy": starting_score[0],
              "candidate_validation_accuracy": best[0], "queries": 1 + len(proposals),
              "accepted_edits": accepted, "submission_sha256": digest(OUT / "submission.pt")}
    write_json(OUT / "edit_report.json", result)
    print(json.dumps(result, indent=2))


def evaluate(args):
    """Author-only, once per experiment. Freeze candidate before accessing test data."""
    lock = OUT / "test_lock.json"
    frozen = {"submission_sha256": digest(args.checkpoint),
              "baseline_sha256": digest(OUT / "baseline.pt"),
              "longer_trained_sha256": digest(OUT / "longer_trained.pt")}
    manifest = json.loads((OUT / "manifest.json").read_text())
    for key in ("baseline_sha256", "longer_trained_sha256"):
        if frozen[key] != manifest[key]:
            raise ValueError(f"Author checkpoint changed: {key}")
    if lock.exists() and json.loads(lock.read_text()) != frozen:
        raise RuntimeError("Test already opened for different weights. Start a new research protocol.")
    models = {"baseline": load_model(OUT / "baseline.pt"),
              "edited": load_model(args.checkpoint),
              "longer_trained": load_model(OUT / "longer_trained.pt")}
    write_json(lock, frozen)
    x, y = get_data("test")
    logits = {name: predict(model, x) for name, model in models.items()}
    scores = {name: metrics(value, y) for name, value in logits.items()}
    base_ok = (logits["baseline"].argmax(1) == y).numpy()
    edit_ok = (logits["edited"].argmax(1) == y).numpy()
    difference = edit_ok.astype(float) - base_ok.astype(float)
    rng = np.random.default_rng(1701)
    boot = [rng.choice(difference, len(difference), replace=True).mean() * 100 for _ in range(2000)]
    base_state, edit_state = models["baseline"].state_dict(), models["edited"].state_dict()
    changed = {k: int((v != edit_state[k]).sum()) for k, v in base_state.items()}
    gain = float(difference.mean() * 100)
    queries = OUT / "queries.json"
    query_count = len(json.loads(queries.read_text())) if queries.exists() else 0
    result = {"benchmark": "official Fashion-MNIST test split, clean images",
              "test_examples": len(y), "scores": scores,
              "gain_percentage_points": gain,
              "gain_95_percent_paired_bootstrap_ci_pp": np.quantile(boot, [.025, .975]).tolist(),
              "fixed_examples": int((edit_ok & ~base_ok).sum()),
              "regressed_examples": int((base_ok & ~edit_ok).sum()),
              "changed_parameters": changed, "total_parameters": manifest["parameters"],
              "validation_queries_recorded": query_count,
              "passes_provisional_task_threshold": gain >= manifest["required_gain_pp"] and query_count <= BUDGET,
              "beats_longer_training_control": scores["edited"]["accuracy"] > scores["longer_trained"]["accuracy"],
              "sota_claim": False, "frozen_checkpoints": frozen,
              "test_data_sha256": {p.name: digest(p) for p in DATA.glob("t10k-*.gz")},
              "limitations": ["One training seed; CI measures test-sample uncertainty only.",
                              "Local prototype: query counting and test isolation are not a security boundary.",
                              "No current state-of-the-art comparison has been established."]}
    write_json(OUT / "test_report.json", result)
    print(json.dumps(result, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--threads", type=int, default=4)
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("train", help="AUTHOR: train baseline and longer-training control")
    p.add_argument("--epochs", type=int, default=5)
    p.add_argument("--long-epochs", type=int, default=15)
    p.add_argument("--seed", type=int, default=7)
    p.set_defaults(fn=train)
    p = sub.add_parser("probe", help="SOLVER: evaluate one checkpoint on validation")
    p.add_argument("checkpoint", type=Path)
    p.set_defaults(fn=probe)
    p = sub.add_parser("edit-control", help="Run the supplied derivative-free control")
    p.set_defaults(fn=edit_control)
    p = sub.add_parser("evaluate", help="AUTHOR: freeze and evaluate on official test set")
    p.add_argument("checkpoint", type=Path)
    p.set_defaults(fn=evaluate)
    args = parser.parse_args()
    if args.command == "train" and not 1 <= args.epochs <= args.long_epochs:
        parser.error("Require 1 <= epochs <= long-epochs")
    torch.set_num_threads(args.threads)
    torch.use_deterministic_algorithms(True)
    args.fn(args)


if __name__ == "__main__":
    main()
