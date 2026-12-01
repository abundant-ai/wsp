"""Render the frozen checkpoint-parity results; bars show variation across seeds."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def main():
    root = Path(__file__).resolve().parent
    report = json.loads((root / "results/parity-study.json").read_text())
    rows = {(r["early_epoch"], r["method"]): r for r in report["summary"]}
    final = rows[1, "edited"]["final_accuracy_pct"]
    fig, ax = plt.subplots(figsize=(10, 5.2), layout="constrained")
    ax.set_facecolor("#f8fafc")
    ax.axvspan(final - .5, final + .5, color="#16a34a", alpha=.10)
    ax.axvline(final, color="#15803d", linewidth=1.8, linestyle="--",
               label=f"Epoch-15 reference: {final:.2f}%")
    series = [(-.20, "Starting checkpoint", "#64748b", "o", "edited", "early_accuracy_pct"),
              (0., "Direct structured edits", "#2563eb", "o", "edited", "candidate_accuracy_pct"),
              (.20, "Supervised head refit (not WSP)", "#a855f7", "D", "refit", "candidate_accuracy_pct")]
    for offset, label, color, marker, method, key in series:
        values = [rows[epoch, method][key] for epoch in (1, 3, 5)]
        spread = [rows[epoch, method][key + "_seed_sd"] for epoch in (1, 3, 5)]
        ys = [i + offset for i in range(3)]
        ax.errorbar(values, ys, xerr=spread, fmt=marker, markersize=7, color=color,
                    capsize=3, linewidth=1.4, label=label)
        for value, y in zip(values, ys):
            ax.annotate(f"{value:.2f}%", (value, y), xytext=(0, -15),
                        textcoords="offset points", ha="center", fontsize=9, color=color)
    ax.set_yticks(range(3), ["After 1 epoch", "After 3 epochs", "After 5 epochs"])
    ax.set_ylim(2.55, -.55)
    ax.set_xlim(72, 89)
    ax.set_xlabel("Official Fashion-MNIST test accuracy (%)")
    ax.set_title("How much of the gap to a later CNN can weight edits recover?", loc="left", pad=16)
    ax.grid(axis="x", color="#cbd5e1", alpha=.6)
    ax.set_axisbelow(True)
    ax.spines[["top", "right", "left"]].set_visible(False)
    handles, labels = ax.get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncol=2, frameon=False, fontsize=9)
    fig.suptitle("Means across 3 seeds; error bars show seed standard deviation, not confidence intervals.",
                 fontsize=10, y=1.04, color="#475569")
    for extension in ("png", "svg"):
        fig.savefig(root / f"results/parity-study.{extension}", dpi=180, bbox_inches="tight")


if __name__ == "__main__":
    main()
