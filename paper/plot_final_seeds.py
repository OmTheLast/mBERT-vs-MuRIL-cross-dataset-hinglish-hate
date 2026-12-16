"""Plot all final test runs, including one-class checkpoints."""
from pathlib import Path
import shutil

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
data = pd.read_csv(ROOT / "results/matched_v2/final_test_per_run.csv")
fig, axes = plt.subplots(1, 3, figsize=(9, 3.4), sharey=True, layout="constrained")
for ax, scope in zip(axes, ["Kaggle", "CM", "THAR"]):
    subset = data[(data.scope == scope) & data.model.isin(["mbert", "muril"])]
    assert len(subset) == 10
    pairs = subset.pivot(index="seed", columns="model", values="f1_macro")
    for y, seed in enumerate(["7", "13", "42", "73", "97"]):
        a, b = pairs.loc[seed, ["mbert", "muril"]] * 100
        ax.plot([a, b], [y, y], color="#9CA5AF", lw=1.4)
        ax.plot(a, y, "o", color="#166394", ms=7, label="mBERT" if not y else None)
        ax.plot(b, y, "D", color="#AE461A", ms=6, label="MuRIL" if not y else None)
    ax.set(title=scope, xlim=(34, 83), xticks=[40, 50, 60, 70, 80],
           ylim=(4.6, -.6), yticks=range(5), yticklabels=["7", "13", "42", "73", "97"])
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0, pad=5)
    ax.grid(axis="x", color="#E1E4E8")
    ax.set_axisbelow(True)
axes[0].set_ylabel("Training seed")
fig.supxlabel("Held-out macro F1 (%)", fontsize=11)
fig.legend(*axes[0].get_legend_handles_labels(), loc="outside upper center",
           ncol=2, frameon=False)
dest = ROOT / "results/result_analysis/final_seed_pairs.png"
fig.savefig(dest, dpi=230)
shutil.copyfile(dest, ROOT / "paper/figures" / dest.name)
