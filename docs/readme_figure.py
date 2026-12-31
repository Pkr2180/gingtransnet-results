"""Draw docs/readme_figure.png from v4_results/metrics.json (no model is re-run)."""
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": "#999999", "text.color": "#191919", "axes.labelcolor": "#444444",
                     "xtick.color": "#444444", "ytick.color": "#191919", "svg.fonttype": "none"})
BLUE, GREY = "#257de0", "#8a8a8a"
ROOT = Path(__file__).resolve().parents[1]

m = json.loads((ROOT / "v4_results/metrics.json").read_text(encoding="utf-8"))
models = [("convnext", "ConvNeXt-Tiny, fine-tuned"), ("dino_ordinal", "DINOv2 probe, frozen"), ("gt_full", "Hybrid transformer (proposed)")]
fig, ax = plt.subplots(figsize=(8.6, 3.0))
for i, (k, n) in enumerate(models):
    c = BLUE if i == 0 else GREY
    seeds = [v["qwk"] for s, v in m["per_seed"].items() if s.rsplit("_s", 1)[0] == k]
    assert len(seeds) == 5
    mean = m["summary"][k]["qwk"][0]
    ax.plot(seeds, [i] * 5, "o", color=c, ms=8, mec="white", mew=1.5, alpha=0.75)
    ax.plot([mean] * 2, [i - 0.28, i + 0.28], color=c, lw=3, solid_capstyle="round")
    ax.text(0.632, i, f"mean {mean:.3f}", va="center", fontsize=10)
ax.set_yticks(range(3), [n for _, n in models])
ax.set_ylim(2.5, -0.5)
ax.set_xlim(0.4, 0.63)
ax.set_xlabel("Agreement with examiners (quadratic weighted kappa), one dot per seed")
ax.set_title("The standard network did best", loc="left", fontsize=12, fontweight="bold")
ax.grid(axis="x", color="#e8e8e8")
ax.set_axisbelow(True)
ax.tick_params(length=0)
fig.tight_layout()
fig.savefig(ROOT / "docs/readme_figure.png", dpi=170, facecolor="white", bbox_inches="tight")
