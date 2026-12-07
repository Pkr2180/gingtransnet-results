"""Build every figure and table for GingTransNet v2 from the cross-validated
out-of-fold predictions.

Input  : v2_results/oof_<arm>.npz + v2_results/run_manifest.json
         (fetch with: modal volume get gingtransnet-vol /outputs/v2 ./v2_results)
Output : v2_results/tables/*.csv + *.tex , v2_results/figures/*.png (300 dpi)

Nothing here is typed by hand -- every number is computed from the npz arrays,
and every table is written straight from the same DataFrame that the LaTeX is
rendered from.

    python build_v2_results.py
"""
from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path

import warnings

import matplotlib
import numpy as np
import pandas as pd

# bootstrap resamples can omit a rare class; boot_ci already drops those draws
warnings.filterwarnings("ignore", message="Only one class is present")

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from sklearn.metrics import (cohen_kappa_score, confusion_matrix, matthews_corrcoef,
                             precision_recall_fscore_support, roc_auc_score, roc_curve)

ROOT = Path(__file__).resolve().parent
RES = ROOT / "v2_results"
TAB = RES / "tables"
FIG = RES / "figures"

CLASS_NAMES = ["No gingival inflammation", "Gingivitis / mild", "Periodontitis / severe"]
CLASS_SHORT = ["G0 none", "G1 gingivitis", "G2 periodontitis"]

# ── Palette ──────────────────────────────────────────────────────────────────
# Categorical slots (validated with the dataviz validator, light surface #fcfcfb):
#   2-slot source palette passes all-pairs; 4-slot arm palette passes adjacent
#   pairs with a contrast WARN on aqua, which the direct value labels on every
#   bar discharge (relief rule).
C_SOURCE = {"A": "#2a78d6", "B": "#eb6834"}
C_ARM = ["#2a78d6", "#eb6834", "#1baf7a", "#4a3aa7"]
# Ordinal severity is a magnitude, so it gets one hue light->dark, not 3 hues.
C_GRADE = ["#9ecae1", "#4292c6", "#08519c"]
INK = "#0b0b0b"
INK2 = "#52514e"
GRID = "#d8d8d4"

plt.rcParams.update({
    "figure.dpi": 300, "savefig.dpi": 300, "savefig.bbox": "tight",
    "font.size": 8, "axes.titlesize": 9, "axes.labelsize": 8,
    "axes.edgecolor": GRID, "axes.linewidth": 0.8, "axes.labelcolor": INK,
    "xtick.color": INK2, "ytick.color": INK2, "text.color": INK,
    "axes.spines.top": False, "axes.spines.right": False,
    "legend.frameon": False, "figure.facecolor": "white",
})

RNG = np.random.default_rng(0)


# ── helpers ──────────────────────────────────────────────────────────────────
def boot_ci(fn, *arrays, n=2000):
    m = len(arrays[0])
    vals = []
    for _ in range(n):
        i = RNG.integers(0, m, m)
        try:
            v = fn(*[a[i] for a in arrays])
        except ValueError:
            continue
        if v == v:
            vals.append(v)
    if not vals:
        return float("nan"), float("nan")
    return tuple(float(x) for x in np.percentile(vals, [2.5, 97.5]))


def fmt_ci(v, lo, hi, d=3):
    return f"{v:.{d}f} ({lo:.{d}f}\u2013{hi:.{d}f})"


def ordinal_preds(probs):
    """Declared decision rule for the whole study: argmax of the class probabilities.

    One rule for every head and both studies, so an ablation compares heads rather
    than decision rules. (This builder previously used the CORAL cumulative-threshold
    rule while Study 2 used argmax; the threshold rule is now reported only as a
    sensitivity analysis in build_manuscript_data.py.)"""
    return probs.argmax(1).astype(int)


def write_table(df, name, caption):
    TAB.mkdir(parents=True, exist_ok=True)
    df.to_csv(TAB / f"{name}.csv", index=False)
    with open(TAB / f"{name}.tex", "w", encoding="utf-8") as f:
        f.write("\\begin{table}[htbp]\n\\centering\n")
        f.write(f"\\caption{{{caption}}}\n\\label{{tab:{name}}}\n")
        f.write(df.to_latex(index=False, escape=True, column_format="l" * len(df.columns)))
        f.write("\\end{table}\n")
    print(f"  {name}.csv / .tex  ({len(df)} rows)")


# Source-A class folders. The stored `subclass` field in runs before 2026-09-08 was
# mis-parsed for the Caries images (`_jpeg.rf.` not `_jpg.rf.`), so the subclass is
# recomputed here from the filename, which is always correct.
SOURCE_A_FOLDERS = [
    "Tooth Discoloration_Tooth_Discoloration",
    "Mouth Ulcer_Mouth_Ulcer",
    "Caries_caries",
    "Gingivitis",
    "Calculus",
    "hypodontia",
]


def subclass_from_filename(fn, source):
    if source != "A":
        return "gum (source B)"
    stem = re.sub(r"^(train|valid|test)_", "", str(fn))
    for folder in SOURCE_A_FOLDERS:
        if stem.startswith(folder):
            return folder.split("_")[0].strip().lower()
    return "unknown"


def load_arm(arm):
    p = RES / f"oof_{arm}.npz"
    if not p.exists():
        return None
    d = np.load(p, allow_pickle=True)
    return {k: d[k] for k in d.files}


# ── main ─────────────────────────────────────────────────────────────────────
def main():
    manifest = json.loads((RES / "run_manifest.json").read_text(encoding="utf-8"))
    arms = [a for a in ("full", "softmax_ce", "no_moco", "no_hsv")
            if (RES / f"oof_{a}.npz").exists()]
    if "full" not in arms:
        raise SystemExit("oof_full.npz missing -- fetch the run first.")
    print(f"arms present: {arms}")
    FIG.mkdir(parents=True, exist_ok=True)

    D = load_arm("full")
    y = D["labels"].astype(int)
    src = D["source"].astype(str)
    fnames = D["filename"].astype(str)
    sub = np.array([subclass_from_filename(f, s_)
                    for f, s_ in zip(fnames, D["source"].astype(str))])
    fold = D["fold"].astype(int)
    probs = D["probs"]
    cov = D["covered"].astype(bool)

    # every analysis is on the out-of-fold set
    y, src, sub, fold, probs = y[cov], src[cov], sub[cov], fold[cov], probs[cov]
    pred = ordinal_preds(probs)
    print(f"out-of-fold predictions: {cov.sum()}/{len(cov)}")

    # ── T1 dataset composition + provenance ─────────────────────────────────
    rows = []
    for s in ("A", "B"):
        m = src == s
        ds = manifest["datasets"][s]
        for k in (0, 1, 2):
            n = int(((y == k) & m).sum())
            if n:
                rows.append({"Source": f"{s}: {ds['name']}", "Roboflow ID": ds["roboflow"],
                             "Version": ds["version"], "Grade": CLASS_SHORT[k], "N": n})
    t1 = pd.DataFrame(rows)
    write_table(t1, "T1_dataset_composition",
                "Pooled dataset composition by source and ordinal grade, with resolved "
                "Roboflow provenance. Source A contains no healthy images: its grade-0 "
                "class is five non-gingival dental conditions.")

    # ── T2 cross-validated performance, overall and by source ───────────────
    def metric_block(mask, label):
        yy, pp, pr = y[mask], probs[mask], pred[mask]
        row = {"Stratum": label, "N": int(mask.sum())}
        aucs = []
        for k in range(3):
            b = (yy == k).astype(int)
            if len(np.unique(b)) < 2:
                row[CLASS_SHORT[k] + " AUC"] = "n/a"
                continue
            a = roc_auc_score(b, pp[:, k])
            lo, hi = boot_ci(lambda u, v: roc_auc_score(u, v), b, pp[:, k])
            row[CLASS_SHORT[k] + " AUC"] = fmt_ci(a, lo, hi)
            aucs.append(a)
        row["Macro AUC"] = f"{np.mean(aucs):.3f}" if aucs else "n/a"
        yb = (yy > 0).astype(int)
        if len(np.unique(yb)) == 2:
            sc = pp[:, 1] + pp[:, 2]
            a = roc_auc_score(yb, sc)
            lo, hi = boot_ci(lambda u, v: roc_auc_score(u, v), yb, sc)
            row["Any-inflammation AUC"] = fmt_ci(a, lo, hi)
        else:
            row["Any-inflammation AUC"] = "n/a"
        row["QWK"] = f"{cohen_kappa_score(yy, pr, weights='quadratic'):.3f}"
        row["MCC"] = f"{matthews_corrcoef(yy, pr):.3f}"
        row["Ordinal MAE"] = f"{np.mean(np.abs(pr - yy)):.3f}"
        return row

    t2 = pd.DataFrame([metric_block(np.ones(len(y), bool), "All (pooled)"),
                       metric_block(src == "A", "Source A only"),
                       metric_block(src == "B", "Source B only")])
    write_table(t2, "T2_cv_performance",
                "Cross-validated out-of-fold performance (5-fold stratified group CV), "
                "overall and decomposed by source. 95\\% CIs are 2000-sample bootstraps.")

    # ── T3 per-class precision / recall / F1 ────────────────────────────────
    p_, r_, f_, s_ = precision_recall_fscore_support(y, pred, labels=[0, 1, 2], zero_division=0)
    rows = []
    for k in range(3):
        rec_lo, rec_hi = boot_ci(
            lambda a, b: precision_recall_fscore_support(
                a, b, labels=[k], zero_division=0)[1][0], y, pred)
        rows.append({"Grade": CLASS_NAMES[k], "Precision": f"{p_[k]:.3f}",
                     "Recall": fmt_ci(r_[k], rec_lo, rec_hi), "F1": f"{f_[k]:.3f}",
                     "Support": int(s_[k])})
    write_table(pd.DataFrame(rows), "T3_per_class",
                "Out-of-fold per-class precision, recall (with bootstrap CI) and F1.")

    # ── T4 source-confounding check (the v1 failure mode) ───────────────────
    sev_score = probs[:, 2]
    b_mask = src == "B"
    rows = [{"Quantity": "Grade-2 AUC, pooled across sources",
             "Value": fmt_ci(roc_auc_score((y == 2).astype(int), sev_score),
                             *boot_ci(lambda a, b: roc_auc_score(a, b),
                                      (y == 2).astype(int), sev_score)),
             "Reads as": "optimistic if source predicts grade"},
            {"Quantity": "Grade-2 AUC, within source B only",
             "Value": fmt_ci(roc_auc_score((y[b_mask] == 2).astype(int), sev_score[b_mask]),
                             *boot_ci(lambda a, b: roc_auc_score(a, b),
                                      (y[b_mask] == 2).astype(int), sev_score[b_mask])),
             "Reads as": "the honest severity signal"},
            {"Quantity": "Source A vs B AUC from the same score",
             "Value": fmt_ci(roc_auc_score(b_mask.astype(int), sev_score),
                             *boot_ci(lambda a, b: roc_auc_score(a, b),
                                      b_mask.astype(int), sev_score)),
             "Reads as": "0.5 = no source confounding"}]
    write_table(pd.DataFrame(rows), "T4_source_confounding",
                "Source-confounding check. The pooled grade-2 AUC is optimistic whenever "
                "source predicts grade; the within-source-B row is the honest severity "
                "signal, and the third row measures the confound directly.")

    # ── T5 conformal coverage (fitted on calibration, scored on held-out) ───
    fold_info = manifest["summary"]["arms"]["full"]["folds"]
    rows = []
    for a in ("0.05", "0.10", "0.15", "0.20"):
        c = [f["conformal"][a]["coverage"] for f in fold_info if a in f["conformal"]]
        q = [f["conformal"][a]["q"] for f in fold_info if a in f["conformal"]]
        z = [f["conformal"][a]["mean_set_size"] for f in fold_info if a in f["conformal"]]
        if not c:
            continue
        rows.append({"Alpha": a, "Target coverage": f"{1 - float(a):.2f}",
                     "Empirical coverage (mean \u00b1 SD)": f"{np.mean(c):.3f} \u00b1 {np.std(c):.3f}",
                     "Mean set size": f"{np.mean(z):.2f}",
                     "Quantile (mean)": f"{np.mean(q):.3f}"})
    write_table(pd.DataFrame(rows), "T5_conformal",
                "Split-conformal coverage. The quantile is fitted on a calibration split "
                "disjoint from both training and test, and coverage is measured on the "
                "held-out fold; v1 fitted and evaluated on the same rows.")

    # ── T6 ablation, all arms at the same budget ────────────────────────────
    rows = []
    for i, arm in enumerate(arms):
        A = load_arm(arm)
        c2 = A["covered"].astype(bool)
        ya, pa = A["labels"].astype(int)[c2], A["probs"][c2]
        pra = ordinal_preds(pa)
        aucs = [roc_auc_score((ya == k).astype(int), pa[:, k]) for k in range(3)
                if len(np.unique((ya == k).astype(int))) == 2]
        yb = (ya > 0).astype(int)
        sc = pa[:, 1] + pa[:, 2]
        finfo = manifest["summary"]["arms"][arm]["folds"]
        ep = [f.get("best_epoch") for f in finfo if f.get("best_epoch")]
        rows.append({"Arm": arm, "Macro AUC": f"{np.mean(aucs):.3f}",
                     "Any-inflammation AUC": fmt_ci(
                         roc_auc_score(yb, sc),
                         *boot_ci(lambda a, b: roc_auc_score(a, b), yb, sc)),
                     "QWK": f"{cohen_kappa_score(ya, pra, weights='quadratic'):.3f}",
                     "MCC": f"{matthews_corrcoef(ya, pra):.3f}",
                     "Median selected epoch": int(np.median(ep)) if ep else "n/a"})
    write_table(pd.DataFrame(rows), "T6_ablation",
                "Ablation. Every arm trains under an identical budget and early-stopping "
                "rule and is scored on the same out-of-fold partition; v1's table compared "
                "a 150-epoch model against epoch-1 values from 5-epoch runs.")

    # ── T7 grade-0 subclass breakdown ───────────────────────────────────────
    rows = []
    for name in sorted(set(sub[y == 0])):
        m = (sub == name) & (y == 0)
        if m.sum() < 5:
            continue
        rows.append({"Grade-0 subclass": name, "N": int(m.sum()),
                     "Mean P(any inflammation)": f"{(probs[m, 1] + probs[m, 2]).mean():.3f}",
                     "False-positive rate": f"{(pred[m] > 0).mean():.3f}"})
    write_table(pd.DataFrame(rows), "T7_grade0_subclasses",
                "How the model treats each condition pooled into grade 0. Calculus is a "
                "direct antecedent of gingival inflammation, so a high false-positive rate "
                "there is expected and is a label-definition artefact, not a model error.")

    # ── T8 parameters ───────────────────────────────────────────────────────
    pm = fold_info[0]["model_params"]
    write_table(pd.DataFrame([{"Module": k, "Parameters": f"{v:,}",
                               "Share": f"{100*v/pm['total']:.1f}%"}
                              for k, v in pm.items()]),
                "T8_parameters", "Module parameter counts.")

    # ═════════════════════════ FIGURES ══════════════════════════════════════
    # F1 fold composition
    fig, ax = plt.subplots(figsize=(5.2, 2.6))
    ks = sorted(set(fold))
    bottom = np.zeros(len(ks))
    for g in range(3):
        vals = np.array([((fold == k) & (y == g)).sum() for k in ks], float)
        ax.bar([f"Fold {k}" for k in ks], vals, bottom=bottom, color=C_GRADE[g],
               width=0.62, label=CLASS_SHORT[g], edgecolor="white", linewidth=1.4)
        for x, (v, b) in enumerate(zip(vals, bottom)):
            if v > 0:
                ax.text(x, b + v / 2, f"{int(v)}", ha="center", va="center", fontsize=7,
                        color="white" if g == 2 else INK)
        bottom += vals
    ax.set_ylabel("Images")
    ax.set_title("Out-of-fold partition: every fold holds both sources and all three grades",
                 loc="left")
    ax.legend(ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.12), fontsize=7)
    ax.grid(axis="y", color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    fig.savefig(FIG / "F1_fold_composition.png")
    plt.close(fig)

    # F2 OOF ROC per grade
    fig, ax = plt.subplots(figsize=(4.0, 3.6))
    for k in range(3):
        b = (y == k).astype(int)
        if len(np.unique(b)) < 2:
            continue
        fpr, tpr, _ = roc_curve(b, probs[:, k])
        a = roc_auc_score(b, probs[:, k])
        lo, hi = boot_ci(lambda u, v: roc_auc_score(u, v), b, probs[:, k])
        ax.plot(fpr, tpr, color=C_GRADE[k], lw=2,
                label=f"{CLASS_SHORT[k]}  {a:.3f} ({lo:.2f}\u2013{hi:.2f})")
    ax.plot([0, 1], [0, 1], color=GRID, lw=1, ls="--")
    ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate")
    ax.set_title("Out-of-fold ROC, one-vs-rest", loc="left")
    ax.legend(loc="lower right", fontsize=7, title="AUC (95% CI)", title_fontsize=7)
    fig.savefig(FIG / "F2_roc.png")
    plt.close(fig)

    # F3 confusion matrix (row-normalised, counts labelled)
    cm = confusion_matrix(y, pred, labels=[0, 1, 2])
    cmn = cm / np.maximum(cm.sum(1, keepdims=True), 1)
    fig, ax = plt.subplots(figsize=(3.8, 3.4))
    im = ax.imshow(cmn, cmap="Blues", vmin=0, vmax=1)
    for i in range(3):
        for j in range(3):
            ax.text(j, i, f"{cm[i, j]}\n{cmn[i, j]*100:.0f}%", ha="center", va="center",
                    fontsize=7.5, color="white" if cmn[i, j] > 0.55 else INK)
    ax.set_xticks(range(3), CLASS_SHORT, rotation=20, ha="right")
    ax.set_yticks(range(3), CLASS_SHORT)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title("Out-of-fold confusion matrix", loc="left")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="Row share")
    fig.savefig(FIG / "F3_confusion.png")
    plt.close(fig)

    # F4 source-confounding, v1 vs v2 — the central scientific figure.
    # v1's three numbers are recomputed from its own saved test arrays, not typed in.
    v1p = ROOT / "study3_results" / "study3" / "metrics" / "test_results.npz"
    v1d = np.load(v1p)
    v1y = v1d["labels"].astype(int)
    v1s = (1.0 / (1.0 + np.exp(-v1d["logits"])))[:, 1]   # v1's grade-2 score
    v1b = np.zeros(len(v1y), bool)
    v1b[378:] = True                                      # source-B block of v1's split
    v1 = {"pooled": roc_auc_score((v1y == 2).astype(int), v1s),
          "within_B": roc_auc_score((v1y[v1b] == 2).astype(int), v1s[v1b]),
          "source": roc_auc_score(v1b.astype(int), v1s)}
    v2v = {"pooled": roc_auc_score((y == 2).astype(int), sev_score),
           "within_B": roc_auc_score((y[b_mask] == 2).astype(int), sev_score[b_mask]),
           "source": roc_auc_score(b_mask.astype(int), sev_score)}
    labels = ["Grade-2 AUC\npooled", "Grade-2 AUC\nwithin source B", "Source-detection\nAUC"]
    xs = np.arange(3)
    fig, ax = plt.subplots(figsize=(5.4, 3.0))
    for off, (tag, vals, col) in enumerate(
            [("v1 (audited)", v1, "#eb6834"), ("v2 (corrected)", v2v, "#2a78d6")]):
        vv = [vals["pooled"], vals["within_B"], vals["source"]]
        bars = ax.bar(xs + (off - 0.5) * 0.36, vv, width=0.32, color=col, label=tag,
                      edgecolor="white", linewidth=1.4)
        for b_, v_ in zip(bars, vv):
            ax.text(b_.get_x() + b_.get_width() / 2, v_ + 0.015, f"{v_:.3f}",
                    ha="center", fontsize=7, color=INK)
    ax.axhline(0.5, color=INK2, lw=1, ls=":")
    ax.text(2.48, 0.515, "chance", fontsize=6.5, color=INK2, ha="right")
    ax.set_xticks(xs, labels)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("AUC")
    ax.set_title("Does the severity signal survive removing the dataset cue?", loc="left")
    ax.legend(ncol=2, fontsize=7, loc="upper right")
    ax.grid(axis="y", color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    fig.savefig(FIG / "F4_source_confounding.png")
    plt.close(fig)

    # F5 reliability
    fig, ax = plt.subplots(figsize=(4.0, 3.4))
    conf = probs[:, 1] + probs[:, 2]
    obs = (y > 0).astype(int)
    edges = np.linspace(0, 1, 11)
    xs_, ys_, ns_ = [], [], []
    for i in range(10):
        m = (conf >= edges[i]) & (conf < edges[i + 1] if i < 9 else conf <= 1)
        if m.sum() >= 10:
            xs_.append(conf[m].mean())
            ys_.append(obs[m].mean())
            ns_.append(m.sum())
    ax.plot([0, 1], [0, 1], color=GRID, lw=1, ls="--")
    ax.plot(xs_, ys_, "-o", color=C_SOURCE["A"], lw=2, ms=5)
    for x_, y_, n_ in zip(xs_, ys_, ns_):
        ax.annotate(f"n={n_}", (x_, y_), textcoords="offset points", xytext=(4, -9),
                    fontsize=6, color=INK2)
    ax.set_xlabel("Predicted P(any inflammation)")
    ax.set_ylabel("Observed frequency")
    ax.set_title("Reliability, out-of-fold", loc="left")
    fig.savefig(FIG / "F5_calibration.png")
    plt.close(fig)

    # F6 conformal coverage + set size
    t5 = pd.read_csv(TAB / "T5_conformal.csv")
    fig, axes = plt.subplots(1, 2, figsize=(6.4, 2.8))
    alphas = t5["Alpha"].astype(float).values
    covm = np.array([float(s.split(" ")[0]) for s in t5.iloc[:, 2]])
    covs = np.array([float(s.split("\u00b1")[1]) for s in t5.iloc[:, 2]])
    axes[0].errorbar(1 - alphas, covm, yerr=covs, fmt="o-", color=C_SOURCE["A"],
                     lw=2, ms=5, capsize=3)
    axes[0].plot([0.78, 0.97], [0.78, 0.97], color=GRID, lw=1, ls="--")
    for a_, c_ in zip(1 - alphas, covm):
        axes[0].annotate(f"{c_:.3f}", (a_, c_), textcoords="offset points",
                         xytext=(0, 7), fontsize=6.5, ha="center", color=INK)
    axes[0].set_xlabel("Target coverage (1 - alpha)")
    axes[0].set_ylabel("Empirical coverage")
    axes[0].set_title("Held-out conformal coverage", loc="left")
    ss = t5["Mean set size"].astype(float).values
    bars = axes[1].bar([f"{a:.2f}" for a in alphas], ss, color=C_SOURCE["A"],
                       width=0.6, edgecolor="white", linewidth=1.4)
    for b_, v_ in zip(bars, ss):
        axes[1].text(b_.get_x() + b_.get_width() / 2, v_ + 0.02, f"{v_:.2f}",
                     ha="center", fontsize=7)
    axes[1].set_xlabel("Alpha")
    axes[1].set_ylabel("Mean prediction-set size")
    axes[1].set_title("Set size", loc="left")
    axes[1].grid(axis="y", color=GRID, lw=0.6)
    axes[1].set_axisbelow(True)
    fig.savefig(FIG / "F6_conformal.png")
    plt.close(fig)

    # F7 ablation
    t6 = pd.read_csv(TAB / "T6_ablation.csv")
    fig, ax = plt.subplots(figsize=(5.2, 3.0))
    vals = [float(s.split(" ")[0]) for s in t6["Any-inflammation AUC"]]
    los = [float(s.split("(")[1].split("\u2013")[0]) for s in t6["Any-inflammation AUC"]]
    his = [float(s.split("\u2013")[1].rstrip(")")) for s in t6["Any-inflammation AUC"]]
    bars = ax.bar(t6["Arm"], vals, color=[C_ARM[i % 4] for i in range(len(t6))],
                  width=0.6, edgecolor="white", linewidth=1.4)
    ax.errorbar(range(len(vals)), vals,
                yerr=[np.array(vals) - np.array(los), np.array(his) - np.array(vals)],
                fmt="none", ecolor=INK2, capsize=3, lw=1)
    for b_, v_ in zip(bars, vals):
        ax.text(b_.get_x() + b_.get_width() / 2, v_ + 0.012, f"{v_:.3f}",
                ha="center", fontsize=7.5, color=INK)
    ax.axhline(0.5, color=INK2, lw=1, ls=":")
    ax.set_ylabel("Any-inflammation AUC")
    ax.set_ylim(0.4, 1.02)
    ax.set_title("Ablation at matched budget and identical out-of-fold partition", loc="left")
    ax.grid(axis="y", color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    fig.savefig(FIG / "F7_ablation.png")
    plt.close(fig)

    # F8 grade-0 subclass behaviour
    t7 = pd.read_csv(TAB / "T7_grade0_subclasses.csv")
    if len(t7):
        fig, ax = plt.subplots(figsize=(5.4, 3.0))
        order = t7.sort_values("Mean P(any inflammation)")
        bars = ax.barh(order["Grade-0 subclass"], order["Mean P(any inflammation)"],
                       color=C_SOURCE["A"], height=0.6, edgecolor="white", linewidth=1.4)
        for b_, v_, n_ in zip(bars, order["Mean P(any inflammation)"], order["N"]):
            ax.text(v_ + 0.008, b_.get_y() + b_.get_height() / 2,
                    f"{v_:.3f}  (n={n_})", va="center", fontsize=7, color=INK)
        ax.set_xlabel("Mean predicted P(any inflammation)")
        ax.set_xlim(0, max(order["Mean P(any inflammation)"]) * 1.35)
        ax.set_title("Grade 0 is not 'healthy': how each pooled condition scores", loc="left")
        ax.grid(axis="x", color=GRID, lw=0.6)
        ax.set_axisbelow(True)
        fig.savefig(FIG / "F8_grade0_subclasses.png")
        plt.close(fig)

    # F9 embedding projection.
    # Embeddings from different folds come from DIFFERENT models, each with its own
    # arbitrary basis, so a t-SNE of the pooled out-of-fold embeddings recovers fold
    # identity and nothing else (measured below: ARI vs fold = 1.00, vs grade = 0.00).
    # The projection is therefore computed WITHIN a single fold, which is the only
    # comparison that means anything.
    if "embeddings" in D and D["embeddings"].shape[1] > 2:
        from sklearn.cluster import KMeans
        from sklearn.decomposition import PCA
        from sklearn.manifold import TSNE
        from sklearn.metrics import adjusted_rand_score

        E_all = D["embeddings"][cov]
        if np.isfinite(E_all).all():
            # quantify the artefact so the caption can state it as a measured fact
            Z_all = TSNE(n_components=2, init="pca", perplexity=30, random_state=0
                         ).fit_transform(PCA(50, random_state=0).fit_transform(E_all))
            km = KMeans(len(set(fold)), n_init=10, random_state=0).fit_predict(Z_all)
            ari_fold = adjusted_rand_score(km, fold)
            ari_grade = adjusted_rand_score(km, y)

            k0 = sorted(set(fold))[0]
            m0 = fold == k0
            E0 = E_all[m0]
            Z = TSNE(n_components=2, init="pca",
                     perplexity=min(30, max(5, (m0.sum() - 1) // 3)),
                     random_state=0).fit_transform(
                PCA(min(50, E0.shape[0] - 1), random_state=0).fit_transform(E0))
            y0, src0 = y[m0], src[m0]

            fig, axes = plt.subplots(1, 2, figsize=(7.0, 3.4))
            for g in range(3):
                mm = y0 == g
                if mm.sum():
                    axes[0].scatter(Z[mm, 0], Z[mm, 1], s=7, c=C_GRADE[g],
                                    label=f"{CLASS_SHORT[g]} (n={int(mm.sum())})",
                                    linewidths=0)
            axes[0].set_title("By ordinal grade", loc="left")
            axes[0].legend(fontsize=6.5, markerscale=1.8)
            for s_ in ("A", "B"):
                mm = src0 == s_
                if mm.sum():
                    axes[1].scatter(Z[mm, 0], Z[mm, 1], s=7, c=C_SOURCE[s_],
                                    label=f"Source {s_} (n={int(mm.sum())})", linewidths=0)
            axes[1].set_title("By dataset source", loc="left")
            axes[1].legend(fontsize=6.5, markerscale=1.8)
            for a_ in axes:
                a_.set_xticks([])
                a_.set_yticks([])
            fig.suptitle(f"Held-out representation, fold {k0} only "
                         f"(one model, {int(m0.sum())} images)", fontsize=9, x=0.02, ha="left")
            fig.savefig(FIG / "F9_embeddings_fold.png")
            plt.close(fig)

            emb_note = (f"t-SNE of the pooled out-of-fold embeddings recovers the "
                        f"cross-validation fold and nothing else (adjusted Rand index vs "
                        f"fold {ari_fold:.2f}, vs grade {ari_grade:.2f}), because each fold "
                        f"is a different model with its own basis. F9 therefore shows a "
                        f"single fold.")
            print(f"  F9: ARI vs fold {ari_fold:.2f}, vs grade {ari_grade:.2f} "
                  f"-> plotted fold {k0} only")
        else:
            emb_note = ""
    else:
        emb_note = ""

    # ═════════════════════════ RESULTS.md ═══════════════════════════════════
    # Written from the same arrays the tables come from -- nothing typed by hand.
    t1r = pd.read_csv(TAB / "T1_dataset_composition.csv")
    t2r = pd.read_csv(TAB / "T2_cv_performance.csv")
    t3r = pd.read_csv(TAB / "T3_per_class.csv")
    t4r = pd.read_csv(TAB / "T4_source_confounding.csv")
    t5r = pd.read_csv(TAB / "T5_conformal.csv")
    t6r = pd.read_csv(TAB / "T6_ablation.csv")
    t7r = pd.read_csv(TAB / "T7_grade0_subclasses.csv")

    pooled, srcA, srcB = t2r.iloc[0], t2r.iloc[1], t2r.iloc[2]
    v2_pooled = float(t4r.iloc[0]["Value"].split(" ")[0])
    v2_within = float(t4r.iloc[1]["Value"].split(" ")[0])
    v2_src = float(t4r.iloc[2]["Value"].split(" ")[0])
    n_groups = len(set(D["group"]))
    sev_n = int((y == 2).sum())
    L = []
    A = L.append

    A("# GingTransNet v2 - cross-validated results\n\n")
    A(f"Generated by `build_v2_results.py` from `oof_*.npz`. Arms present: "
      f"{', '.join(arms)}. Out-of-fold predictions: {int(cov.sum())}/{len(cov)} images.\n")

    A("\n## Design\n\n")
    A(f"- Stratified **group** 5-fold cross-validation over {len(cov)} pooled images "
      f"({n_groups} unique source images). Grouping keeps Roboflow's augmented copies "
      f"together, so no test image is an augmented sibling of a training image.\n")
    A("- Within each fold the remaining data splits into fit / inner-validation / "
      "calibration, all group-disjoint. Checkpoint selection is on inner-validation "
      "**loss**; the conformal quantile is fitted on calibration only and scored on the "
      "held-out fold.\n")
    A(f"- Every image, including all {sev_n} grade-2 cases, receives a prediction from a "
      "model that never saw it.\n")

    A("\n## Provenance\n\n")
    for s_ in ("A", "B"):
        ds = manifest["datasets"][s_]
        A(f"- **Source {s_}** - {ds['name']} (`{ds['roboflow']}` v{ds['version']}, "
          f"{ds['n_images']} images, {ds['license']})\n")
    A("\nGrade 0 is **not** \"healthy\": source A contributes no healthy images at all. Its "
      "grade-0 class is five other dental conditions; only source B contributes genuine "
      "healthy gingiva.\n")

    A("\n## Headline performance (out-of-fold)\n\n")
    A(t2r.to_markdown(index=False) + "\n")
    A(f"\nPooled any-inflammation AUC **{pooled['Any-inflammation AUC']}**, QWK "
      f"{pooled['QWK']}, MCC {pooled['MCC']}. Within source A "
      f"{srcA['Any-inflammation AUC']}; within source B {srcB['Any-inflammation AUC']}.\n")

    A("\n## Per-grade\n\n")
    A(t3r.to_markdown(index=False) + "\n")

    A("\n## Source confounding - the v1 failure mode, re-tested\n\n")
    A(t4r.to_markdown(index=False) + "\n")
    A("\n| | v1 (audited) | v2 (this run) |\n|---|---|---|\n"
      f"| Grade-2 AUC pooled | {v1['pooled']:.3f} | {v2_pooled:.3f} |\n"
      f"| Grade-2 AUC within source B | **{v1['within_B']:.3f}** | **{v2_within:.3f}** |\n"
      f"| Source-detection AUC (0.5 = clean) | **{v1['source']:.3f}** | **{v2_src:.3f}** |\n")
    A("\nRead: " + ("the severity signal survives removing the dataset cue.\n"
                    if (v2_within > 0.6 and v2_src < 0.75)
                    else "the severity signal still does NOT survive removing the dataset "
                         "cue; grade-2 claims remain unsupportable.\n"))

    A("\n## Conformal prediction (fitted on calibration, scored held-out)\n\n")
    A(t5r.to_markdown(index=False) + "\n")

    A("\n## Ablation (matched budget, identical out-of-fold partition)\n\n")
    A(t6r.to_markdown(index=False) + "\n")

    A("\n## What the grade-0 class actually contains\n\n")
    A(t7r.to_markdown(index=False) + "\n")

    A("\n## Limitations that must appear in any manuscript\n\n")
    A("1. **No external validation exists.** The Liu et al. set previously used is 66% "
      "near-duplicate with the training corpus (AUDIT.md finding B5) and was withdrawn. "
      "Every number here is internal cross-validation.\n")
    A("2. **Grade 0 is not health.** The negative class is dominated by other dental "
      "conditions; calculus in particular is an antecedent of gingival inflammation.\n")
    A(f"3. **The severe grade rests on {sev_n} images from a single source.** Read its "
      "confidence interval, not its point estimate.\n")
    A("4. Labels are dataset-provided folder names, not examiner-calibrated periodontal "
      "diagnoses. No bleeding-on-probing, probing-depth, demographic, pigmentation or "
      "device metadata exists for these images.\n")
    if emb_note:
        A("5. Cross-fold embeddings are not comparable. " + emb_note + "\n")

    A("\n## Figures\n\n")
    for f_ in sorted(FIG.glob("*.png")):
        A(f"- `figures/{f_.name}`\n")

    (RES / "RESULTS.md").write_text("".join(L), encoding="utf-8")
    print("  RESULTS.md")

    print(f"\ntables -> {TAB}\nfigures -> {FIG}")


if __name__ == "__main__":
    main()
