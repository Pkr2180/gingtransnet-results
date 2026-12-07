"""Figures that carry the study's NOVELTY claims.

An audit of the existing 23 figures found they documented the negative result well
but left the positive contribution under-represented. These fill the gaps:

  N1  the architecture verdict REVERSES with label quality      <- headline claim
  N2  the leakage taxonomy, with each leak quantified           <- reusable protocol
  N3  study design and data flow across three corpora
  N4  reliability of the working model

Every value is computed here from the saved out-of-fold arrays.

    python build_novelty_figures.py
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch, Rectangle
from sklearn.metrics import cohen_kappa_score

ROOT = Path(__file__).resolve().parent
FIG = ROOT / "study_figures"
FIG.mkdir(exist_ok=True)
PROBE = ROOT / "ext_probe"

# every number drawn on a figure comes from manuscript_data/numbers.json
_NUMS = json.loads((ROOT / "manuscript_data" / "numbers.json").read_text(encoding="utf-8"))


def nv(key):
    return _NUMS[key]["value"]


def nt(key):
    return _NUMS[key]["text"]

C1, C2, C3, C4 = "#2a78d6", "#eb6834", "#1baf7a", "#4a3aa7"
INK, INK2, MUTED = "#0b0b0b", "#52514e", "#9a9a96"
GOOD, BAD = "#1baf7a", "#e34948"

plt.rcParams.update({
    "figure.dpi": 200, "savefig.dpi": 300, "font.size": 9,
    "axes.titlesize": 10, "axes.labelsize": 9,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.edgecolor": "#c8c8c4", "axes.labelcolor": INK2,
    "xtick.color": INK2, "ytick.color": INK2,
    "grid.color": "#e8e8e4", "grid.linewidth": 0.8, "legend.frameon": False,
})

RNG = np.random.default_rng(0)


def load(base, arm):
    d = np.load(ROOT / base / f"oof_{arm}.npz", allow_pickle=True)
    c = d["covered"].astype(bool)
    return d["labels"].astype(int)[c], d["probs"][c]


def qwk(y, P):
    return cohen_kappa_score(y, P.argmax(1), weights="quadratic")


def paired(y, PA, PB, n=4000):
    d = []
    for _ in range(n):
        i = RNG.integers(0, len(y), len(y))
        if len(set(y[i].tolist())) < 2:
            continue
        d.append(qwk(y[i], PA[i]) - qwk(y[i], PB[i]))
    d = np.array(d)
    return d.mean(), np.percentile(d, [2.5, 97.5])


def boot_qwk(y, P, n=2000):
    v = []
    for _ in range(n):
        i = RNG.integers(0, len(y), len(y))
        if len(set(y[i].tolist())) < 2:
            continue
        v.append(qwk(y[i], P[i]))
    return np.percentile(v, [2.5, 97.5])


def save(fig, name):
    fig.savefig(FIG / name, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"  {name}")


# ══════════════════════════════════════════════════════════════════════════
def fig_label_quality_flip():
    """N1 — the headline: the same ablation gives opposite answers."""
    # Values, intervals and paired differences come from numbers.json so the figure
    # and the manuscript text cannot disagree (an earlier version re-bootstrapped here
    # with a different resample count and printed a slightly different interval).
    regimes = [("s1", f"Folder-name labels\n({nt('AB_n')} whole images, 3 grades)"),
               ("s2", f"Examiner MGI labels\n({nt('H_teeth')} teeth, 5 grades)")]
    data = []
    for st, label in regimes:
        data.append({"label": label,
                     "coral": nv(f"{st}_abl_full_qwk"),
                     "coral_ci": (nv(f"{st}_abl_full_qwk_lo"), nv(f"{st}_abl_full_qwk_hi")),
                     "soft": nv(f"{st}_abl_softmax_ce_qwk"),
                     "soft_ci": (nv(f"{st}_abl_softmax_ce_qwk_lo"),
                                 nv(f"{st}_abl_softmax_ce_qwk_hi")),
                     "delta": nv(f"{st}_paired_softmax_ce"),
                     "dci": (nv(f"{st}_paired_softmax_ce_lo"),
                             nv(f"{st}_paired_softmax_ce_hi"))})

    fig, ax = plt.subplots(1, 2, figsize=(11.2, 4.3),
                           gridspec_kw={"width_ratios": [1.25, 1]})

    # (a) QWK per arm in each regime
    x = np.arange(len(data))
    w = 0.34
    for off, key, cik, col, name in ((-w/2, "coral", "coral_ci", C1, "CORAL ordinal head"),
                                     (+w/2, "soft", "soft_ci", C2, "softmax baseline")):
        vals = [d[key] for d in data]
        los = [d[key] - d[cik][0] for d in data]
        his = [d[cik][1] - d[key] for d in data]
        b = ax[0].bar(x + off, vals, w, color=col, edgecolor="#00000022", label=name)
        ax[0].errorbar(x + off, vals, yerr=[los, his], fmt="none", ecolor=INK,
                       capsize=4, lw=1.3)
        # place the value ABOVE the CI whisker, never on top of it
        for xx, v, h in zip(x + off, vals, his):
            ax[0].text(xx, v + h + 0.022, f"{v:.3f}", ha="center", fontsize=8.5,
                       color=INK)
    # mark the winner in each regime
    # winner label sits in a white box: coloured text drawn straight onto a bar of
    # the same hue is invisible
    for i, d in enumerate(data):
        win = "CORAL" if d["delta"] > 0 else "softmax"
        ax[0].text(i, 0.028, f"favours {win}", ha="center", fontsize=8.5,
                   color=GOOD if win == "CORAL" else C2, fontweight="bold",
                   bbox=dict(facecolor="white", alpha=0.92, edgecolor="none",
                             boxstyle="round,pad=0.3"), zorder=5)
    ax[0].set_xticks(x, [d["label"] for d in data], fontsize=9)
    ax[0].set_ylabel("quadratic weighted kappa")
    ax[0].set_ylim(0, max(max(d["coral_ci"][1], d["soft_ci"][1]) for d in data) * 1.22)
    ax[0].set_title("Same architecture, same code, same protocol", loc="left")
    ax[0].legend(fontsize=8.5, loc="upper right")
    ax[0].grid(axis="y", alpha=0.6)
    ax[0].set_axisbelow(True)

    # (b) the paired difference, which is the actual test
    ys = np.arange(len(data))[::-1]
    for yy, d in zip(ys, data):
        col = GOOD if d["dci"][0] > 0 else C2
        ax[1].errorbar([d["delta"]], [yy],
                       xerr=[[d["delta"] - d["dci"][0]], [d["dci"][1] - d["delta"]]],
                       fmt="o", color=col, capsize=5, markersize=10, lw=2.2)
        ax[1].text(d["delta"], yy + 0.20,
                   f"{d['delta']:+.3f}  ({d['dci'][0]:+.3f}, {d['dci'][1]:+.3f})",
                   ha="center", fontsize=8.5, color=INK)
    ax[1].axvline(0, color=INK, lw=1.4, ls="--")
    ax[1].text(0, -0.62, "no difference", fontsize=8, color=INK, ha="center")
    ax[1].set_yticks(ys, ["folder-name\nlabels", "examiner MGI\nlabels"], fontsize=9)
    ax[1].set_xlabel("paired ΔQWK   (CORAL − softmax)")
    ax[1].set_ylim(-0.85, len(data) - 0.25)
    lim = max(abs(d["dci"][0]) for d in data) * 1.7
    ax[1].set_xlim(-lim, lim)
    ax[1].text(-lim * 0.94, len(data) - 0.45, "← softmax better", fontsize=8, color=C2)
    ax[1].text(lim * 0.94, len(data) - 0.45, "CORAL better →", fontsize=8, color=GOOD,
               ha="right")
    ax[1].set_title("Paired test on identical resamples", loc="left")
    ax[1].grid(axis="x", alpha=0.6)
    ax[1].set_axisbelow(True)

    fig.suptitle("The ordinal head is rejected under folder-name labels and supported "
                 "under examiner labels: the ablation verdict depends on label quality, "
                 "not architecture", x=0.005, ha="left", fontsize=11)
    fig.tight_layout(rect=[0, 0, 1, 0.90])
    save(fig, "N1_label_quality_flip.png")


def fig_leakage_taxonomy():
    """N2 — every leak the audit found, quantified."""
    leaks = [
        ("Augmented copies of training\nimages inside validation", nv("leak_val_pct"),
         "grouped split by source image"),
        ("Augmented copies of training\nimages inside test", nv("leak_test_pct"),
         "grouped split by source image"),
        ("Validation rows reused\nas test rows", nv("leak_shared_pct"),
         "disjoint 4-way partition"),
        ("Conformal fitted and scored\non the same rows", nv("leak_conformal_pct"),
         "calibration split held out"),
        ("'External' set overlapping\nthe training corpus", nv("liu_overlap_pct"),
         "independence gate, corpus withdrawn"),
    ]
    fig, ax = plt.subplots(figsize=(9.6, 4.2))
    ypos = np.arange(len(leaks))[::-1]
    vals = [l[1] for l in leaks]
    ax.barh(ypos, vals, height=0.56, color=BAD, edgecolor="#00000022")
    for yy, (name, v, fix) in zip(ypos, leaks):
        ax.text(v + 1.5, yy + 0.14, f"{v:.1f}%", va="center", fontsize=9.5,
                color=INK, fontweight="bold")
        ax.text(v + 1.5, yy - 0.20, f"fixed by: {fix}", va="center", fontsize=7.8,
                color=GOOD)
    ax.set_yticks(ypos, [l[0] for l in leaks], fontsize=8.5)
    ax.set_xlim(0, 125)
    ax.set_xlabel("% of the affected split contaminated")
    ax.set_title("Leakage taxonomy: five distinct contamination routes, each quantified "
                 "and each closed", loc="left")
    ax.grid(axis="x", alpha=0.6)
    ax.set_axisbelow(True)
    fig.tight_layout()
    save(fig, "N2_leakage_taxonomy.png")


def fig_study_design():
    """N3 — three corpora, two studies, the gates between them."""
    fig, ax = plt.subplots(figsize=(11.4, 5.0))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 58)
    ax.axis("off")

    def box(x, y, w, h, title, lines, face, edge):
        ax.add_patch(Rectangle((x, y), w, h, facecolor=face, edgecolor=edge,
                               linewidth=1.6, zorder=2))
        ax.text(x + w / 2, y + h - 3.4, title, ha="center", va="top", fontsize=9.2,
                fontweight="bold", color=INK, zorder=3)
        # line step sized so the last line stays inside the border
        for i, ln in enumerate(lines):
            ax.text(x + w / 2, y + h - 7.6 - i * 3.1, ln, ha="center", va="top",
                    fontsize=7.8, color=INK2, zorder=3)

    def arrow(x1, y1, x2, y2, label="", col=MUTED):
        ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>",
                                     mutation_scale=13, color=col, lw=1.6, zorder=1))
        if label:
            ax.text((x1 + x2) / 2, (y1 + y2) / 2 + 1.4, label, ha="center",
                    fontsize=7.6, color=col)

    box(1, 34, 26, 21, "Corpus A + B  (internal)",
        ["Roboflow folder-name labels", f"{nt('AB_n')} images, 3 grades",
         "no healthy class in A", f"{nt('B_G2')} severe, all from B"], "#eef4fc", C1)
    box(1, 4, 26, 21, "Corpus H  (external)",
        ["Hanoi Medical University", "doi:10.17632/3253gj88rr.1",
         "3 periodontists, MGI 0–4",
         f"{nt('H_images_labelled')} images / {nt('H_teeth')} teeth"], "#eefaf4", C3)

    box(37, 34, 25, 21, "Study 1  (v2)",
        ["whole-image, 3 grades", "grouped 5-fold CV",
         f"QWK {nv('s1_qwk'):.3f}",
         "softmax beats CORAL" if nv("s1_paired_softmax_ce_hi") < 0 else
         ("CORAL beats softmax" if nv("s1_paired_softmax_ce_lo") > 0 else "no head difference")],
        "#ffffff", C1)
    box(37, 4, 25, 21, "Study 2  (v3)",
        ["tooth-level, MGI 0–4", "grouped 5-fold CV",
         f"QWK {nv('s2_qwk'):.3f}, {nt('s2_within1')} within 1",
         "CORAL beats softmax" if nv("s2_paired_softmax_ce_lo") > 0 else
         ("softmax beats CORAL" if nv("s2_paired_softmax_ce_hi") < 0 else "no head difference")],
        "#ffffff", C3)

    box(72, 19, 26, 21, "Findings",
        ["severity = corpus identity", f"no external transfer ({nv('ext_sev_auc'):.3f})",
         "attribution has no localisation", "label quality flips the verdict"], "#fdf4ee", C2)

    arrow(27, 44.5, 37, 44.5, "train / test")
    arrow(27, 14.5, 37, 14.5, "train / test")
    arrow(14, 34, 14, 25, "", GOOD)
    ax.text(15.6, 29.5, f"independence gate: {nt('gate_pixel_dup')}/{nt('gate_n_external')} duplicates", ha="left",
            va="center", fontsize=7.6, color=GOOD)
    arrow(62, 44.5, 72, 36, "")
    arrow(62, 14.5, 72, 23, "")
    ax.text(50, 30.0, "external validation of Study 1 on Corpus H:\n"
                      f"AUC {nv('ext_sev_auc'):.3f}, ρ {nt('ext_rho_max')}, detects {nt('ext_detect')}",
            ha="center", fontsize=8, color=C2, style="italic")

    ax.set_title("Study design: two label regimes over three corpora, with an "
                 "independence gate between them", loc="left", fontsize=11, pad=10)
    fig.tight_layout()
    save(fig, "N3_study_design.png")


def fig_reliability_v3():
    """N4 — is the working model's probability trustworthy?"""
    y, P = load("v3_results", "full")
    exp_grade = (P * np.arange(P.shape[1])).sum(1)
    conf = P.max(1)
    correct = (P.argmax(1) == y).astype(float)

    fig, ax = plt.subplots(1, 2, figsize=(9.4, 3.9))
    bins = np.linspace(conf.min(), conf.max(), 11)
    idx = np.digitize(conf, bins) - 1
    xs, ys, ns = [], [], []
    for b in range(len(bins) - 1):
        m = idx == b
        if m.sum() >= 30:
            xs.append(conf[m].mean())
            ys.append(correct[m].mean())
            ns.append(int(m.sum()))
    ax[0].plot([0, 1], [0, 1], ls="--", lw=1.2, color=MUTED, label="perfect calibration")
    ax[0].plot(xs, ys, "o-", color=C1, lw=1.8, markersize=7, label="observed")
    for x_, y_, n_ in zip(xs, ys, ns):
        ax[0].annotate(f"n={n_}", (x_, y_), textcoords="offset points", xytext=(0, -13),
                       ha="center", fontsize=6.5, color=INK2)
    ax[0].set_xlabel("predicted confidence (max class probability)")
    ax[0].set_ylabel("observed accuracy")
    ax[0].set_title("Reliability of the tooth-level MGI model", loc="left")
    ax[0].set_xlim(0, 1)
    ax[0].set_ylim(0, 1)
    ax[0].legend(fontsize=8)
    ax[0].grid(alpha=0.5)
    ax[0].set_axisbelow(True)

    err = np.abs(exp_grade - y)
    order = np.argsort(-conf)
    frac = np.arange(1, len(err) + 1) / len(err)
    ax[1].plot(frac * 100, np.cumsum(err[order]) / np.arange(1, len(err) + 1),
               color=C1, lw=2)
    ax[1].set_xlabel("% of teeth retained, most confident first")
    ax[1].set_ylabel("mean absolute ordinal error")
    ax[1].set_title("Selective prediction: error falls as low-confidence\n"
                    "teeth are deferred", loc="left", fontsize=9.5)
    ax[1].grid(alpha=0.5)
    ax[1].set_axisbelow(True)
    ax[1].invert_xaxis()

    fig.suptitle("Uncertainty is usable: confidence tracks accuracy and supports deferral",
                 x=0.005, ha="left", fontsize=11)
    fig.tight_layout(rect=[0, 0, 1, 0.91])
    save(fig, "N4_reliability_selective.png")


def main():
    print("building novelty figures ->", FIG)
    fig_label_quality_flip()
    fig_leakage_taxonomy()
    fig_study_design()
    fig_reliability_v3()
    print("done")


if __name__ == "__main__":
    main()
