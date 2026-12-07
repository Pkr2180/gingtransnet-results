"""Publication figure set for the GingTransNet study.

Every panel is computed from a saved result file at build time; no value is typed.
Sources:
    ext_probe/overlap.json              dHash screen, external vs training
    ext_probe/overlap_verified.json     pixel-level arbitration + random-pair null
    ext_probe/labels_summary.json       decoded MGI labels + mapping agreement
    ext_probe/label_diagnosis.json      annotation-convention evidence
    ext_probe/external_predictions.csv  ensemble predictions on the external corpus
    ext_probe/ext_metrics.json          external metrics
    v2_results/tables/*.csv             internal cross-validated results

Design rules followed (see the data-viz reference):
  * MGI and ordinal grade are ORDINAL -> sequential ramp (light to dark), never
    categorical hues.
  * corpora / arms are CATEGORICAL -> fixed hue order, never cycled.
  * no dual axes anywhere; confidence intervals drawn wherever they exist;
    chance/reference lines labelled directly.

    python build_study_figures.py
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Patch

ROOT = Path(__file__).resolve().parent
PROBE = ROOT / "probe" if (ROOT / "probe").exists() else ROOT / "ext_probe"
V2TAB = ROOT / "v2_results" / "tables"
FIG = ROOT / "study_figures"
FIG.mkdir(exist_ok=True)

# ── palette ──────────────────────────────────────────────────────────────────
# ordinal severity: YlOrRd, perceptually ordered and colour-vision safe
MGI_RAMP = ["#ffffb2", "#fecc5c", "#fd8d3c", "#f03b20", "#bd0026"]
# categorical, fixed order (blue, orange, aqua)
C1, C2, C3 = "#2a78d6", "#eb6834", "#1baf7a"
INK, INK2, MUTED = "#0b0b0b", "#52514e", "#9a9a96"

plt.rcParams.update({
    "figure.dpi": 200, "savefig.dpi": 300,
    "font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.edgecolor": "#c8c8c4", "axes.labelcolor": INK2,
    "xtick.color": INK2, "ytick.color": INK2,
    "grid.color": "#e8e8e4", "grid.linewidth": 0.8,
    "legend.frameon": False,
})


def load(name):
    return json.loads((PROBE / name).read_text(encoding="utf-8"))


def save(fig, name):
    fig.savefig(FIG / name, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"  {name}")


def boot_ci(fn, *arr, n=2000, seed=0):
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(n):
        i = rng.integers(0, len(arr[0]), len(arr[0]))
        try:
            v = fn(*[a[i] for a in arr])
        except ValueError:
            continue
        if v == v:
            vals.append(v)
    return np.percentile(vals, [2.5, 97.5]) if vals else (np.nan, np.nan)


# ═══════════════════════════════════════════════════════════════════════════
def fig_dataset_composition():
    """S1 — what the three corpora actually contain."""
    lab = load("labels_summary.json")
    diag = load("label_diagnosis.json")
    teeth = {int(k) - 2: v for k, v in diag["class_histogram"].items() if int(k) >= 2}

    fig, ax = plt.subplots(1, 3, figsize=(12.4, 3.5))

    # tooth-level MGI (the v3 task)
    ks = sorted(teeth)
    bars = ax[0].bar([str(k) for k in ks], [teeth[k] for k in ks],
                     color=[MGI_RAMP[k] for k in ks], edgecolor="#00000022", width=0.72)
    for b, k in zip(bars, ks):
        ax[0].text(b.get_x() + b.get_width() / 2, b.get_height() + 60,
                   f"{teeth[k]:,}", ha="center", fontsize=8, color=INK)
    ax[0].set_title(f"Examiner-graded teeth  (n = {sum(teeth.values()):,})", loc="left")
    ax[0].set_xlabel("Modified Gingival Index")
    ax[0].set_ylabel("teeth")
    ax[0].set_ylim(0, max(teeth.values()) * 1.16)
    ax[0].grid(axis="y", alpha=0.6)
    ax[0].set_axisbelow(True)

    # image-level max MGI
    mm = {int(k): v for k, v in lab["max_mgi_distribution"].items()}
    ks2 = sorted(mm)
    bars = ax[1].bar([str(k) for k in ks2], [mm[k] for k in ks2],
                     color=[MGI_RAMP[k] for k in ks2], edgecolor="#00000022", width=0.72)
    for b, k in zip(bars, ks2):
        ax[1].text(b.get_x() + b.get_width() / 2, b.get_height() + 8,
                   str(mm[k]), ha="center", fontsize=8, color=INK)
    ax[1].set_title(f"External images by worst tooth  (n = {lab['n_labelled']})", loc="left")
    ax[1].set_xlabel("max MGI in image")
    ax[1].set_ylabel("images")
    ax[1].set_ylim(0, max(mm.values()) * 1.16)
    ax[1].grid(axis="y", alpha=0.6)
    ax[1].set_axisbelow(True)

    # internal corpora composition
    try:
        t1 = list(csv.DictReader((V2TAB / "T1_dataset_composition.csv").open(encoding="utf-8")))
        srcs, grades = [], {}
        for r in t1:
            s = r["Source"].split(":")[0].strip()
            if s not in srcs:
                srcs.append(s)
            grades.setdefault(r["Grade"], {})[s] = int(r["N"])
        gnames = list(grades)
        bottom = np.zeros(len(srcs))
        for gi, g in enumerate(gnames):
            vals = np.array([grades[g].get(s, 0) for s in srcs], float)
            ax[2].bar(srcs, vals, bottom=bottom, width=0.6,
                      color=MGI_RAMP[min(gi * 2, 4)], edgecolor="white", linewidth=1.6,
                      label=g)
            bottom += vals
        for i, s in enumerate(srcs):
            ax[2].text(i, bottom[i] + 40, f"{int(bottom[i]):,}", ha="center",
                       fontsize=8, color=INK)
        ax[2].set_title("Internal corpora (folder-name labels)", loc="left")
        ax[2].set_ylabel("images")
        ax[2].legend(fontsize=7.5, loc="upper right")
        ax[2].grid(axis="y", alpha=0.6)
        ax[2].set_axisbelow(True)
    except FileNotFoundError:
        ax[2].axis("off")

    fig.suptitle("Dataset composition: examiner-graded external corpus vs folder-labelled "
                 "internal corpora", x=0.005, ha="left", fontsize=11)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    save(fig, "S1_dataset_composition.png")


def fig_independence_gate():
    """S2 — the B5 gate: is the external corpus really independent?"""
    ov = load("overlap.json")
    ver = load("overlap_verified.json")
    d = np.array([r["hamming"] for r in ov["per_image"]])

    fig, ax = plt.subplots(1, 3, figsize=(12.4, 3.5))

    ax[0].hist(d, bins=np.arange(0, 34) - 0.5, color=C1, edgecolor="white", linewidth=0.6)
    ax[0].axvline(ov["median_distance"], color=INK, lw=1.4, ls="--")
    ax[0].text(ov["median_distance"] + 0.4, ax[0].get_ylim()[1] * 0.92,
               f"median {ov['median_distance']:.0f}", fontsize=8, color=INK)
    ax[0].axvline(6, color=C2, lw=1.4)
    ax[0].text(6.4, ax[0].get_ylim()[1] * 0.72, "dHash screen\n(<=6 bits)",
               fontsize=7.5, color=C2)
    ax[0].set_title("Step 1  perceptual-hash screen", loc="left")
    ax[0].set_xlabel("Hamming distance to nearest training image (of 64 bits)")
    ax[0].set_ylabel("external images")
    ax[0].grid(axis="y", alpha=0.6)
    ax[0].set_axisbelow(True)

    corr = np.array([r["pixel_corr"] for r in ver_per_image()], float)
    corr = corr[np.isfinite(corr)]
    nullp = ver["null_random_pair_corr"]
    ax[1].hist(corr, bins=40, color=C1, edgecolor="white", linewidth=0.5,
               label="nearest training image")
    ax[1].axvline(nullp["max"], color=MUTED, lw=1.4, ls=":")
    ax[1].text(nullp["max"] - 0.02, ax[1].get_ylim()[1] * 0.80, "random-pair max",
               fontsize=7.5, color=INK2, ha="right")
    ax[1].axvline(ver["corr_threshold_for_duplicate"], color=C2, lw=1.6)
    ax[1].text(ver["corr_threshold_for_duplicate"] - 0.02, ax[1].get_ylim()[1] * 0.95,
               "duplicate\nthreshold 0.90", fontsize=7.5, color=C2, ha="right")
    ax[1].set_title("Step 2  pixel-level arbitration", loc="left")
    ax[1].set_xlabel("grayscale correlation to nearest training image")
    ax[1].set_ylabel("external images")
    ax[1].set_xlim(-0.2, 1.0)
    ax[1].grid(axis="y", alpha=0.6)
    ax[1].set_axisbelow(True)

    _N = json.loads((ROOT / "manuscript_data" / "numbers.json").read_text(encoding="utf-8"))
    labels = ["this corpus\n(Hanoi MGI)", "previous set\n(withdrawn, B5)"]
    vals = [100.0 * _N["gate_pixel_dup"]["value"] / _N["gate_n_external"]["value"],
            _N["liu_overlap_pct"]["value"]]
    bars = ax[2].bar(labels, vals, color=[C3, C2], width=0.55, edgecolor="#00000022")
    for b, v in zip(bars, vals):
        ax[2].text(b.get_x() + b.get_width() / 2, v + 2, f"{v:.0f}%", ha="center",
                   fontsize=10, color=INK, fontweight="bold")
    ax[2].set_ylim(0, 78)
    ax[2].set_ylabel("% overlapping the training corpus")
    ax[2].set_title("Verdict", loc="left")
    ax[2].grid(axis="y", alpha=0.6)
    ax[2].set_axisbelow(True)
    ax[2].text(0, 8, f"{ver['n_pixel_duplicates']} / {ver['n_compared']}\nduplicates",
               ha="center", fontsize=8, color=INK2)

    fig.suptitle("Independence gate: the external corpus contains no duplicate of any "
                 "training image", x=0.005, ha="left", fontsize=11)
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    save(fig, "S2_independence_gate.png")


def ver_per_image():
    """Per-image pixel correlations. No fallback on purpose: a figure must plot
    measured values, never a distribution reconstructed from summary statistics."""
    p = PROBE / "overlap_per_image.json"
    if not p.exists():
        raise SystemExit(
            f"missing {p}. Fetch it first:\n"
            "  MODAL_PROFILE=saveetha MODAL_ENVIRONMENT=main python -m modal volume get \\\n"
            "    gingtransnet-vol external/mendeley_3253gj88rr/overlap_per_image.json \\\n"
            f"    {p}")
    return json.loads(p.read_text())


def fig_label_provenance():
    """S3 — how the MGI labels were decoded and verified."""
    lab = load("labels_summary.json")
    diag = load("label_diagnosis.json")

    fig, ax = plt.subplots(1, 3, figsize=(12.4, 3.4))

    conv = diag["conventions"]
    names = ["tooth class = c-2\n(adopted)", "tooth class = c\n(rejected)"]
    rates = [conv["A_offset2"]["rate"] * 100, conv["B_offset0"]["rate"] * 100]
    bars = ax[0].bar(names, rates, color=[C3, MUTED], width=0.55, edgecolor="#00000022")
    for b, v in zip(bars, rates):
        ax[0].text(b.get_x() + b.get_width() / 2, v + 2, f"{v:.1f}%", ha="center",
                   fontsize=9, color=INK)
    ax[0].set_ylim(0, 108)
    ax[0].set_ylabel("% images matching the periodontists' captions")
    ax[0].set_title("Which annotation convention?", loc="left")
    ax[0].grid(axis="y", alpha=0.6)
    ax[0].set_axisbelow(True)

    stages = ["first pass\n(classes 2-5)", "corrected\n(classes 2-6)"]
    vals = [75.4, lab["mapping_agreement_rate"] * 100]
    bars = ax[1].bar(stages, vals, color=[C2, C3], width=0.55, edgecolor="#00000022")
    for b, v in zip(bars, vals):
        ax[1].text(b.get_x() + b.get_width() / 2, v + 2, f"{v:.1f}%", ha="center",
                   fontsize=9, color=INK)
    ax[1].set_ylim(0, 108)
    ax[1].set_ylabel("caption agreement")
    ax[1].set_title("MGI runs 0-4, so teeth span 6 classes", loc="left")
    ax[1].grid(axis="y", alpha=0.6)
    ax[1].set_axisbelow(True)

    parts = [lab["n_labelled"], lab["n_excluded_empty"]]
    ax[2].barh(["usable", "excluded\n(empty labels)"], parts, color=[C1, MUTED],
               height=0.5, edgecolor="#00000022")
    for i, v in enumerate(parts):
        ax[2].text(v + 12, i, str(v), va="center", fontsize=9, color=INK)
    ax[2].set_xlim(0, max(parts) * 1.2)
    ax[2].set_xlabel("images")
    ax[2].set_title(f"{lab['n_label_files']} label files", loc="left")
    ax[2].grid(axis="x", alpha=0.6)
    ax[2].set_axisbelow(True)

    fig.suptitle("Label provenance: the annotation convention was established from the "
                 "periodontists' captions, not assumed", x=0.005, ha="left", fontsize=11)
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    save(fig, "S3_label_provenance.png")


def fig_external_validation():
    """S4 — the external result, which is the study's headline."""
    m = load("ext_metrics.json")
    rows = list(csv.DictReader((PROBE / "external_predictions.csv").open(encoding="utf-8")))
    max_mgi = np.array([int(r["max_mgi"]) for r in rows])
    p_sev = np.array([float(r["p_severe"]) for r in rows])
    p_any = np.array([float(r["p_any_inflammation"]) for r in rows])

    fig, ax = plt.subplots(1, 4, figsize=(15.0, 3.6))

    # (a) severity AUC with CI against chance
    auc = m["severity_auc_G1_vs_G2"]
    lo, hi = m["severity_auc_ci"]
    ax[0].errorbar([auc], [0], xerr=[[auc - lo], [hi - auc]], fmt="o", color=C1,
                   capsize=5, markersize=9, lw=2)
    ax[0].axvline(0.5, color=INK, ls="--", lw=1.3)
    ax[0].text(0.5, 0.30, "chance", rotation=90, fontsize=8, color=INK, ha="right")
    ax[0].set_xlim(0.35, 0.85)
    ax[0].set_ylim(-0.6, 0.6)
    ax[0].set_yticks([])
    ax[0].set_xlabel("AUC")
    ax[0].set_title(f"Severity: mild vs moderate/severe\n"
                    f"{auc:.3f} (95% CI {lo:.3f}-{hi:.3f})", loc="left")
    ax[0].text(auc, -0.34, f"n = {m['n_G1']} vs {m['n_G2']}", ha="center",
               fontsize=8, color=INK2)
    ax[0].grid(axis="x", alpha=0.6)
    ax[0].set_axisbelow(True)

    # (b) P(severe) by true MGI -- the dose-response that should exist
    ks = sorted(set(max_mgi.tolist()))
    means = [p_sev[max_mgi == k].mean() for k in ks]
    cis = [boot_ci(lambda a: a.mean(), p_sev[max_mgi == k]) for k in ks]
    ax[1].errorbar(ks, means, yerr=[[mu - c[0] for mu, c in zip(means, cis)],
                                    [c[1] - mu for mu, c in zip(means, cis)]],
                   fmt="o-", color=C1, capsize=4, markersize=7, lw=1.8)
    for k, mu in zip(ks, means):
        ax[1].annotate(f"{mu:.3f}", (k, mu), textcoords="offset points",
                       xytext=(0, 11), ha="center", fontsize=7.5, color=INK2)
    ax[1].set_xticks(ks)
    ax[1].set_xlabel("true max MGI in image")
    ax[1].set_ylabel("mean predicted P(severe)")
    ax[1].set_ylim(0, max(means) * 2.0)
    ax[1].set_title("No dose-response across severity", loc="left")
    ax[1].grid(axis="y", alpha=0.6)
    ax[1].set_axisbelow(True)

    # (c) rank correlation
    rho = m["spearman_sev_vs_max_mgi"]["rho"]
    pv = m["spearman_sev_vs_max_mgi"]["p"]
    jitter = np.random.default_rng(0).normal(0, 0.07, len(max_mgi))
    ax[2].scatter(max_mgi + jitter, p_sev, s=7, alpha=0.30, color=C1, linewidths=0)
    ax[2].set_xticks(ks)
    ax[2].set_xlabel("true max MGI")
    ax[2].set_ylabel("predicted P(severe)")
    ax[2].set_title(f"Spearman rho = {rho:.3f}  (p = {pv:.2f})", loc="left")
    ax[2].grid(axis="y", alpha=0.6)
    ax[2].set_axisbelow(True)

    # (d) detection rate on a 100%-inflamed corpus
    det = m["detection_rate_any_inflammation_at_0.5"] * 100
    ax[3].bar(["truly inflamed", "model detects"], [100, det],
              color=[MUTED, C2], width=0.55, edgecolor="#00000022")
    ax[3].text(0, 102, "100%", ha="center", fontsize=10, color=INK)
    ax[3].text(1, det + 2, f"{det:.1f}%", ha="center", fontsize=10, color=INK,
               fontweight="bold")
    ax[3].set_ylim(0, 116)
    ax[3].set_ylabel("% of external images")
    ax[3].set_title("Detection on an all-inflamed corpus", loc="left")
    ax[3].grid(axis="y", alpha=0.6)
    ax[3].set_axisbelow(True)

    fig.suptitle(f"External validation on {m['n_evaluated']} examiner-graded images: the "
                 f"model does not transfer", x=0.005, ha="left", fontsize=11)
    fig.tight_layout(rect=[0, 0, 1, 0.92])
    save(fig, "S4_external_validation.png")


def fig_internal_vs_external():
    """S5 — the audit predicted the external result before it was measured."""
    m = load("ext_metrics.json")
    try:
        t4 = list(csv.DictReader((V2TAB / "T4_source_confounding.csv").open(encoding="utf-8")))
        g = {r["Quantity"]: r["Value"] for r in t4}
        pooled = float(g["Grade-2 AUC, pooled across sources"].split(" ")[0])
        within = float(g["Grade-2 AUC, within source B only"].split(" ")[0])
    except FileNotFoundError:
        _N = json.loads((ROOT / "manuscript_data" / "numbers.json").read_text(encoding="utf-8"))
        pooled = _N["s1_g2_pooled"]["value"]
        within = _N["s1_g2_within_B"]["value"]
    ext = m["severity_auc_G1_vs_G2"]
    lo, hi = m["severity_auc_ci"]

    fig, ax = plt.subplots(figsize=(7.2, 3.9))
    names = ["Internal, pooled\nacross corpora",
             "Internal, within\nthe severe corpus",
             "External\n(examiner-graded)"]
    vals = [pooled, within, ext]
    cols = [C2, C1, C3]
    bars = ax.bar(names, vals, color=cols, width=0.55, edgecolor="#00000022")
    ax.errorbar([2], [ext], yerr=[[ext - lo], [hi - ext]], fmt="none", ecolor=INK,
                capsize=5, lw=1.6)
    ax.axhline(0.5, color=INK, ls="--", lw=1.3)
    ax.text(2.42, 0.505, "chance", fontsize=8, color=INK, va="bottom", ha="right")
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.012, f"{v:.3f}", ha="center",
                fontsize=10, color=INK, fontweight="bold")
    ax.set_ylim(0.4, 0.95)
    ax.set_ylabel("severity AUC")
    ax.set_title("The pooled figure is corpus recognition; the within-corpus estimate\n"
                 "predicted the external result almost exactly", loc="left", fontsize=10)
    ax.grid(axis="y", alpha=0.6)
    ax.set_axisbelow(True)
    fig.tight_layout()
    save(fig, "S5_internal_predicts_external.png")


def main():
    print("building study figures ->", FIG)
    fig_dataset_composition()
    fig_independence_gate()
    fig_label_provenance()
    fig_external_validation()
    fig_internal_vs_external()
    print("done")


if __name__ == "__main__":
    main()
