"""Tables and figures for the v3 tooth-level MGI study.

Reads only saved arrays:
    v3_results/oof_*.npz          out-of-fold probabilities per arm
    v3_results/run_manifest.json  fold histories, provenance, CV description
    ext_probe/ext_metrics.json    the external result from the v2 model
    v2_results/tables/*.csv       the v2 (folder-label) results, for contrast

Nothing is typed: every number below is computed here and written to
v3_results/tables/*.csv, then rendered into the figures.

    python build_v3_results.py
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (cohen_kappa_score, confusion_matrix, matthews_corrcoef,
                             precision_recall_fscore_support, roc_auc_score, roc_curve)

ROOT = Path(__file__).resolve().parent
RES = ROOT / "v3_results"
TAB = RES / "tables"
FIG = RES / "figures"
PROBE = ROOT / "ext_probe"
V2TAB = ROOT / "v2_results" / "tables"
for d in (TAB, FIG):
    d.mkdir(parents=True, exist_ok=True)

MGI_RAMP = ["#ffffb2", "#fecc5c", "#fd8d3c", "#f03b20", "#bd0026"]
MGI_NAME = {0: "MGI 0", 1: "MGI 1", 2: "MGI 2", 3: "MGI 3", 4: "MGI 4"}
C1, C2, C3, C4 = "#2a78d6", "#eb6834", "#1baf7a", "#4a3aa7"
INK, INK2, MUTED = "#0b0b0b", "#52514e", "#9a9a96"
ARM_LABEL = {"full": "GingTransNet (CORAL)", "softmax_ce": "softmax baseline",
             "no_moco": "no contrastive", "no_hsv": "no spectral tokeniser"}

plt.rcParams.update({
    "figure.dpi": 200, "savefig.dpi": 300, "font.size": 9,
    "axes.titlesize": 10, "axes.labelsize": 9,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.edgecolor": "#c8c8c4", "axes.labelcolor": INK2,
    "xtick.color": INK2, "ytick.color": INK2,
    "grid.color": "#e8e8e4", "grid.linewidth": 0.8, "legend.frameon": False,
})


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
    return tuple(np.percentile(vals, [2.5, 97.5])) if vals else (np.nan, np.nan)


def fmt(v, ci=None):
    return f"{v:.3f}" if ci is None else f"{v:.3f} ({ci[0]:.3f}–{ci[1]:.3f})"


def write(df, name, note=""):
    df.to_csv(TAB / f"{name}.csv", index=False)
    with (TAB / f"{name}.tex").open("w", encoding="utf-8") as f:
        f.write(df.to_latex(index=False, escape=False))
    print(f"  {name}.csv  ({len(df)} rows){'  ' + note if note else ''}")


def save(fig, name):
    fig.savefig(FIG / name, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"  {name}")


def load_arm(arm):
    p = RES / f"oof_{arm}.npz"
    return np.load(p, allow_pickle=True) if p.exists() else None


def main():
    man = json.loads((RES / "run_manifest.json").read_text(encoding="utf-8"))
    arms = [a for a in ("full", "softmax_ce", "no_moco", "no_hsv")
            if (RES / f"oof_{a}.npz").exists()]
    if not arms:
        raise SystemExit(f"no oof_*.npz under {RES}")
    D = load_arm("full") if "full" in arms else load_arm(arms[0])
    cov = D["covered"].astype(bool)
    y = D["labels"].astype(int)[cov]
    P = D["probs"][cov]
    pred = P.argmax(1)
    fold = D["fold"].astype(int)[cov]
    groups = D["group"].astype(str)[cov]
    present = sorted(set(y.tolist()))
    print(f"arms: {arms}   teeth with out-of-fold predictions: {cov.sum()}/{len(cov)}")

    # ── T1 dataset ───────────────────────────────────────────────────────────
    rows = [{"Grade": MGI_NAME[k], "Teeth": int((y == k).sum()),
             "% of teeth": f"{100*(y==k).mean():.1f}%"} for k in present]
    rows.append({"Grade": "total", "Teeth": int(len(y)), "% of teeth": "100.0%"})
    write(pd.DataFrame(rows), "V1_tooth_composition")

    # ── T2 headline performance ──────────────────────────────────────────────
    def block(mask, label):
        yy, pp, pr = y[mask], P[mask], pred[mask]
        r = {"Stratum": label, "N teeth": int(mask.sum())}
        aucs = []
        for k in present:
            yk = (yy == k).astype(int)
            if len(set(yk.tolist())) < 2:
                r[f"{MGI_NAME[k]} AUC"] = "n/a"
                continue
            a = roc_auc_score(yk, pp[:, k])
            r[f"{MGI_NAME[k]} AUC"] = fmt(a, boot_ci(lambda u, v: roc_auc_score(u, v), yk, pp[:, k]))
            aucs.append(a)
        r["Macro AUC"] = f"{np.mean(aucs):.3f}" if aucs else "n/a"
        r["QWK"] = fmt(cohen_kappa_score(yy, pr, weights="quadratic"),
                       boot_ci(lambda u, v: cohen_kappa_score(u, v, weights="quadratic"), yy, pr))
        r["MCC"] = f"{matthews_corrcoef(yy, pr):.3f}"
        r["Accuracy"] = f"{(yy == pr).mean():.3f}"
        r["Ordinal MAE"] = f"{np.abs(yy - pr).mean():.3f}"
        r["Within 1 grade"] = f"{(np.abs(yy - pr) <= 1).mean():.3f}"
        return r

    t2 = pd.DataFrame([block(np.ones(len(y), bool), "All teeth (out-of-fold)")]
                      + [block(fold == k, f"fold {k}") for k in sorted(set(fold.tolist()))])
    write(t2, "V2_cv_performance")

    # ── T3 per-grade ─────────────────────────────────────────────────────────
    pr_, rc_, f1_, sup = precision_recall_fscore_support(
        y, pred, labels=present, zero_division=0)
    t3 = pd.DataFrame([{
        "Grade": MGI_NAME[k], "Precision": f"{pr_[i]:.3f}",
        "Recall": fmt(rc_[i], boot_ci(
            lambda a, b: (b[a == k] == k).mean() if (a == k).any() else np.nan, y, pred)),
        "F1": f"{f1_[i]:.3f}", "Support": int(sup[i])}
        for i, k in enumerate(present)])
    write(t3, "V3_per_grade")

    # ── T4 confusion ─────────────────────────────────────────────────────────
    cm = confusion_matrix(y, pred, labels=present)
    t4 = pd.DataFrame(cm, index=[f"true {MGI_NAME[k]}" for k in present],
                      columns=[f"pred {MGI_NAME[k]}" for k in present]).reset_index()
    t4 = t4.rename(columns={"index": ""})
    write(t4, "V4_confusion")

    # ── T5 conformal ─────────────────────────────────────────────────────────
    rows = []
    folds_info = man["summary"]["arms"].get("full", {}).get("folds", [])
    if folds_info and folds_info[0].get("conformal"):
        for a in sorted(folds_info[0]["conformal"]):
            covs = [f["conformal"][a]["coverage"] for f in folds_info if a in f["conformal"]]
            szs = [f["conformal"][a]["mean_set_size"] for f in folds_info if a in f["conformal"]]
            rows.append({"Alpha": a, "Target coverage": f"{1-float(a):.2f}",
                         "Empirical coverage (mean ± SD)":
                             f"{np.mean(covs):.3f} ± {np.std(covs):.3f}",
                         "Mean set size": f"{np.mean(szs):.2f}"})
        write(pd.DataFrame(rows), "V5_conformal")

    # ── T6 ablation ──────────────────────────────────────────────────────────
    rows = []
    for arm in arms:
        Da = load_arm(arm)
        ca = Da["covered"].astype(bool)
        ya, Pa = Da["labels"].astype(int)[ca], Da["probs"][ca]
        pa = Pa.argmax(1)
        aucs = [roc_auc_score((ya == k).astype(int), Pa[:, k]) for k in sorted(set(ya.tolist()))
                if len(set((ya == k).astype(int).tolist())) == 2]
        q = cohen_kappa_score(ya, pa, weights="quadratic")
        eps = [f.get("best_epoch") for f in man["summary"]["arms"].get(arm, {}).get("folds", [])]
        rows.append({"Arm": ARM_LABEL.get(arm, arm),
                     "Macro AUC": f"{np.mean(aucs):.3f}",
                     "QWK": fmt(q, boot_ci(
                         lambda u, v: cohen_kappa_score(u, v, weights="quadratic"), ya, pa)),
                     "MCC": f"{matthews_corrcoef(ya, pa):.3f}",
                     "Accuracy": f"{(ya == pa).mean():.3f}",
                     "Ordinal MAE": f"{np.abs(ya - pa).mean():.3f}",
                     "Median epoch": int(np.median([e for e in eps if e])) if any(eps) else "n/a"})
    write(pd.DataFrame(rows), "V6_ablation")

    # ── T7 label quality: folder labels vs examiner labels ───────────────────
    ext = json.loads((PROBE / "ext_metrics.json").read_text())
    rows = [{
        "Study": "v2  folder-name labels, whole image",
        "Labels": "Roboflow folder names",
        "Task": "3 grades, image level",
        "Internal QWK": _v2_qwk(),
        "External severity AUC": fmt(ext["severity_auc_G1_vs_G2"],
                                     tuple(ext["severity_auc_ci"])),
    }, {
        "Study": "v3  examiner MGI, tooth level",
        "Labels": "3 periodontists, MGI 0–4",
        "Task": "5 grades, tooth level",
        "Internal QWK": t2.iloc[0]["QWK"],
        "External severity AUC": "n/a (this IS the examiner corpus)",
    }]
    write(pd.DataFrame(rows), "V7_label_quality_contrast")

    # ── T9 paired ablation test ──────────────────────────────────────────────
    # Separate per-arm CIs are NOT a test of a difference: the arms share the same
    # teeth, so the comparison must be paired on the identical bootstrap resample.
    def qwk_of(yy, PP):
        return cohen_kappa_score(yy, PP.argmax(1), weights="quadratic")

    rng = np.random.default_rng(0)
    Pfull = load_arm("full")
    cf = Pfull["covered"].astype(bool)
    yv, Pv = Pfull["labels"].astype(int)[cf], Pfull["probs"][cf]
    rows = []
    for arm in [a for a in arms if a != "full"]:
        Da = load_arm(arm)
        ca = Da["covered"].astype(bool)
        Pb = Da["probs"][ca]
        diffs = []
        for _ in range(4000):
            i = rng.integers(0, len(yv), len(yv))
            if len(set(yv[i].tolist())) < 2:
                continue
            diffs.append(qwk_of(yv[i], Pv[i]) - qwk_of(yv[i], Pb[i]))
        diffs = np.array(diffs)
        lo, hi = np.percentile(diffs, [2.5, 97.5])
        rows.append({
            "Comparison": f"CORAL ordinal head  vs  {ARM_LABEL.get(arm, arm)}",
            "Delta QWK (paired)": f"{diffs.mean():+.4f} ({lo:+.4f}, {hi:+.4f})",
            "P(delta <= 0)": f"{float((diffs <= 0).mean()):.4f}",
            "Conclusion": "favours CORAL" if lo > 0 else
                          ("favours comparator" if hi < 0 else "no difference"),
        })
    write(pd.DataFrame(rows), "V9_paired_ablation_test",
          "paired on identical resamples")

    # ── T8 parameters ────────────────────────────────────────────────────────
    mp = (man["summary"]["arms"].get("full", {}).get("folds") or [{}])[0].get("model_params", {})
    if mp:
        tot = mp.get("total", 1)
        write(pd.DataFrame([{"Module": k, "Parameters": f"{v:,}",
                             "Percentage": f"{100*v/max(tot,1):.1f}%"}
                            for k, v in mp.items()]), "V8_parameters")

    # ════════════════ figures ════════════════════════════════════════════════
    # F1 ROC per MGI level
    fig, ax = plt.subplots(figsize=(4.6, 4.3))
    for k in present:
        yk = (y == k).astype(int)
        if len(set(yk.tolist())) < 2:
            continue
        fpr, tpr, _ = roc_curve(yk, P[:, k])
        a = roc_auc_score(yk, P[:, k])
        ax.plot(fpr, tpr, lw=2, color=MGI_RAMP[k], label=f"{MGI_NAME[k]}  {a:.3f}")
    ax.plot([0, 1], [0, 1], ls="--", lw=1.1, color=MUTED)
    ax.set_xlabel("false positive rate")
    ax.set_ylabel("true positive rate")
    ax.set_title("Out-of-fold discrimination by MGI grade", loc="left")
    ax.legend(fontsize=8, loc="lower right", title="one-vs-rest AUC",
              title_fontsize=8)
    ax.grid(alpha=0.5)
    ax.set_axisbelow(True)
    fig.tight_layout()
    save(fig, "V1_roc_by_grade.png")

    # F2 confusion matrix, row-normalised
    fig, ax = plt.subplots(figsize=(5.0, 4.4))
    cmn = cm / cm.sum(1, keepdims=True).clip(min=1)
    im = ax.imshow(cmn, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(len(present)), [MGI_NAME[k] for k in present])
    ax.set_yticks(range(len(present)), [MGI_NAME[k] for k in present])
    for i in range(len(present)):
        for j in range(len(present)):
            ax.text(j, i, f"{cm[i,j]}\n{cmn[i,j]*100:.0f}%", ha="center", va="center",
                    fontsize=7.5, color="white" if cmn[i, j] > 0.5 else INK)
    ax.set_xlabel("predicted")
    ax.set_ylabel("true (periodontist MGI)")
    ax.set_title("Out-of-fold confusion, row-normalised", loc="left")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="row fraction")
    fig.tight_layout()
    save(fig, "V2_confusion.png")

    # F3 predicted vs true (ordinal dose-response)
    fig, ax = plt.subplots(figsize=(5.2, 4.0))
    exp_grade = (P * np.arange(P.shape[1])).sum(1)
    data = [exp_grade[y == k] for k in present]
    bp = ax.boxplot(data, positions=present, widths=0.6, patch_artist=True,
                    showfliers=False, medianprops=dict(color=INK, lw=1.6))
    for patch, k in zip(bp["boxes"], present):
        patch.set_facecolor(MGI_RAMP[k])
        patch.set_edgecolor("#00000033")
    ax.plot(present, [np.mean(exp_grade[y == k]) for k in present], "o-",
            color=C1, lw=1.8, markersize=6, label="mean predicted")
    ax.plot(present, present, ls="--", lw=1.2, color=MUTED, label="perfect agreement")
    ax.set_xticks(present, [MGI_NAME[k] for k in present])
    ax.set_xlabel("true MGI (periodontist)")
    ax.set_ylabel("expected predicted grade")
    ax.set_title("Dose-response against examiner grade", loc="left")
    ax.legend(fontsize=8)
    ax.grid(axis="y", alpha=0.5)
    ax.set_axisbelow(True)
    fig.tight_layout()
    save(fig, "V3_dose_response.png")

    # F4 ablation
    fig, ax = plt.subplots(1, 2, figsize=(9.4, 3.8))
    t6 = pd.read_csv(TAB / "V6_ablation.csv")
    names = list(t6["Arm"])
    qwks = [float(str(v).split(" ")[0]) for v in t6["QWK"]]
    los = [float(str(v).split("(")[1].split("–")[0]) if "(" in str(v) else np.nan
           for v in t6["QWK"]]
    his = [float(str(v).split("–")[1].rstrip(")")) if "–" in str(v) else np.nan
           for v in t6["QWK"]]
    cols = [C1, C2, C3, C4][:len(names)]
    ax[0].bar(range(len(names)), qwks, color=cols, width=0.6, edgecolor="#00000022")
    ax[0].errorbar(range(len(names)), qwks,
                   yerr=[np.array(qwks) - np.array(los), np.array(his) - np.array(qwks)],
                   fmt="none", ecolor=INK, capsize=4, lw=1.3)
    ax[0].set_xticks(range(len(names)), names, rotation=18, ha="right", fontsize=8)
    ax[0].set_ylabel("quadratic weighted kappa")
    ax[0].set_title("Ordinal agreement by arm", loc="left")
    ax[0].grid(axis="y", alpha=0.5)
    ax[0].set_axisbelow(True)

    macro = [float(v) for v in t6["Macro AUC"]]
    ax[1].bar(range(len(names)), macro, color=cols, width=0.6, edgecolor="#00000022")
    ax[1].axhline(0.5, ls="--", lw=1.2, color=INK)
    ax[1].text(len(names) - 0.4, 0.507, "chance", fontsize=8, color=INK, ha="right")
    ax[1].set_xticks(range(len(names)), names, rotation=18, ha="right", fontsize=8)
    ax[1].set_ylabel("macro AUC")
    ax[1].set_title("Discrimination by arm", loc="left")
    ax[1].set_ylim(0.4, max(macro) * 1.12)
    ax[1].grid(axis="y", alpha=0.5)
    ax[1].set_axisbelow(True)
    fig.suptitle("Ablation at matched budget on the identical out-of-fold partition",
                 x=0.005, ha="left", fontsize=11)
    fig.tight_layout(rect=[0, 0, 1, 0.92])
    save(fig, "V4_ablation.png")

    # F5 training curves
    fig, ax = plt.subplots(1, 2, figsize=(9.4, 3.6))
    for f in man["summary"]["arms"].get("full", {}).get("folds", []):
        h = f.get("history", {})
        if h.get("eval_epochs"):
            ax[0].plot(h["eval_epochs"], h["val_loss"], lw=1.4, alpha=0.85,
                       label=f"fold {f['fold']}")
            ax[1].plot(h["eval_epochs"], h["val_qwk"], lw=1.4, alpha=0.85)
    ax[0].set_xlabel("epoch")
    ax[0].set_ylabel("inner-validation loss")
    ax[0].set_title("Selection criterion", loc="left")
    ax[0].legend(fontsize=7.5, ncol=2)
    ax[0].grid(alpha=0.5)
    ax[0].set_axisbelow(True)
    ax[1].set_xlabel("epoch")
    ax[1].set_ylabel("inner-validation QWK")
    ax[1].set_title("Ordinal agreement during training", loc="left")
    ax[1].grid(alpha=0.5)
    ax[1].set_axisbelow(True)
    fig.tight_layout()
    save(fig, "V5_training_curves.png")

    # F6 conformal
    if (TAB / "V5_conformal.csv").exists():
        t5 = pd.read_csv(TAB / "V5_conformal.csv")
        al = t5["Alpha"].astype(float).values
        emp = np.array([float(str(s).split(" ")[0]) for s in
                        t5["Empirical coverage (mean ± SD)"]])
        sd = np.array([float(str(s).split("±")[1]) for s in
                       t5["Empirical coverage (mean ± SD)"]])
        tgt = 1 - al
        fig, ax = plt.subplots(1, 2, figsize=(9.0, 3.6))
        ax[0].errorbar(tgt, emp, yerr=sd, fmt="o-", color=C1, capsize=4, lw=1.8,
                       markersize=7)
        ax[0].plot([tgt.min(), tgt.max()], [tgt.min(), tgt.max()], ls="--", lw=1.2,
                   color=MUTED, label="perfect calibration")
        ax[0].set_xlabel("target coverage")
        ax[0].set_ylabel("empirical coverage")
        ax[0].set_title("Held-out conformal coverage", loc="left")
        ax[0].legend(fontsize=8)
        ax[0].grid(alpha=0.5)
        ax[0].set_axisbelow(True)
        ax[1].plot(tgt, t5["Mean set size"].astype(float), "o-", color=C2, lw=1.8,
                   markersize=7)
        ax[1].set_xlabel("target coverage")
        ax[1].set_ylabel("mean prediction-set size")
        ax[1].set_title("Set size", loc="left")
        ax[1].grid(alpha=0.5)
        ax[1].set_axisbelow(True)
        fig.tight_layout()
        save(fig, "V6_conformal.png")

    print(f"\ntables -> {TAB}\nfigures -> {FIG}")


def _v2_qwk():
    p = V2TAB / "T2_cv_performance.csv"
    if not p.exists():
        return "n/a"
    for r in csv.DictReader(p.open(encoding="utf-8")):
        if r["Stratum"].startswith("All"):
            return r.get("QWK", "n/a")
    return "n/a"


if __name__ == "__main__":
    main()
