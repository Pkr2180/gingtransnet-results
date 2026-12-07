"""Reproduce every quantitative claim in AUDIT.md from saved artefacts.

Reads only files already in the repo (no GPU, no network):
  study3_results/study3/metrics/{val,test}_results.npz
  study3_results/study3/checkpoints/gingtransnet_best.pt
  study3_results/ablation/ablation/*/metrics/history.json
  external_validation/liu2024_oral_screening/external_validation_predictions.csv

Usage:  python audit_checks.py
Exit code 0 = every assertion held.
"""
from __future__ import annotations

import csv
import json
import math
from collections import Counter
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parent
METRICS = ROOT / "study3_results" / "study3" / "metrics"
CKPT = ROOT / "study3_results" / "study3" / "checkpoints" / "gingtransnet_best.pt"
ABL = ROOT / "study3_results" / "ablation" / "ablation"
EXT = ROOT / "external_validation" / "liu2024_oral_screening"

# source A (the "Mendeley"-named Roboflow export) occupies the first 378 rows of each
# non-training split; source B (Roboflow gum-diseases) is appended after it.
N_SOURCE_A = 378

RNG = np.random.default_rng(0)


def load(split: str):
    d = np.load(METRICS / f"{split}_results.npz")
    logits = d["logits"]
    labels = d["labels"].astype(int)
    return logits, labels, 1.0 / (1.0 + np.exp(-logits))


def boot_ci(y, s, n=5000):
    vals = []
    for _ in range(n):
        i = RNG.integers(0, len(y), len(y))
        if len(np.unique(y[i])) == 2:
            vals.append(roc_auc_score(y[i], s[i]))
    return np.percentile(vals, [2.5, 97.5])


def head(title):
    print(f"\n{title}\n" + "-" * len(title))


def main() -> None:
    failures = []

    def check(name, ok, detail=""):
        print(f"  [{'PASS' if ok else 'FAIL'}] {name}{' -- ' + detail if detail else ''}")
        if not ok:
            failures.append(name)

    # ── B1: rank-inverted CORAL head ────────────────────────────────────────
    head("B1  CORAL head is rank-inverted (b2 > b1)")
    for split in ("val", "test"):
        logits, labels, probs = load(split)
        offset = np.unique(np.round(logits[:, 1] - logits[:, 0], 4))
        check(f"{split}: threshold offset is a single constant",
              offset.size == 1, f"offset = +{offset[0]}")
        # strict inequality holds wherever float32 sigmoid has not saturated;
        # at saturation both probabilities pin to exactly 0.0 or 1.0.
        sat = (probs[:, 0] == probs[:, 1])
        check(f"{split}: P(y>=2) >= P(y>=1) for every sample, strict where unsaturated",
              bool(np.all(probs[:, 1] >= probs[:, 0])) and bool(np.all(probs[~sat, 1] > probs[~sat, 0])),
              f"{int(sat.sum())}/{len(sat)} rows saturated")

        p1 = probs[:, 0] - probs[:, 1]
        check(f"{split}: reconstructed P(mild) is non-positive everywhere",
              bool(np.all(p1 <= 0)), f"min {p1.min():.3f}, max {p1.max():.3f}")

        pmat = np.stack([1 - probs[:, 0], p1, probs[:, 1]], 1).clip(0, 1)
        pmat /= pmat.sum(1, keepdims=True)
        check(f"{split}: P(mild) is identically zero after clip+renorm",
              bool(np.all(pmat[:, 1] == 0)))

        aucs = [roc_auc_score((labels == k).astype(int), pmat[:, k]) for k in range(3)]
        check(f"{split}: Mild one-vs-rest AUC is exactly 0.5 by construction",
              aucs[1] == 0.5)
        print(f"        per-class OVR AUC: G0 {aucs[0]:.4f}  G1 {aucs[1]:.4f}  G2 {aucs[2]:.4f}"
              f"  -> macro {np.mean(aucs):.4f}")

        preds = (probs > 0.5).sum(1)
        check(f"{split}: pred==2 is identical to P(y>=1)>0.5",
              bool(np.all((preds == 2) == (probs[:, 0] > 0.5))))
        print(f"        prediction distribution: {dict(sorted(Counter(preds.tolist()).items()))}")

    # ── B2: second threshold never received a gradient ──────────────────────
    head("B2  coral.delta moved only by weight decay (no data gradient)")
    import torch  # imported late so B1/B3 still run without torch

    ck = torch.load(CKPT, map_location="cpu", weights_only=False)
    delta = float(ck["model_state_dict"]["coral.delta"].item())
    lr0, eta_min, wd, epochs, bs, n_train = 2e-4, 1e-6, 0.01, 150, 16, 1764
    total_steps = (n_train // bs) * epochs
    lr_sum = sum(eta_min + 0.5 * (lr0 - eta_min) * (1 + math.cos(math.pi * i / total_steps))
                 for i in range(total_steps))
    predicted = 1.0 * math.exp(-wd * lr_sum)
    check("coral.delta matches pure-weight-decay prediction to 3 decimals",
          abs(delta - predicted) < 5e-4,
          f"checkpoint {delta:.4f} vs decay-only {predicted:.4f} (init 1.0)")
    check("softplus(delta) equals the observed logit offset",
          abs(math.log1p(math.exp(delta)) - 1.3012) < 1e-3,
          f"softplus({delta:.4f}) = {math.log1p(math.exp(delta)):.4f}")
    print(f"        checkpoint epoch = {ck['epoch']} (best_auc {ck['best_auc']:.4f})")

    # ── B3: severe signal is dataset-source detection ───────────────────────
    head("B3  class-2 discrimination is source detection, not severity")
    for split in ("val", "test"):
        _, labels, probs = load(split)
        score = probs[:, 1]
        src_b = np.zeros(len(labels), bool)
        src_b[N_SOURCE_A:] = True

        full = roc_auc_score((labels == 2).astype(int), score)
        within = roc_auc_score((labels[src_b] == 2).astype(int), score[src_b])
        src_auc = roc_auc_score(src_b.astype(int), score)
        check(f"{split}: within-source-B severe AUC is below chance",
              within < 0.5, f"full split {full:.3f} -> within source B {within:.3f}")
        check(f"{split}: the same score detects dataset source",
              src_auc > 0.85, f"source A vs B AUC {src_auc:.3f}")
        print(f"        mean score: source A {score[~src_b].mean():.2f}, "
              f"source B {score[src_b].mean():.2f}")
        for tag, mask in (("A", ~src_b), ("B", src_b)):
            y = (labels[mask] > 0).astype(int)
            print(f"        any-disease AUC within source {tag} "
                  f"(n={mask.sum()}): {roc_auc_score(y, probs[mask, 0]):.4f}")

    # ── M1: validation rows are reused as test rows ─────────────────────────
    head("M1  the source-B block is shared between val and test")
    _, vlab, _ = load("val")
    _, tlab, _ = load("test")
    check("val[378:] and test[378:] are byte-identical",
          bool(np.array_equal(vlab[N_SOURCE_A:], tlab[N_SOURCE_A:])),
          f"{len(vlab) - N_SOURCE_A} shared rows = {100 * (len(vlab) - N_SOURCE_A) / len(vlab):.1f}% of the test split")
    check("all severe cases live in the shared block",
          int((vlab[:N_SOURCE_A] == 2).sum()) == 0,
          f"severe in shared block: {int((vlab[N_SOURCE_A:] == 2).sum())}, "
          f"severe outside it: {int((vlab[:N_SOURCE_A] == 2).sum())}")

    # ── B4: Roboflow augmentation copies straddle the splits ────────────────
    head("B4  augmented copies of training images leak into val and test")
    import re as _re

    rows_a = list(csv.DictReader((ROOT / "provenance" /
                                  "Mendeley_Gingivitis__labels.csv").open(encoding="utf-8")))
    base = lambda fn: fn.split("_jpg.rf.")[0]
    groups = {}
    for i, r in enumerate(rows_a):
        groups.setdefault(base(r["filename"]), []).append(i)
    n_tripled = sum(1 for v in groups.values() if len(v) > 1)
    check("source A is 2520 rows over fewer unique source images",
          len(rows_a) == 2520 and len(groups) < len(rows_a),
          f"{len(rows_a)} rows -> {len(groups)} source images ({n_tripled} duplicated)")

    idx = np.random.RandomState(42).permutation(len(rows_a)).tolist()
    n_tr, n_v = int(len(rows_a) * 0.70), int(len(rows_a) * 0.15)
    split = np.empty(len(rows_a), dtype=object)
    for i in idx[:n_tr]:
        split[i] = "train"
    for i in idx[n_tr:n_tr + n_v]:
        split[i] = "val"
    for i in idx[n_tr + n_v:]:
        split[i] = "test"
    train_bases = {base(rows_a[i]["filename"]) for i in idx[:n_tr]}
    va = [rows_a[i] for i in idx[n_tr:n_tr + n_v]]
    te = [rows_a[i] for i in idx[n_tr + n_v:]]
    leak_v = sum(1 for r in va if base(r["filename"]) in train_bases)
    leak_t = sum(1 for r in te if base(r["filename"]) in train_bases)
    check("validation contains augmented copies of training images", leak_v > 0,
          f"{leak_v}/{len(va)} = {100*leak_v/len(va):.1f}%")
    check("test contains augmented copies of training images", leak_t > 0,
          f"{leak_t}/{len(te)} = {100*leak_t/len(te):.1f}%")

    for split_name, recs in (("val", va), ("test", te)):
        _, labels, probs = load(split_name)
        recon = np.array([int(r["label_int"]) for r in recs])
        if not np.array_equal(labels[:N_SOURCE_A], recon):
            check(f"{split_name}: npz row order maps to filenames", False)
            continue
        check(f"{split_name}: npz row order maps to filenames", True,
              "labels reconstruct exactly from the seeded split")
        leaked = np.array([base(r["filename"]) in train_bases for r in recs])
        yy = (labels[:N_SOURCE_A] > 0).astype(int)
        ss = probs[:N_SOURCE_A, 0]
        print(f"        binary AUC  all rows {roc_auc_score(yy, ss):.4f} (n={len(yy)}) | "
              f"leaked {roc_auc_score(yy[leaked], ss[leaked]):.4f} (n={leaked.sum()}) | "
              f"leak-free {roc_auc_score(yy[~leaked], ss[~leaked]):.4f} (n={(~leaked).sum()})")

    # ── M3: ablation numbers are epoch-1 values ─────────────────────────────
    head("M3  ablation AUCs are epoch-1 values from 5-epoch runs")
    for d in sorted(p for p in ABL.glob("*/*/metrics/history.json")):
        h = json.loads(d.read_text())
        name = d.parents[1].name
        check(f"{name}: validation evaluated at epoch 1 only",
              h.get("eval_epochs") == [1],
              f"eval_epochs={h.get('eval_epochs')}, epochs trained={len(h.get('train_loss_total', []))}, "
              f"best_auc={h.get('best_auc', float('nan')):.4f}")

    # ── Defensible numbers ──────────────────────────────────────────────────
    head("Defensible metrics (with bootstrap CIs)")
    for split, epoch in (("val", 140), ("test", 150)):
        _, labels, probs = load(split)
        m = np.zeros(len(labels), bool)
        m[:N_SOURCE_A] = True
        y, s = (labels[m] > 0).astype(int), probs[m, 0]
        lo, hi = boot_ci(y, s)
        print(f"  within-source-A binary AUC, {split} (epoch {epoch}): "
              f"{roc_auc_score(y, s):.4f} (95% CI {lo:.3f}-{hi:.3f}), n={m.sum()}")

    rows = list(csv.DictReader((EXT / "external_validation_predictions.csv").open(encoding="utf-8")))
    y = np.array([int(r["true_binary"]) for r in rows])
    s = np.array([float(r["prob_ge_grade1"]) for r in rows])
    lo, hi = boot_ci(y, s)
    print(f"  external (Liu) binary AUC: {roc_auc_score(y, s):.4f} "
          f"(95% CI {lo:.3f}-{hi:.3f}), n={len(y)}")
    summary = json.loads((EXT / "external_validation_summary.json").read_text())
    print(f"  external attrition: {summary['n_evaluated']}/{summary['n_manifest_sample']} downloaded "
          f"(by label: {summary['downloaded_by_label']})")

    head("Result")
    if failures:
        print(f"  {len(failures)} assertion(s) did NOT reproduce: {failures}")
        raise SystemExit(1)
    print("  All audit assertions reproduced.")


if __name__ == "__main__":
    main()
