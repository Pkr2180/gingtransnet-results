"""Local CPU tests that each AUDIT.md defect is actually fixed in gingtransnet_v2.

Runs without images or a GPU. Run before spending GPU time:
    python test_v2_fixes.py
"""
from __future__ import annotations

import csv
import math
import re
import sys

import numpy as np
import torch
import torch.nn.functional as F

import gingtransnet_v2 as v2

FAILED = []


def check(name, ok, detail=""):
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}{' -- ' + detail if detail else ''}")
    if not ok:
        FAILED.append(name)


def head(t):
    print(f"\n{t}\n" + "-" * len(t))


# ── B1: CORAL head is now rank-consistent ────────────────────────────────────
head("B1  CORAL head produces monotone cumulative probabilities")
model = v2.build_model({"d_model": 64, "head": "coral"})
b = model.head.biases.detach()
check("bias sequence is decreasing (b2 < b1)", bool(b[1] < b[0]),
      f"b1={b[0]:.4f}, b2={b[1]:.4f}")

h = torch.randn(256, 64) * 3.0
logits = model.head(h).detach().numpy()
probs = v2.ordinal_probs(logits, "coral")
check("P(y>=2) <= P(y>=1) for every sample",
      bool(np.all(1 / (1 + np.exp(-logits[:, 1])) <= 1 / (1 + np.exp(-logits[:, 0])) + 1e-9)))
check("P(mild) >= 0 for every sample (v1: identically zero)",
      bool(np.all(probs[:, 1] >= -1e-9)),
      f"max P(mild) = {probs[:, 1].max():.4f}, n>0 = {(probs[:, 1] > 1e-6).sum()}/{len(probs)}")
check("probabilities sum to 1", bool(np.allclose(probs.sum(1), 1.0)))
gap = float(F.softplus(model.head.delta.detach()))
check("threshold gap exceeds 2*ln2, so the middle grade holds probability mass",
      gap > 2 * math.log(2), f"gap={gap:.3f} (v1 init gap was 1.313)")

z = np.stack([np.linspace(-5, 5, 400), np.linspace(-5, 5, 400) - gap], 1)
pm = v2.ordinal_probs(z, "coral")
check("Mild is predicted somewhere on the score range (CORAL threshold rule)",
      bool((v2.ordinal_preds(pm, "coral") == 1).any()),
      f"{(v2.ordinal_preds(pm, 'coral') == 1).sum()}/400 score values predict Mild")
check("Mild also wins argmax somewhere (probabilities are well shaped)",
      bool((pm.argmax(1) == 1).any()),
      f"{(pm.argmax(1) == 1).sum()}/400 score values, max P(mild)={pm[:,1].max():.3f}")
check("all three grades are reachable",
      len(set(v2.ordinal_preds(pm, "coral").tolist())) == 3,
      f"grades produced: {sorted(set(v2.ordinal_preds(pm, 'coral').tolist()))}")

# ── Mamba: closed-form scan equals the original sequential recurrence ─────────
head("Vectorised SSM scan is mathematically identical to the v1 loop")
blk = v2.build_model({"d_model": 64, "head": "coral"}).blocks[1]
assert type(blk).__name__ == "MambaBlock"
x = torch.randn(3, v2.N_TOKENS, 64)
with torch.no_grad():
    xg, gate = blk.act(blk.proj_in(x)).chunk(2, dim=-1)
    Bs = blk.ssm_B(xg)
    A = torch.exp(-F.softplus(blk.ssm_A_raw))
    hs_loop, h = [], torch.zeros(3, Bs.shape[-1])
    for t in range(v2.N_TOKENS):
        h = A * h + Bs[:, t, :]
        hs_loop.append(h.clone())
    hs_loop = torch.stack(hs_loop, 1)
    hs_vec = blk.scan(Bs)
err = (hs_loop - hs_vec).abs().max().item()
check("closed-form scan matches sequential recurrence", err < 1e-3, f"max abs err = {err:.2e}")
check("scan output is finite (unclamped lag would give inf*0 = NaN)",
      bool(torch.isfinite(hs_vec).all()))
check("SSM decay is strictly contractive (v1 could diverge)",
      bool((A < 1).all()), f"max decay = {A.max():.4f}")

# ── HSV descriptor must reproduce v1 exactly (and be 32-d) ───────────────────
head("Spatial-spectral HSV descriptor matches v1 and is 32-d")
import study3_gingtransnet as v1mod

rng_img = np.random.default_rng(3)
img = rng_img.integers(0, 256, (96, 96, 3), dtype=np.uint8)
f_new = v2.compute_hsv_features(img, 16)
f_old = v1mod.compute_hsv_features(img, 16)
check("descriptor is 32-dimensional per patch", f_new.shape[-1] == 32, f"shape {f_new.shape}")
check("shape matches v1", f_new.shape == f_old.shape, f"v2 {f_new.shape} vs v1 {f_old.shape}")
d = float(np.abs(f_new - f_old).max()) if f_new.shape == f_old.shape else float("nan")
check("values match v1's nested-loop implementation", d < 1e-5, f"max abs diff = {d:.2e}")

# the failure the smoke test caught: 24-d would flatten to 147 tokens, not 196
tok = f_new.shape[0] * f_new.shape[1] * f_new.shape[2] // 32
check("flattens to the token count the fuse layer expects",
      (f_new.size // 32) == f_new.shape[0] * f_new.shape[1],
      f"{f_new.size // 32} tokens for a {f_new.shape[0]}x{f_new.shape[1]} patch grid")

# ── D3: MoCo queue wraps instead of truncating ───────────────────────────────
head("D3  MoCo queue wraps at the boundary")
q = F.normalize(torch.randn(256, 40), dim=0)
ptr = torch.tensor([32])
keys = F.normalize(torch.randn(16, 256), dim=1)
try:
    v2.moco_update_queue(q, ptr, keys)
    check("write crossing the end of the queue succeeds", True,
          f"ptr moved 32 -> {int(ptr)} (queue length 40)")
    check("wrapped slots hold the new keys",
          bool(torch.allclose(q[:, 0], keys[8], atol=1e-6)))
except Exception as e:  # v1 shape-mismatch path
    check("write crossing the end of the queue succeeds", False, repr(e))

# ── B4 / M1: grouping and split disjointness on the real label files ─────────
head("B4/M1  Splits are grouped by source image and mutually disjoint")
rows_a = list(csv.DictReader(open("provenance/Mendeley_Gingivitis__labels.csv", encoding="utf-8")))
rows_b = list(csv.DictReader(open("provenance/Roboflow_Gum__labels.csv", encoding="utf-8")))
samples = ([{"label": int(r["label_int"]), "source": "A",
             "group": v2.source_a_group(r["filename"]), "filename": r["filename"],
             "subclass": v2.source_a_class_prefix(r["filename"])} for r in rows_a]
           + [{"label": int(r["label_int"]), "source": "B",
               "group": v2.source_b_group(r["filename"]), "filename": r["filename"],
               "subclass": "gum"} for r in rows_b])
print(f"  pooled n = {len(samples)} "
      f"(A {len(rows_a)} + B {len(rows_b)}); unique groups = {len({s['group'] for s in samples})}")

folds = v2.make_folds(samples, 5, 42)
groups = np.array([s["group"] for s in samples])
labels = np.array([s["label"] for s in samples])
srcs = np.array([s["source"] for s in samples])

straddle = sum(1 for g in set(groups) if len(set(folds[groups == g])) > 1)
check("no source image straddles two outer folds", straddle == 0, f"{straddle} straddling groups")
for k in range(5):
    m = folds == k
    print(f"    fold{k}: n={m.sum():4d}  labels={dict(sorted(zip(*np.unique(labels[m], return_counts=True))))}"
          f"  sources={dict(sorted(zip(*np.unique(srcs[m], return_counts=True))))}")
check("every fold contains severe (grade 2) cases",
      all(((labels == 2) & (folds == k)).sum() > 0 for k in range(5)))
check("every fold contains both sources",
      all(len(set(srcs[folds == k])) == 2 for k in range(5)))

k = 0
test_i = np.where(folds == k)[0]
train_i = np.where(folds != k)[0]
fit_i, val_i, cal_i = v2.inner_split(train_i, samples, 42)
parts = {"fit": fit_i, "val": val_i, "cal": cal_i, "test": test_i}
ok_disjoint = True
for a in parts:
    for bb in parts:
        if a < bb and (set(groups[parts[a]]) & set(groups[parts[bb]])):
            ok_disjoint = False
check("fit/inner-val/calib/test share no group", ok_disjoint,
      " ".join(f"{k2}={len(v)}" for k2, v in parts.items()))
total = sum(len(v) for v in parts.values())
check("the four parts partition the data exactly",
      total == len(samples) and len(set(np.concatenate(list(parts.values())).tolist())) == total)
check("training fold contains grade-2 images (v1 had none)",
      int((labels[fit_i] == 2).sum()) > 0, f"{int((labels[fit_i] == 2).sum())} severe in fit split")
check("training fold contains source B (v1 had none)",
      "B" in set(srcs[fit_i]), f"{int((srcs[fit_i] == 'B').sum())} source-B images in fit split")

# v1's row-level split, for contrast
idx = np.random.RandomState(42).permutation(len(rows_a)).tolist()
n_tr = int(len(rows_a) * 0.70)
n_v = int(len(rows_a) * 0.15)
tb = {v2.source_a_group(rows_a[i]["filename"]) for i in idx[:n_tr]}
v1_leak = sum(1 for i in idx[n_tr:n_tr + n_v] if v2.source_a_group(rows_a[i]["filename"]) in tb)
print(f"  (for contrast, v1's row-level split leaked {v1_leak}/{n_v} validation images "
      f"= {100*v1_leak/n_v:.1f}% as augmented copies of training images)")

# ── M1: conformal is fitted on calibration and scored on a disjoint set ──────
head("M1  Conformal quantile is fitted out-of-sample")
rng = np.random.default_rng(0)
n = 4000
true = rng.integers(0, 3, n)
logit = np.zeros((n, 3))
logit[np.arange(n), true] = 1.6
p = np.exp(logit + rng.normal(0, 0.9, (n, 3)))
p /= p.sum(1, keepdims=True)
cal, tst = slice(0, 2000), slice(2000, None)
for a in (0.05, 0.10, 0.20):
    q = v2.calibrate_conformal(p[cal], true[cal], a)
    sets = v2.conformal_sets(p[tst], q)
    cov = float(np.mean(sets[np.arange(len(true[tst])), true[tst]]))
    ok = abs(cov - (1 - a)) < 0.03
    check(f"held-out coverage tracks target at alpha={a:.2f}", ok,
          f"target {1-a:.2f}, empirical {cov:.3f}, mean set size {sets.sum(1).mean():.2f}")

# ── metrics: no structurally degenerate class ────────────────────────────────
head("Metrics no longer contain a structurally forced 0.5")
m = v2.compute_metrics(p[tst], true[tst], "synthetic")
check("all three classes get a real one-vs-rest AUC", len(m["per_class_auc"]) == 3)
check("no per-class AUC is exactly 0.5",
      all(abs(v["auc"] - 0.5) > 1e-6 for v in m["per_class_auc"].values()),
      ", ".join(f"{k.split()[0]}={v['auc']:.3f}" for k, v in m["per_class_auc"].items()))
check("bootstrap CIs are produced",
      all(v["ci"][0] == v["ci"][0] for v in m["per_class_auc"].values()))
check("QWK is reported", m["qwk"] == m["qwk"], f"qwk={m['qwk']:.3f}")

head("Result")
if FAILED:
    print(f"  {len(FAILED)} test(s) failed: {FAILED}")
    sys.exit(1)
print("  All fixes verified locally.")
