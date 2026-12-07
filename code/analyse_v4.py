"""Local analysis of v4 out-of-fold probabilities. Writes v4_results/ (tables + metrics.json).

Per arm and seed: tooth-level QWK / MAE / macro-AUC / accuracy / MGI0 recall, with a
CLUSTER bootstrap (resample source images, not teeth). Plus image-level aggregation
(max and mean MGI per photo) and paired cluster-bootstrap differences against
GingTransNet on identical teeth. gt_full seed 42 is taken from the v3 run.
"""
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import cohen_kappa_score, roc_auc_score

HERE = Path(__file__).parent
V4 = HERE / "v4_results" / "oof"
OUT = HERE / "v4_results"
OUT.mkdir(exist_ok=True)
SEEDS = [42, 43, 44, 45, 46]
ARMS = ["gt_full", "dino_ordinal", "dino_softmax", "convnext"]
NB = 2000


def load(arm, seed):
    if arm == "gt_full" and seed == 42:
        p = HERE / "v3_results" / "oof_full.npz"
    else:
        p = V4 / f"oof_{arm}_s{seed}.npz"
    if not p.exists():
        return None
    d = np.load(p)
    return {k: d[k] for k in d.files}


_W = (np.arange(5)[:, None] - np.arange(5)[None, :]) ** 2 / 16.0


def qwk_fast(y, pred):
    """Quadratic weighted kappa from the 5x5 confusion matrix (matches sklearn; tested)."""
    O = np.bincount(y * 5 + pred, minlength=25).reshape(5, 5).astype(float)
    E = np.outer(O.sum(1), O.sum(0)) / O.sum()
    den = (_W * E).sum()
    return 1.0 - (_W * O).sum() / den if den > 0 else np.nan


def metrics(y, P):
    pred = P.argmax(1)
    ev = (P * np.arange(5)).sum(1)
    out = {"qwk": cohen_kappa_score(y, pred, weights="quadratic"),
           "qwk_expected": cohen_kappa_score(y, np.rint(ev).astype(int), weights="quadratic"),
           "mae": float(np.abs(pred - y).mean()), "acc": float((pred == y).mean()),
           "within1": float((np.abs(pred - y) <= 1).mean()),
           "mgi0_recall": float((pred[y == 0] == 0).mean()) if (y == 0).any() else np.nan}
    aucs = []
    for k in range(5):
        if 0 < (y == k).sum() < len(y):
            aucs.append(roc_auc_score(y == k, P[:, k]))
    out["macro_auc"] = float(np.mean(aucs))
    return out


def image_level(d):
    """Aggregate per photo: true max / mean MGI vs predicted max / mean expected MGI."""
    ev = (d["probs"] * np.arange(5)).sum(1)
    y = d["labels"]
    stems = d["image_stem"]
    u, inv = np.unique(stems, return_inverse=True)
    ymax = np.zeros(len(u), int)
    pmax = np.zeros(len(u))
    ymean = np.zeros(len(u))
    pmean = np.zeros(len(u))
    for i in range(len(u)):
        m = inv == i
        ymax[i], pmax[i] = y[m].max(), ev[m].max()
        ymean[i], pmean[i] = y[m].mean(), ev[m].mean()
    return {"n_images": int(len(u)),
            "qwk_max": cohen_kappa_score(ymax, np.rint(pmax).astype(int), weights="quadratic"),
            "spearman_mean": float(__import__("scipy.stats", fromlist=["x"]).spearmanr(ymean, pmean)[0]),
            "mae_mean": float(np.abs(ymean - pmean).mean())}


def cluster_boot(d_list, fn, rng):
    """Resample images with replacement; fn(list of (y,P) restricted to resampled teeth)."""
    d0 = d_list[0]
    u, inv = np.unique(d0["image_stem"], return_inverse=True)
    idx_by = [np.where(inv == i)[0] for i in range(len(u))]
    vals = []
    for _ in range(NB):
        pick = rng.integers(0, len(u), len(u))
        ii = np.concatenate([idx_by[j] for j in pick])
        vals.append(fn([(d["labels"][ii], d["probs"][ii]) for d in d_list]))
    return np.array(vals)


def main():
    rng = np.random.default_rng(20261204)
    res = {"per_seed": {}, "summary": {}, "image_level": {}, "paired_vs_gt": {}}
    data = {a: {s: load(a, s) for s in SEEDS} for a in ARMS}
    for a in ARMS:
        rows = []
        for s in SEEDS:
            d = data[a][s]
            if d is None:
                continue
            y = d["labels"]
            assert not np.isnan(d["probs"]).any()
            m = metrics(y, d["probs"])
            boot = cluster_boot([d], lambda L: qwk_fast(L[0][0], L[0][1].argmax(1)), rng)
            m["qwk_ci"] = [float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))]
            m["image_level"] = image_level(d)
            res["per_seed"][f"{a}_s{s}"] = m
            rows.append(m)
        if rows:
            res["summary"][a] = {
                "n_seeds": len(rows),
                **{k: [float(np.mean([r[k] for r in rows])), float(np.std([r[k] for r in rows], ddof=1)) if len(rows) > 1 else None]
                   for k in ("qwk", "qwk_expected", "mae", "acc", "within1", "mgi0_recall", "macro_auc")},
                "spearman_mean_img": float(np.mean([r["image_level"]["spearman_mean"] for r in rows])),
                "qwk_max_img": float(np.mean([r["image_level"]["qwk_max"] for r in rows])),
            }
    # paired cluster bootstrap vs GingTransNet, same seed (identical folds and teeth)
    for a in ARMS[1:]:
        diffs = []
        for s in SEEDS:
            g, o = data["gt_full"][s], data[a][s]
            if g is None or o is None:
                continue
            assert (g["tooth_id"] == o["tooth_id"]).all()
            b = cluster_boot([g, o], lambda L: qwk_fast(L[0][0], L[0][1].argmax(1))
                             - qwk_fast(L[1][0], L[1][1].argmax(1)), rng)
            diffs.append({"seed": s, "gt_minus_other": float(b.mean()),
                          "ci": [float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))]})
        if diffs:
            res["paired_vs_gt"][a] = diffs
    # seed-42 ablation arms (v3 run), CLUSTER bootstrap by image (v3 tables resampled teeth)
    ab = {n: dict(np.load(HERE / "v3_results" / f"oof_{n}.npz")) for n in ("full", "no_moco", "no_hsv", "softmax_ce")}
    qk = lambda y, P: qwk_fast(y, P.argmax(1))
    res["v3_arms_cluster"] = {}
    for n, d in ab.items():
        b = cluster_boot([d], lambda L: qk(*L[0]), rng)
        res["v3_arms_cluster"][n] = {"qwk": float(qk(d["labels"], d["probs"])),
                                      "ci": [float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))]}
        if n != "full":
            bd = cluster_boot([ab["full"], d], lambda L: qk(*L[0]) - qk(*L[1]), rng)
            res["v3_arms_cluster"][n]["delta_full_minus_arm"] = {
                "mean": float(bd.mean()), "ci": [float(np.percentile(bd, 2.5)), float(np.percentile(bd, 97.5))]}
    # label-noise sensitivity: keep only images whose periodontist caption counts equal the box counts
    ca = json.loads((OUT / "caption_agreement.json").read_text())
    ok = {r["image_stem"] for r in ca["rows"] if r["agree"]}
    res["sensitivity_caption_agree"] = {"n_images_agree": len(ok), "n_images_with_caption": ca["n_with_caption"]}
    for a in ARMS:
        q = []
        for s in SEEDS:
            d = data[a][s]
            if d is None:
                continue
            m = np.isin(d["image_stem"], list(ok))
            q.append(cohen_kappa_score(d["labels"][m], d["probs"][m].argmax(1), weights="quadratic"))
        if q:
            res["sensitivity_caption_agree"][a] = {"qwk_mean": float(np.mean(q)), "n_seeds": len(q),
                                                   "n_teeth": int(m.sum())}
    (OUT / "metrics.json").write_text(json.dumps(res, indent=2, default=float))
    print(json.dumps(res["summary"], indent=1, default=float))
    print(json.dumps(res["paired_vs_gt"], indent=1, default=float))


if __name__ == "__main__":
    main()
