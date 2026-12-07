"""GingTransNet v4: baselines + repeated-seed evidence (Modal, saveetha/main, volume gingtransnet-vol).

Adds to v3 (v3 outputs are never overwritten; everything goes to /data/outputs/v4):
  dino_probe   frozen DINOv2-B/14 features (CLS + mean patch) + ordinal (cumulative
               logistic) and softmax linear heads, C chosen on the inner validation split
  convnext_ft  ConvNeXt-Tiny (ImageNet) fine-tuned end to end with a CORAL ordinal head
  gt_full      GingTransNet 'full' arm re-run with other seeds (different grouped folds)
Same teeth, same near-duplicate image groups, same StratifiedGroupKFold protocol and
same inner fit/val/cal split as v3, so numbers are directly comparable.
Only out-of-fold probabilities are written; all statistics (image-level aggregation,
cluster bootstrap by image) are computed locally from those files.

Run:  MODAL_PROFILE=saveetha MODAL_ENVIRONMENT=main python -m modal run gingtransnet_v4.py --stage probe
"""
from __future__ import annotations

import json
import os
import pickle
from pathlib import Path
from typing import Dict, List

import numpy as np

import gingtransnet_v3 as v3

OUT = "/data/outputs/v4"
N = v3.N_MGI

import modal

app = modal.App("gingtransnet-v4")
image = (
    modal.Image.debian_slim(python_version="3.10")
    .apt_install("libgl1-mesa-glx", "libglib2.0-0", "libgomp1")
    .pip_install("torch==2.3.1", "torchvision==0.18.1",
                 index_url="https://download.pytorch.org/whl/cu118")
    .pip_install("opencv-python-headless>=4.9.0", "albumentations==1.4.3",
                 "numpy==1.26.4", "scikit-learn==1.5.0", "scipy==1.13.0",
                 "pandas==2.2.2", "matplotlib==3.9.0", "transformers==4.44.2")
    .add_local_python_source("gingtransnet_v2")
    .add_local_python_source("gingtransnet_v3")
)
volume = modal.Volume.from_name("gingtransnet-vol", create_if_missing=False)


def coral_probs(logit_gt: np.ndarray) -> np.ndarray:
    """P(y>k) (n,K-1) -> class probabilities, forcing monotonicity."""
    p = np.minimum.accumulate(np.clip(logit_gt, 1e-6, 1 - 1e-6), axis=1)
    out = np.zeros((p.shape[0], p.shape[1] + 1))
    out[:, 0] = 1 - p[:, 0]
    out[:, 1:-1] = p[:, :-1] - p[:, 1:]
    out[:, -1] = p[:, -1]
    out = np.clip(out, 1e-9, None)
    return out / out.sum(1, keepdims=True)


def _setup(seed: int):
    gm = json.loads((Path(v3.EXT_ROOT) / "image_groups.json").read_text())
    samples = v3.build_tooth_samples(gm)
    folds = v3.make_folds(samples, 5, seed)
    return samples, folds


def _save(arm: str, seed: int, samples, folds, probs, extra=None):
    out = Path(OUT)
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out / f"oof_{arm}_s{seed}.npz", probs=probs, fold=folds,
        labels=np.array([s["label"] for s in samples]),
        group=np.array([s["group"] for s in samples]),
        image_stem=np.array([s["image_stem"] for s in samples]),
        tooth_id=np.array([s["tooth_id"] for s in samples]),
        **(extra or {}))


@app.function(image=image, gpu="A100-40GB", volumes={"/data": volume}, cpu=8.0,
              memory=32768, timeout=60 * 60 * 3)
def dino_features() -> Dict:
    import torch
    from transformers import AutoModel

    samples, _ = _setup(42)
    ds = v3.ToothDataset(samples, "val")
    dl = torch.utils.data.DataLoader(ds, batch_size=128, num_workers=8)
    model = AutoModel.from_pretrained("facebook/dinov2-base").cuda().eval().half()
    feats = []
    with torch.no_grad():
        for b in dl:
            h = model(pixel_values=b["image"].cuda().half()).last_hidden_state
            f = torch.cat([h[:, 0], h[:, 1:].mean(1)], 1).float().cpu().numpy()
            feats.append(f)
    F = np.concatenate(feats)
    Path(OUT).mkdir(parents=True, exist_ok=True)
    np.save(Path(OUT) / "dino_feats.npy", F)
    volume.commit()
    return {"n": int(F.shape[0]), "dim": int(F.shape[1]), "model": "facebook/dinov2-base"}


@app.function(image=image, volumes={"/data": volume}, cpu=16.0, memory=32768,
              timeout=60 * 60 * 3)
def dino_probe(seeds: List[int]) -> Dict:
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import cohen_kappa_score
    from sklearn.preprocessing import StandardScaler

    F = np.load(Path(OUT) / "dino_feats.npy")
    res = {}
    for seed in seeds:
        samples, folds = _setup(seed)
        y = np.array([s["label"] for s in samples])
        assert len(y) == len(F)
        for head in ("ordinal", "softmax"):
            probs = np.zeros((len(y), N))
            chosen = []
            for k in range(5):
                te = np.where(folds == k)[0]
                tr = np.where(folds != k)[0]
                fit_i, val_i, _ = v3.inner_split(tr, samples, seed)
                sc = StandardScaler().fit(F[fit_i])
                Xf, Xv, Xt = sc.transform(F[fit_i]), sc.transform(F[val_i]), sc.transform(F[te])

                def fit_pred(C, Xa, ya, Xb):
                    if head == "softmax":
                        m = LogisticRegression(C=C, max_iter=400).fit(Xa, ya)
                        p = np.zeros((len(Xb), N))
                        p[:, m.classes_] = m.predict_proba(Xb)
                        return p
                    g = np.zeros((len(Xb), N - 1))
                    for t in range(N - 1):
                        m = LogisticRegression(C=C, max_iter=400).fit(Xa, (ya > t).astype(int))
                        g[:, t] = m.predict_proba(Xb)[:, 1]
                    return coral_probs(g)

                best = None
                for C in (1e-4, 1e-3, 1e-2, 1e-1, 1.0):   # v4.1: grid widened, v4.0 chose the lowest value in every fold
                    pv = fit_pred(C, Xf, y[fit_i], Xv)
                    ll = -np.log(pv[np.arange(len(val_i)), y[val_i]]).mean()
                    if best is None or ll < best[0]:
                        best = (ll, C)
                chosen.append(best[1])
                probs[te] = fit_pred(best[1], Xf, y[fit_i], Xt)
            qwk = cohen_kappa_score(y, probs.argmax(1), weights="quadratic")
            _save(f"dino_{head}", seed, samples, folds, probs,
                  {"C_per_fold": np.array(chosen)})
            res[f"dino_{head}_s{seed}"] = {"qwk_argmax": float(qwk), "C": chosen}
            print(f"[probe] seed {seed} {head}: QWK {qwk:.3f} C={chosen}", flush=True)
    volume.commit()
    return res


@app.function(image=image, gpu="A100-40GB", volumes={"/data": volume}, cpu=8.0,
              memory=32768, timeout=60 * 60 * 3)
def convnext_fold(seed: int, fold: int, epochs: int = 20) -> Dict:
    import torch
    import torch.nn as nn
    import torchvision

    samples, folds = _setup(seed)
    tr = np.where(folds != fold)[0]
    te = np.where(folds == fold)[0]
    fit_i, val_i, _ = v3.inner_split(tr, samples, seed)
    torch.manual_seed(seed + fold)
    np.random.seed(seed + fold)

    def loader(idx, split, shuffle):
        return torch.utils.data.DataLoader(
            v3.ToothDataset([samples[i] for i in idx], split), batch_size=64,
            shuffle=shuffle, num_workers=8, drop_last=shuffle)

    m = torchvision.models.convnext_tiny(
        weights=torchvision.models.ConvNeXt_Tiny_Weights.IMAGENET1K_V1)
    m.classifier[2] = nn.Linear(768, 1)            # CORAL: shared score + K-1 biases
    m = m.cuda()
    # v4.1 fix: v4.0 started the CORAL thresholds at 0 with lr 1e-4, so they could move only ~0.1
    # in total and the model predicted MGI 0 for most teeth (val loss worse than a constant prior).
    # Thresholds now start at the training-set log-odds of P(y > k) and get their own lr.
    yfit = np.array([samples[i]["label"] for i in fit_i])
    pk = np.clip([(yfit > k).mean() for k in range(N - 1)], 1e-3, 1 - 1e-3)
    bias = nn.Parameter(torch.tensor(np.log(pk / (1 - pk)), dtype=torch.float32, device="cuda"))
    opt = torch.optim.AdamW([{"params": m.parameters(), "lr": 1e-4, "weight_decay": 0.05},
                             {"params": [bias], "lr": 1e-2, "weight_decay": 0.0}])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)

    def fwd(x):
        return m(x) + bias                          # (B, K-1)

    def run_eval(dl):
        m.eval()
        ps, ls = [], 0.0
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            for b in dl:
                lg = fwd(b["image"].cuda()).float()
                ls += nn.functional.binary_cross_entropy_with_logits(
                    lg, b["extended_labels"].cuda(), reduction="sum").item()
                ps.append(torch.sigmoid(lg).cpu().numpy())
        return np.concatenate(ps), ls / len(dl.dataset)

    dtr, dva, dte = loader(fit_i, "train", True), loader(val_i, "val", False), loader(te, "val", False)
    best, bad, state = 1e9, 0, None
    for ep in range(epochs):
        m.train()
        for b in dtr:
            with torch.autocast("cuda", dtype=torch.bfloat16):
                lg = fwd(b["image"].cuda())
            loss = nn.functional.binary_cross_entropy_with_logits(
                lg.float(), b["extended_labels"].cuda())
            opt.zero_grad()
            loss.backward()
            opt.step()
        sched.step()
        _, vl = run_eval(dva)
        print(f"[convnext s{seed} f{fold}] ep{ep} val_loss {vl:.4f}", flush=True)
        if vl < best - 1e-4:
            best, bad = vl, 0
            state = ({k: v.detach().clone() for k, v in m.state_dict().items()}, bias.detach().clone())
        else:
            bad += 1
            if bad >= 4:
                break
    m.load_state_dict(state[0])
    bias.data = state[1]
    pg, _ = run_eval(dte)
    out = Path(OUT) / "convnext2_parts"
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out / f"s{seed}_f{fold}.npz", probs=coral_probs(pg), idx=te)
    volume.commit()
    return {"seed": seed, "fold": fold, "best_val_loss": best, "epochs_run": ep + 1}


@app.function(image=image, volumes={"/data": volume}, cpu=4.0, timeout=60 * 30)
def convnext_collect(seeds: List[int]) -> Dict:
    from sklearn.metrics import cohen_kappa_score

    res = {}
    for seed in seeds:
        samples, folds = _setup(seed)
        probs = np.full((len(samples), N), np.nan)
        for k in range(5):
            p = Path(OUT) / "convnext2_parts" / f"s{seed}_f{k}.npz"
            if p.exists():
                d = np.load(p)
                probs[d["idx"]] = d["probs"]
        ok = ~np.isnan(probs[:, 0])
        if ok.all():
            _save("convnext", seed, samples, folds, probs)
            y = np.array([s["label"] for s in samples])
            res[seed] = float(cohen_kappa_score(y, probs.argmax(1), weights="quadratic"))
        else:
            res[seed] = f"incomplete {int(ok.sum())}/{len(ok)}"
    volume.commit()
    return res


@app.function(image=image, gpu="A100-40GB", volumes={"/data": volume}, cpu=8.0,
              memory=32768, timeout=60 * 60 * 6)
def gt_fold(seed: int, fold: int, epochs: int = 40) -> Dict:
    """GingTransNet 'full' at another seed; copy of v3.run_arm_fold with a v4 output path."""
    import torch

    from gingtransnet_v2 import train_fold

    cfg = {"seed": seed, "epochs": epochs, "batch_size": 32, "lr": 2e-4,
           "risk_w": 0.3, "moco_w": 0.2, "d_model": 768, "K": N, "num_workers": 8,
           "eval_every": 2, "patience": 6, "select_on": "loss", "min_epoch": 0,
           "class_names": v3.MGI_NAMES, "fold": fold, "arm": "full",
           "head": "coral", "use_hsv": True}
    samples, folds = _setup(seed)
    te = np.where(folds == fold)[0]
    tr = np.where(folds != fold)[0]
    fit_i, val_i, cal_i = v3.inner_split(tr, samples, seed)
    groups = np.array([s["group"] for s in samples])
    parts = {"fit": fit_i, "val": val_i, "cal": cal_i, "test": te}
    for a in parts:
        for b in parts:
            if a < b:
                assert not (set(groups[parts[a]]) & set(groups[parts[b]]))
    res = train_fold(samples, fit_i, val_i, cal_i, te, cfg, dataset_cls=v3.ToothDataset)
    res.pop("state_dict", None)
    out = Path(OUT) / "gt_parts"
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out / f"s{seed}_f{fold}.npz", probs=res["test_probs"], idx=res["test_idx"],
                        best_epoch=res.get("best_epoch", -1))
    volume.commit()
    return {"seed": seed, "fold": fold, "best_epoch": res.get("best_epoch"),
            "n_test": int(len(te))}


@app.function(image=image, volumes={"/data": volume}, cpu=4.0, timeout=60 * 30)
def gt_collect(seeds: List[int]) -> Dict:
    from sklearn.metrics import cohen_kappa_score

    res = {}
    for seed in seeds:
        samples, folds = _setup(seed)
        probs = np.full((len(samples), N), np.nan)
        for k in range(5):
            p = Path(OUT) / "gt_parts" / f"s{seed}_f{k}.npz"
            if p.exists():
                d = np.load(p)
                probs[d["idx"]] = d["probs"]
        ok = ~np.isnan(probs[:, 0])
        if ok.all():
            _save("gt_full", seed, samples, folds, probs)
            y = np.array([s["label"] for s in samples])
            res[seed] = float(cohen_kappa_score(y, probs.argmax(1), weights="quadratic"))
        else:
            res[seed] = f"incomplete {int(ok.sum())}/{len(ok)}"
    volume.commit()
    return res


@app.function(image=image, volumes={"/data": volume}, cpu=2.0, timeout=60 * 20)
def caption_agreement() -> Dict:
    """Per-image check: do the periodontists' captions (count of teeth per MGI level)
    equal the per-level counts of the box labels the model is trained on?"""
    import csv as _csv
    import re as _re

    root = Path(v3.EXT_ROOT) / "extracted" / "Dataset"
    caps = {}
    for sp in ("Training", "Validation", "Test"):
        for c in (root / sp).glob("*.csv"):
            with open(c, encoding="utf-8-sig", newline="") as f:
                for r in _csv.reader(f):
                    if len(r) >= 3 and r[0].strip().lower() != "filename" and r[1].strip() == "1":
                        caps[Path(r[0].strip()).stem] = r[2]
    n0 = _re.compile(r"(\d+)\s+non-inflamed", _re.I)
    nl = _re.compile(r"(\d+)\s+level of gingivitis\s*(\d)", _re.I)

    def cc(t):
        e = {k: 0 for k in range(5)}
        for m in n0.finditer(t):
            e[0] += int(m.group(1))
        for m in nl.finditer(t):
            lv = int(m.group(2))
            if 1 <= lv < 5:
                e[lv] += int(m.group(1))
        return e

    rows = []
    for sp in ("Training", "Validation", "Test"):
        for lab in sorted((root / sp / "Labels").glob("*.txt")):
            teeth = [int(l.split()[0]) - v3.TOOTH_BASE for l in lab.read_text().splitlines()
                     if len(l.split()) == 5 and int(l.split()[0]) >= v3.TOOTH_BASE]
            if not teeth:
                continue
            cnt = {k: teeth.count(k) for k in range(5)}
            cap = caps.get(lab.stem)
            rows.append({"image_stem": lab.stem, "has_caption": cap is not None,
                         "agree": (cc(cap) == cnt) if cap else None,
                         "abs_count_diff": sum(abs(cc(cap)[k] - cnt[k]) for k in range(5)) if cap else None})
    out = {"n_images": len(rows), "n_with_caption": sum(r["has_caption"] for r in rows),
           "n_agree": sum(1 for r in rows if r["agree"]), "rows": rows}
    (Path(OUT) / "caption_agreement.json").write_text(json.dumps(out))
    volume.commit()
    return {k: v for k, v in out.items() if k != "rows"}


@app.local_entrypoint()
def main(stage: str = "probe", seeds: str = "42,43,44,45,46", folds: str = "0,1,2,3,4",
         epochs: int = 0, jobs: str = ""):
    if jobs:   # explicit "seed:fold,seed:fold" list, used to resume after an interruption
        J = [tuple(int(v) for v in j.split(":")) for j in jobs.split(",")]
        S = sorted({j[0] for j in J})
        if stage == "convnext":
            for r in convnext_fold.starmap([(s, f, epochs or 20) for s, f in J]):
                print(r, flush=True)
            print(convnext_collect.remote(S))
        elif stage == "gt":
            for r in gt_fold.starmap([(s, f, epochs or 40) for s, f in J]):
                print(r, flush=True)
            print(gt_collect.remote(S))
        return
    S = [int(x) for x in seeds.split(",")]
    F = [int(x) for x in folds.split(",")]
    if stage == "captions":
        print(caption_agreement.remote())
    elif stage == "collect":     # assemble saved fold files only; trains nothing
        print(convnext_collect.remote(S))
        print(gt_collect.remote(S))
    elif stage == "probe_refit":   # features are cached; only refits the heads
        print(json.dumps(dino_probe.remote(S), indent=1))
    elif stage == "probe":
        print(dino_features.remote())
        print(json.dumps(dino_probe.remote(S), indent=1))
    elif stage == "convnext":
        ep = epochs or 20
        for r in convnext_fold.starmap([(s, f, ep) for s in S for f in F]):
            print(r, flush=True)
        print(convnext_collect.remote(S))
    elif stage == "gt":
        ep = epochs or 40
        for r in gt_fold.starmap([(s, f, ep) for s in S for f in F]):
            print(r, flush=True)
        print(gt_collect.remote(S))
    else:
        raise SystemExit(f"unknown stage {stage}")
