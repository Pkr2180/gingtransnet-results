"""GingTransNet v3 — tooth-level ordinal MGI grading on examiner-calibrated labels.

PROBLEM STATEMENT (changed from v2, and this is the point of v3)
---------------------------------------------------------------
v1/v2 asked: can a network grade gingival inflammation from whole intraoral
photographs labelled by Roboflow folder name? The v2 answer was largely negative,
and the audit traced that to the data rather than the architecture: grade 0 was
not health, the severe grade existed in exactly one 197-image corpus, and no label
was ever assigned by a clinician.

v3 asks the clinically correct question on data that can actually answer it.
The Hanoi Medical University corpus (Mendeley doi:10.17632/3253gj88rr.1, CC BY 4.0)
carries a Modified Gingival Index score per tooth, assigned by three periodontists
with >10 years' experience, with a bounding box for every graded tooth. It passed
the B5 independence gate against the v2 training corpora with ZERO pixel-level
duplicates.

That yields 10,149 examiner-graded teeth spanning all five MGI levels:
    MGI 0   193      (absence of inflammation)
    MGI 1  1346
    MGI 2  2974
    MGI 3  3840
    MGI 4  1796      (severe inflammation)

MGI is defined per tooth/site, so the tooth is the correct unit of analysis. v3
therefore trains and evaluates at tooth level, with a 5-level ordinal head, and
asks: does the architecture verdict from v2 survive when the labels are real?

Leakage control: every tooth inherits its source image as its grouping key, so no
tooth is tested by a model that saw another tooth from the same photograph. Images
that are pixel-level near-duplicates of one another (the same patient photographed
twice) are merged into one group before splitting.

    MODAL_PROFILE=saveetha python -m modal run gingtransnet_v3.py --arms full --epochs 40
"""
from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

EXT_ROOT = "/data/external/mendeley_3253gj88rr"
OUT_ROOT = "/data/outputs/v3"

IMAGE_SIZE = 224
PATCH = 16
N_PATCH = IMAGE_SIZE // PATCH
TOOTH_BASE = 2          # YOLO class 2 == MGI 0
N_MGI = 5               # MGI 0..4
CROP_MARGIN = 1.35      # expand the tooth box to include the gingival margin

MGI_NAMES = {0: "MGI 0 none", 1: "MGI 1", 2: "MGI 2", 3: "MGI 3", 4: "MGI 4 severe"}

try:
    import modal

    app = modal.App("gingtransnet-v3")
    image = (
        modal.Image.debian_slim(python_version="3.10")
        .apt_install("libgl1-mesa-glx", "libglib2.0-0", "libgomp1")
        .pip_install("torch==2.3.1", "torchvision==0.18.1",
                     index_url="https://download.pytorch.org/whl/cu118")
        .pip_install("opencv-python-headless>=4.9.0", "albumentations==1.4.3",
                     "numpy==1.26.4", "scikit-learn==1.5.0", "scipy==1.13.0",
                     "pandas==2.2.2", "matplotlib==3.9.0")
        # add_local_* must come LAST: Modal forbids build steps after it
        .add_local_python_source("gingtransnet_v2")
    )
    volume = modal.Volume.from_name(__import__("os").environ.get("GT_VOL","gingtransnet-vol"), create_if_missing=False)
    MODAL_AVAILABLE = True
except ImportError:
    MODAL_AVAILABLE = False
    app = None
    image = None
    volume = None


# ───────────────────────────── data ──────────────────────────────────────────
def read_boxes(label_path: Path) -> List[Dict]:
    out = []
    for line in label_path.read_text().splitlines():
        p = line.split()
        if len(p) == 5:
            c = int(p[0])
            cx, cy, w, h = map(float, p[1:])
            if c >= TOOTH_BASE:
                out.append({"mgi": c - TOOTH_BASE, "cx": cx, "cy": cy, "w": w, "h": h})
    return out


def build_tooth_samples(group_map: Dict[str, str] | None = None) -> List[Dict]:
    """One sample per annotated tooth, carrying its source image as the group."""
    idx = list(csv.DictReader(
        (Path(EXT_ROOT) / "external_labels.csv").open(encoding="utf-8")))
    root = Path(EXT_ROOT) / "extracted" / "Dataset"
    samples: List[Dict] = []
    for r in idx:
        stem = Path(r["filename"]).stem
        img = root / r["split"] / "Images" / r["filename"]
        lab = root / r["split"] / "Labels" / f"{stem}.txt"
        if not (img.exists() and lab.exists()):
            continue
        grp = (group_map or {}).get(stem, stem)
        for j, b in enumerate(read_boxes(lab)):
            samples.append({
                "image_path": str(img), "tooth_id": f"{stem}_{j}",
                "label": int(b["mgi"]), "group": grp, "image_stem": stem,
                "split_orig": r["split"],
                "cx": b["cx"], "cy": b["cy"], "w": b["w"], "h": b["h"],
            })
    return samples


def crop_tooth(bgr, s: Dict):
    """Crop the graded tooth plus surrounding gingiva."""
    import cv2

    H, W = bgr.shape[:2]
    w = s["w"] * CROP_MARGIN
    h = s["h"] * CROP_MARGIN
    x1 = int(max((s["cx"] - w / 2) * W, 0))
    y1 = int(max((s["cy"] - h / 2) * H, 0))
    x2 = int(min((s["cx"] + w / 2) * W, W))
    y2 = int(min((s["cy"] + h / 2) * H, H))
    if x2 - x1 < 8 or y2 - y1 < 8:
        return None
    return cv2.resize(bgr[y1:y2, x1:x2], (IMAGE_SIZE, IMAGE_SIZE),
                      interpolation=cv2.INTER_LINEAR)


class ToothDataset:
    def __init__(self, samples: List[Dict], split: str = "train", two_view: bool = False):
        import albumentations as A
        from albumentations.pytorch import ToTensorV2

        self.samples = samples
        self.two_view = two_view and split == "train"
        mean, std = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]
        if split == "train":
            self.tf = A.Compose([
                A.RandomBrightnessContrast(0.2, 0.2, p=0.5),
                A.HueSaturationValue(10, 20, 10, p=0.5),
                A.HorizontalFlip(p=0.5),
                A.ShiftScaleRotate(0.05, 0.1, 10, p=0.5),
                A.Normalize(mean=mean, std=std), ToTensorV2()])
        else:
            self.tf = A.Compose([A.Normalize(mean=mean, std=std), ToTensorV2()])

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, i):
        import cv2
        import torch

        from gingtransnet_v2 import compute_hsv_features

        s = self.samples[i]
        bgr = cv2.imread(s["image_path"])
        crop = crop_tooth(bgr, s) if bgr is not None else None
        if crop is None:
            crop = np.zeros((IMAGE_SIZE, IMAGE_SIZE, 3), np.uint8)
        rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)

        hsv = compute_hsv_features(crop, PATCH)
        hsv = cv2.resize(hsv, (N_PATCH, N_PATCH), interpolation=cv2.INTER_LINEAR)

        y = int(s["label"])
        ext = np.array([float(y > k) for k in range(N_MGI - 1)], np.float32)
        msk = np.ones(N_MGI - 1, np.float32)      # MGI is fully observed
        out = {
            "image": self.tf(image=rgb)["image"],
            "hsv": torch.from_numpy(hsv),
            "label": torch.tensor(y, dtype=torch.long),
            "extended_labels": torch.from_numpy(ext),
            "coral_mask": torch.from_numpy(msk),
        }
        if self.two_view:
            out["image_k"] = self.tf(image=rgb)["image"]
        return out


def make_folds(samples: List[Dict], n_splits: int = 5, seed: int = 42) -> np.ndarray:
    from sklearn.model_selection import StratifiedGroupKFold

    y = np.array([s["label"] for s in samples])
    g = np.array([s["group"] for s in samples])
    fold = np.full(len(samples), -1, int)
    for k, (_, te) in enumerate(StratifiedGroupKFold(
            n_splits=n_splits, shuffle=True, random_state=seed
    ).split(np.zeros(len(samples)), y, g)):
        fold[te] = k
    assert (fold >= 0).all()
    return fold


def inner_split(train_idx, samples, seed):
    from sklearn.model_selection import StratifiedGroupKFold

    sub = [samples[i] for i in train_idx]
    y = np.array([s["label"] for s in sub])
    g = np.array([s["group"] for s in sub])
    parts = [te for _, te in StratifiedGroupKFold(
        n_splits=5, shuffle=True, random_state=seed
    ).split(np.zeros(len(sub)), y, g)]
    return (train_idx[np.concatenate(parts[2:])],
            train_idx[parts[0]], train_idx[parts[1]])


if MODAL_AVAILABLE:

    @app.function(image=image, volumes={"/data": volume}, timeout=60 * 60, cpu=8.0,
                  memory=32768)
    def build_groups() -> Dict:
        """Merge images that are pixel-level near-duplicates of each other.

        Filenames are sequential ids with no patient key, so the same patient may
        appear more than once. Any two images correlating >=0.90 at 128x128
        grayscale are placed in one group, so they cannot straddle a fold."""
        import cv2

        idx = list(csv.DictReader(
            (Path(EXT_ROOT) / "external_labels.csv").open(encoding="utf-8")))
        root = Path(EXT_ROOT) / "extracted" / "Dataset"
        stems, vecs = [], []
        for r in idx:
            p = root / r["split"] / "Images" / r["filename"]
            im = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
            if im is None:
                continue
            v = cv2.resize(im, (128, 128), interpolation=cv2.INTER_AREA).astype(np.float32).ravel()
            v -= v.mean()
            sd = v.std()
            if sd < 1e-6:
                continue
            stems.append(Path(r["filename"]).stem)
            vecs.append(v / sd)
        M = np.stack(vecs)
        M /= np.sqrt(M.shape[1])
        print(f"correlating {len(stems)} images", flush=True)

        parent = {s: s for s in stems}

        def find(a):
            while parent[a] != a:
                parent[a] = parent[parent[a]]
                a = parent[a]
            return a

        def union(a, b):
            ra, rb = find(a), find(b)
            if ra != rb:
                parent[rb] = ra

        pairs = 0
        step = 256
        for i in range(0, len(stems), step):
            C = M[i:i + step] @ M.T
            for a in range(C.shape[0]):
                for b in np.where(C[a] >= 0.90)[0]:
                    if i + a < b:
                        union(stems[i + a], stems[b])
                        pairs += 1
        group_map = {s: find(s) for s in stems}
        sizes = {}
        for s, g in group_map.items():
            sizes[g] = sizes.get(g, 0) + 1
        merged = sum(1 for v in sizes.values() if v > 1)
        out = {"n_images": len(stems), "n_groups": len(set(group_map.values())),
               "n_merged_groups": merged, "n_pairs_linked": int(pairs),
               "largest_group": max(sizes.values())}
        (Path(EXT_ROOT) / "image_groups.json").write_text(json.dumps(group_map))
        (Path(EXT_ROOT) / "image_groups_summary.json").write_text(json.dumps(out, indent=2))
        volume.commit()
        print(json.dumps(out, indent=2))
        return out

    @app.function(image=image, gpu="A100-40GB", timeout=60 * 60 * 8,
                  volumes={"/data": volume}, cpu=8.0, memory=32768)
    def run_arm_fold(arm: str, fold: int, epochs: int, seed: int = 42,
                     save_ckpt: bool = True) -> Dict:
        import pickle

        import torch

        from gingtransnet_v2 import train_fold

        ARMS = {
            "full":       {"head": "coral",   "moco_w": 0.2, "use_hsv": True},
            "no_moco":    {"head": "coral",   "moco_w": 0.0, "use_hsv": True},
            "no_hsv":     {"head": "coral",   "moco_w": 0.2, "use_hsv": False},
            "softmax_ce": {"head": "softmax", "moco_w": 0.2, "use_hsv": True},
        }
        cfg = {"seed": seed, "epochs": epochs, "batch_size": 32, "lr": 2e-4,
               "risk_w": 0.3, "moco_w": 0.2, "d_model": 768, "K": N_MGI,
               "num_workers": 8, "eval_every": 2, "patience": 6,
               "select_on": "loss", "min_epoch": 0,
               "class_names": MGI_NAMES,
               "fold": fold, "arm": arm}
        cfg.update(ARMS[arm])

        gm = json.loads((Path(EXT_ROOT) / "image_groups.json").read_text())
        samples = build_tooth_samples(gm)
        folds = make_folds(samples, 5, seed)
        test_i = np.where(folds == fold)[0]
        train_i = np.where(folds != fold)[0]
        fit_i, val_i, cal_i = inner_split(train_i, samples, seed)

        groups = np.array([s["group"] for s in samples])
        parts = {"fit": fit_i, "val": val_i, "cal": cal_i, "test": test_i}
        for a in parts:
            for b in parts:
                if a < b:
                    assert not (set(groups[parts[a]]) & set(groups[parts[b]])), \
                        f"group leak {a}/{b}"
        print(f"[{arm} fold{fold}] teeth fit={len(fit_i)} val={len(val_i)} "
              f"cal={len(cal_i)} test={len(test_i)}", flush=True)

        res = train_fold(samples, fit_i, val_i, cal_i, test_i, cfg,
                         dataset_cls=ToothDataset)

        out = Path(OUT_ROOT) / arm
        out.mkdir(parents=True, exist_ok=True)
        state = res.pop("state_dict")
        if save_ckpt:
            torch.save({"state_dict": state, "arm": arm, "fold": fold, "cfg": cfg,
                        "best_epoch": res["best_epoch"]}, out / f"fold{fold}_model.pt")
        with open(out / f"fold{fold}.pkl", "wb") as f:
            pickle.dump(res, f)
        volume.commit()
        return {k: v for k, v in res.items()
                if k in ("fold", "arm", "best_epoch", "best_inner_val_loss",
                         "best_inner_val_qwk", "best_inner_val_auc", "conformal",
                         "n_fit", "n_test", "model_params")}

    @app.function(image=image, volumes={"/data": volume}, timeout=60 * 30, cpu=4.0)
    def collect(arms: List[str], seed: int = 42) -> Dict:
        import pickle

        gm = json.loads((Path(EXT_ROOT) / "image_groups.json").read_text())
        samples = build_tooth_samples(gm)
        folds = make_folds(samples, 5, seed)
        n = len(samples)
        summary: Dict = {"n_teeth": n, "arms": {}}
        for arm in arms:
            probs = np.full((n, N_MGI), np.nan)
            per_fold = []
            for k in range(5):
                p = Path(OUT_ROOT) / arm / f"fold{k}.pkl"
                if not p.exists():
                    continue
                r = pickle.loads(p.read_bytes())
                probs[r["test_idx"]] = r["test_probs"]
                per_fold.append({"fold": k, "best_epoch": r.get("best_epoch"),
                                 "best_inner_val_qwk": r.get("best_inner_val_qwk"),
                                 "conformal": r["conformal"], "history": r["history"],
                                 "n_fit": r["n_fit"], "n_test": r["n_test"],
                                 "model_params": r["model_params"]})
            cov = ~np.isnan(probs[:, 0])
            np.savez_compressed(
                Path(OUT_ROOT) / f"oof_{arm}.npz",
                probs=probs, covered=cov, fold=folds,
                labels=np.array([s["label"] for s in samples]),
                group=np.array([s["group"] for s in samples]),
                image_stem=np.array([s["image_stem"] for s in samples]),
                tooth_id=np.array([s["tooth_id"] for s in samples]))
            summary["arms"][arm] = {"n_covered": int(cov.sum()), "folds": per_fold}
            print(f"[collect] {arm}: {cov.sum()}/{n}", flush=True)

        manifest = {
            "generated_by": "gingtransnet_v3.py",
            "problem": "tooth-level ordinal Modified Gingival Index grading (MGI 0-4)",
            "unit_of_analysis": "tooth",
            "corpus": {"name": "A dental intraoral image dataset of gingivitis",
                       "doi": "10.17632/3253gj88rr.1", "licence": "CC BY 4.0",
                       "institution": "Hanoi Medical University",
                       "annotators": "3 periodontists, >10 years' experience"},
            "independence": "zero pixel-level duplicates against the v2 corpora",
            "cv": "StratifiedGroupKFold, 5 folds, group = source image "
                  "(near-duplicate images merged)",
            "class_names": MGI_NAMES, "seed": seed, "summary": summary,
        }
        (Path(OUT_ROOT) / "run_manifest.json").write_text(
            json.dumps(manifest, indent=2, default=str))
        volume.commit()
        return summary

    @app.function(image=image, timeout=60 * 60 * 12, volumes={"/data": volume}, cpu=2.0)
    def orchestrate(arms: List[str], epochs: int, folds: List[int],
                    seed: int = 42) -> Dict:
        jobs = [(a, f, epochs, seed, True) for a in arms for f in folds]
        print(f"[v3] {len(jobs)} jobs: arms={arms} folds={folds} epochs={epochs}",
              flush=True)
        done = 0
        for r in run_arm_fold.starmap(jobs):
            done += 1
            print(f"[v3] {r['arm']} fold{r['fold']} ep{r['best_epoch']} "
                  f"qwk={r.get('best_inner_val_qwk')} ({done}/{len(jobs)})", flush=True)
        s = collect.remote(arms, seed)
        print("[v3] COMPLETE", flush=True)
        return s


    @app.function(image=image, gpu="A100-40GB",
                  timeout=60 * 60, volumes={"/data": volume}, cpu=8.0, memory=32768)
    def visualise_teeth(per_grade: int = 3) -> Dict:
        """Grad-CAM for the WORKING model, on the tooth crops it actually grades.

        For the v2 model the robustly-normalised map is diffuse (top patch holds <1% of
        mass) and evidence inside the inflamed teeth equals evidence outside, i.e. the
        attribution carries no localisation signal. An earlier reading of that map as
        "attending to lips and retractors" was an artefact of min-max normalisation and
        is retracted. This function asks the same question of the v3 model, and records
        the attention-sink fraction so the map is never read without it. Same CAM machinery: the penultimate Transformer layer
        (the final layer's patch tokens have no downstream consumer, so their
        gradient is identically zero), per-token grad*activation.
        """
        import cv2
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import torch
        import torch.nn as nn

        from gingtransnet_v2 import build_model, compute_hsv_features, ordinal_probs

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        ckpts = sorted((Path(OUT_ROOT) / "full").glob("fold*_model.pt"))
        if not ckpts:
            raise RuntimeError("no v3 checkpoints")
        ck = torch.load(ckpts[0], map_location="cpu", weights_only=False)
        cfg = ck.get("cfg", {})
        model = build_model({"d_model": 768, "head": cfg.get("head", "coral"),
                             "use_hsv": cfg.get("use_hsv", True), "K": N_MGI})
        model.load_state_dict(ck["state_dict"], strict=True)
        model.to(device).eval()
        print(f"loaded {ckpts[0].name} (epoch {ck.get('best_epoch')})", flush=True)

        tf_layers = [b for b in model.blocks if isinstance(b, nn.TransformerEncoderLayer)]
        target = tf_layers[-2] if len(tf_layers) >= 2 else tf_layers[-1]
        store: Dict[str, torch.Tensor] = {}

        def hook(_m, _i, o):
            store["act"] = o
            if o.requires_grad:
                o.register_hook(lambda g: store.__setitem__("grad", g))

        h = target.register_forward_hook(hook)

        gm = json.loads((Path(EXT_ROOT) / "image_groups.json").read_text())
        samples = build_tooth_samples(gm)

        def prep(s_):
            bgr = cv2.imread(s_["image_path"])
            crop = crop_tooth(bgr, s_) if bgr is not None else None
            if crop is None:
                return None, None, None
            rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
            x = rgb.astype(np.float32) / 255.0
            x = (x - np.array([0.485, 0.456, 0.406], np.float32)) / np.array(
                [0.229, 0.224, 0.225], np.float32)
            img = torch.from_numpy(x.transpose(2, 0, 1)).float()
            hv = compute_hsv_features(crop, PATCH)
            hv = cv2.resize(hv, (N_PATCH, N_PATCH), interpolation=cv2.INTER_LINEAR)
            return img, torch.from_numpy(hv).float(), rgb

        def cam_for(img, hv, k):
            model.zero_grad(set_to_none=True)
            out = model(img.unsqueeze(0).to(device), hv.unsqueeze(0).to(device))
            lg = out["logits"]
            lg[0, min(k, lg.shape[1] - 1)].backward()
            act, grad = store["act"][0, 1:], store["grad"][0, 1:]
            raw = (act * grad).sum(-1)
            c = torch.relu(raw)
            if float(c.max()) <= 0:
                c = raw.abs()
            c = c.reshape(N_PATCH, N_PATCH).detach().cpu().float().numpy()
            # Transformer attention sinks put almost all mass on one border token.
            # Min-max normalising against that single outlier flattens everything
            # else to zero, so report the sink fraction and ALSO normalise robustly
            # (clip at the 99th percentile) to expose any structure underneath.
            flat = c.ravel()
            sink_frac = float(flat.max() / flat.sum()) if flat.sum() > 0 else float("nan")
            hi = np.percentile(flat, 99)
            cr = np.clip(c, 0, hi if hi > 0 else 1)
            cr = (cr - cr.min()) / (cr.max() - cr.min()) if cr.max() > cr.min()                 else np.zeros_like(cr)
            if c.max() > c.min():
                c = (c - c.min()) / (c.max() - c.min())
            p = ordinal_probs(lg.detach().cpu().numpy(), cfg.get("head", "coral"))[0]
            up = lambda a: cv2.resize(a, (IMAGE_SIZE, IMAGE_SIZE),
                                      interpolation=cv2.INTER_CUBIC)
            return up(c), up(cr), sink_frac, p

        chosen = []
        for lvl in range(N_MGI):
            cands = [s_ for s_ in samples if s_["label"] == lvl]
            chosen.extend(cands[:per_grade])
        cols = N_MGI
        fig, ax = plt.subplots(2, cols, figsize=(2.9 * cols, 6.2), dpi=200)
        ax = np.atleast_2d(ax)
        stats = []
        for j, lvl in enumerate(range(N_MGI)):
            pick = [s_ for s_ in chosen if s_["label"] == lvl]
            if not pick:
                ax[0, j].axis("off")
                ax[1, j].axis("off")
                continue
            s_ = pick[0]
            img, hv, rgb = prep(s_)
            if img is None:
                continue
            cam, cam_robust, sink, p = cam_for(img, hv, max(lvl - 1, 0))
            # gingival margin sits at the crop periphery; the tooth body is central
            band = np.ones((IMAGE_SIZE, IMAGE_SIZE), bool)
            m = int(IMAGE_SIZE * 0.28)
            band[m:-m, m:-m] = False
            stats.append({"tooth_id": s_["tooth_id"], "true_mgi": lvl,
                          "pred_expected": float((p * np.arange(len(p))).sum()),
                          "sink_fraction_top_patch": round(sink, 4),
                          "robust_periphery": round(float(cam_robust[band].mean()), 4),
                          "robust_centre": round(float(cam_robust[~band].mean()), 4)})
            ax[0, j].imshow(rgb)
            ax[0, j].set_title(f"true MGI {lvl}", fontsize=9)
            im = ax[1, j].imshow(rgb)
            im = ax[1, j].imshow(cam_robust, cmap="magma", alpha=0.55, vmin=0, vmax=1)
            ax[1, j].set_title(f"pred {stats[-1]['pred_expected']:.2f}", fontsize=9)
            ax[1, j].text(0.5, 0.03,
                          f"one patch holds {100*sink:.0f}% of raw mass",
                          transform=ax[1, j].transAxes, ha="center", va="bottom",
                          fontsize=7,
                          bbox=dict(facecolor="white", alpha=0.85, edgecolor="none",
                                    boxstyle="round,pad=0.25"))
            for r_ in range(2):
                ax[r_, j].set_xticks([])
                ax[r_, j].set_yticks([])
        # The sink belongs to THIS tooth-crop model only (31-53% of mass in one patch);
        # the whole-image v2 model is diffuse (<1%). Do not generalise across regimes.
        fig.suptitle("Tooth-crop model: post-hoc attribution is dominated by a "
                     "transformer attention sink (99th-percentile clipped)",
                     fontsize=11, x=0.01, ha="left")
        fig.tight_layout(rect=[0, 0.02, 0.97, 0.95], h_pad=2.6)
        cb = fig.colorbar(im, ax=ax[1, :].tolist(), fraction=0.018, pad=0.01)
        cb.set_label("normalised attribution", fontsize=8)
        cb.ax.tick_params(labelsize=7)
        out = Path(OUT_ROOT)
        out.mkdir(parents=True, exist_ok=True)
        fig.savefig(out / "N5_gradcam_teeth.png", bbox_inches="tight", facecolor="white")
        plt.close(fig)
        h.remove()

        res = {"figure": "N5_gradcam_teeth.png", "checkpoint": ckpts[0].name,
               "examples": stats}
        (out / "visualise_teeth_summary.json").write_text(json.dumps(res, indent=2))
        volume.commit()
        print(json.dumps(res, indent=2))
        return res

    @app.local_entrypoint()
    def main(arms: str = "full", epochs: int = 40, folds: str = "0,1,2,3,4",
             seed: int = 42):
        print(json.dumps(orchestrate.remote(
            [a.strip() for a in arms.split(",") if a.strip()], epochs,
            [int(f) for f in folds.split(",") if f.strip()], seed),
            indent=2, default=str))
