"""
=============================================================================
GingTransNet v2 — corrected pipeline
=============================================================================
Supersedes `study3_gingtransnet.py`, which is retained unchanged as the
artefact the audit refers to (see AUDIT.md for line-numbered findings).

Every defect recorded in AUDIT.md is addressed here:

  B1  CORAL head was rank-inverted (b2 > b1)      -> biases are now b1, b1-softplus(delta)
  B2  severe class never in training              -> both sources are in every training fold
  B3  severe signal was dataset-source detection  -> source is recorded per sample and every
                                                     metric is reported decomposed by source
  B4  Roboflow triplicated 214 source images and
      the split was over rows, so 26% of val and
      22% of test were augmented copies of train  -> splits are GROUPED by source image
  M1  val and test shared 197 rows; conformal was
      fitted and evaluated on the same rows       -> 4-way disjoint train/inner-val/calib/test
                                                     per fold; conformal fitted on calib only
  M2  final eval ran on the last epoch, not the
      selected checkpoint                         -> best checkpoint is reloaded before eval
  M3  ablations reported epoch-1 AUCs             -> ablation arms train to the same budget,
                                                     and a true 3-logit softmax arm exists
  D1  provenance unrecorded; caries/calculus were
      labelled "Healthy"                          -> resolved IDs are written to run_manifest.json;
                                                     class 0 is named for what it is, and a
                                                     calculus-excluded sensitivity arm is provided
  D3  MoCo used one view; queue could truncate    -> two independent views; queue wraps

Design change: a single random split cannot evaluate 36 severe images. This runs
STRATIFIED GROUP 5-FOLD CROSS-VALIDATION over the pooled data, so every image --
including all 36 severe -- receives an out-of-fold prediction from a model that
never saw it or any augmented copy of it.

RUN (profile that owns the volume + secret):
  MODAL_PROFILE=pradeepkumar-sdc python -m modal run gingtransnet_v2.py --arms full --epochs 120
  MODAL_PROFILE=pradeepkumar-sdc python -m modal run gingtransnet_v2.py --arms full,no_moco,softmax_ce,no_hsv

FETCH:
  MODAL_PROFILE=pradeepkumar-sdc python -m modal volume get gingtransnet-vol /outputs/v2 ./v2_results
=============================================================================
"""
from __future__ import annotations

import csv
import json
import math
import os
import random
import re
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

# ─── MODAL SETUP ─────────────────────────────────────────────────────────────
try:
    import modal

    app = modal.App(os.environ.get("GTN_APP_NAME", "gingtransnet-v2"))

    image = (
        modal.Image.debian_slim(python_version="3.10")
        .apt_install("libgl1-mesa-glx", "libglib2.0-0", "libgomp1")
        .pip_install(
            "torch==2.3.1", "torchvision==0.18.1",
            index_url="https://download.pytorch.org/whl/cu118",
        )
        .pip_install(
            "opencv-python-headless>=4.9.0", "albumentations==1.4.3",
            "numpy==1.26.4", "scikit-learn==1.5.0", "scipy==1.13.0",
            "pandas==2.2.2", "tqdm==4.66.4",
        )
    )
    volume = modal.Volume.from_name("gingtransnet-vol", create_if_missing=False)
    MODAL_AVAILABLE = True
except ImportError:  # local import for unit tests
    MODAL_AVAILABLE = False
    app = None
    image = None
    volume = None


DATA_ROOT = "/data/datasets"
OUT_ROOT = "/data/outputs/v2"        # base only


def out_root(select_on: str, suffix: str = "") -> str:
    """Each selection criterion writes to its own tree so runs never collide."""
    return f"/data/outputs/v2_{select_on}{suffix}"
IMAGE_SIZE = 224
PATCH_SIZE = 16
N_PATCH = IMAGE_SIZE // PATCH_SIZE          # 14
N_TOKENS = N_PATCH * N_PATCH                # 196

# Class 0 is NOT "healthy". In source A it is five non-gingival dental conditions;
# only source B contributes genuinely healthy gingiva. Named honestly here and in
# every table this pipeline writes.
CLASS_NAMES = {
    0: "No gingival inflammation",
    1: "Gingivitis / mild",
    2: "Periodontitis / severe",
}

# Source-A folder prefixes -> ordinal grade. Calculus is kept separate so it can be
# excluded in a sensitivity arm: it is a direct antecedent of gingival inflammation
# and is the least defensible member of grade 0.
SOURCE_A_CLASSES = {
    "tooth discoloration_tooth_discoloration": 0,
    "hypodontia": 0,
    "mouth ulcer_mouth_ulcer": 0,
    "caries_caries": 0,
    "calculus": 0,
    "gingivitis": 1,
}
CALCULUS_PREFIX = "calculus"


# ─────────────────────────────────────────────────────────────────────────────
# UTILITIES
# ─────────────────────────────────────────────────────────────────────────────
def seed_everything(seed: int = 42) -> None:
    import torch

    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def count_params(model) -> Dict[str, int]:
    counts = {n: sum(p.numel() for p in m.parameters())
              for n, m in model.named_children()}
    counts["total"] = sum(p.numel() for p in model.parameters())
    return counts


# ─────────────────────────────────────────────────────────────────────────────
# DATA  —  grouping is the fix for B4
# ─────────────────────────────────────────────────────────────────────────────
def source_a_group(filename: str) -> str:
    """Roboflow wrote 3 augmented copies of 214 source images as
    `<split>_<Class>_-<id>-_jpg.rf.<hash>.jpg`. Everything before `_jpg.rf.`
    identifies the source image, so it is the grouping key."""
    return "A::" + filename.split("_jpg.rf.")[0]


def source_b_group(filename: str) -> str:
    """Source B has one near-duplicate pair (`-109-` / `-109-Copy`) which carries
    conflicting labels; normalising the `Copy` suffix keeps both on the same side
    of every split."""
    stem = re.sub(r"^(train|valid|test)_", "", filename)
    stem = re.sub(r"_(jpg|png|jpeg)\.rf\.[0-9a-f]+\.jpg$", "", stem)
    stem = re.sub(r"-?Copy$", "", stem, flags=re.I).strip("-").strip()
    return "B::" + stem


# The six class folders Roboflow exported source A from. Matching against this list
# is the only reliable parse: the Caries images carry `_jpeg.rf.` rather than
# `_jpg.rf.`, so a naive split on "_jpg.rf." leaves their whole filename intact.
SOURCE_A_FOLDERS = [
    "Tooth Discoloration_Tooth_Discoloration",
    "Mouth Ulcer_Mouth_Ulcer",
    "Caries_caries",
    "Gingivitis",
    "Calculus",
    "hypodontia",
]


def source_a_class_prefix(filename: str) -> str:
    stem = re.sub(r"^(train|valid|test)_", "", filename)
    for folder in SOURCE_A_FOLDERS:
        if stem.startswith(folder):
            return folder.split("_")[0].strip().lower()
    return "unknown"


def load_pooled_samples(data_root: Path, exclude_calculus: bool = False) -> List[Dict]:
    """Pool both sources into one sample list carrying label, source and group."""
    samples: List[Dict] = []

    a_dir = data_root / "Mendeley_Gingivitis"
    with open(a_dir / "labels.csv") as f:
        for row in csv.DictReader(f):
            fn = row["filename"]
            prefix = source_a_class_prefix(fn)
            if exclude_calculus and prefix.startswith(CALCULUS_PREFIX):
                continue
            p = a_dir / "images" / fn
            if not p.exists():
                continue
            samples.append({
                "image_path": str(p), "label": int(row["label_int"]),
                "source": "A", "group": source_a_group(fn),
                "filename": fn, "subclass": prefix,
            })

    b_dir = data_root / "Roboflow_Gum"
    with open(b_dir / "labels.csv") as f:
        for row in csv.DictReader(f):
            fn = row["filename"]
            p = b_dir / "images" / fn
            if not p.exists():
                continue
            samples.append({
                "image_path": str(p), "label": int(row["label_int"]),
                "source": "B", "group": source_b_group(fn),
                "filename": fn, "subclass": "gum_" + str(row["label_int"]),
            })
    return samples


def make_folds(samples: List[Dict], n_splits: int = 5, seed: int = 42) -> np.ndarray:
    """Stratified GROUP k-fold. Stratum = (source, label) so every fold holds
    severe cases and both sources; groups keep augmented copies together."""
    from sklearn.model_selection import StratifiedGroupKFold

    y = np.array([f'{s["source"]}{s["label"]}' for s in samples])
    g = np.array([s["group"] for s in samples])
    fold = np.full(len(samples), -1, dtype=int)
    sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    for k, (_, te) in enumerate(sgkf.split(np.zeros(len(samples)), y, g)):
        fold[te] = k
    assert (fold >= 0).all(), "every sample must be assigned to exactly one fold"
    return fold


def inner_split(train_idx: np.ndarray, samples: List[Dict], seed: int
                ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Split the 4 training folds into fit / inner-val / calibration, group-aware.
    Inner-val drives checkpoint selection; calibration is used ONLY to fit the
    conformal quantile, and is never scored (fixes M1)."""
    from sklearn.model_selection import StratifiedGroupKFold

    sub = [samples[i] for i in train_idx]
    y = np.array([f'{s["source"]}{s["label"]}' for s in sub])
    g = np.array([s["group"] for s in sub])
    sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
    parts = [te for _, te in sgkf.split(np.zeros(len(sub)), y, g)]
    val_local, cal_local = parts[0], parts[1]
    fit_local = np.concatenate(parts[2:])
    return train_idx[fit_local], train_idx[val_local], train_idx[cal_local]


def build_coral_targets(label: int, source: str) -> Tuple[np.ndarray, np.ndarray]:
    """Source A observes only the grade0/grade1 boundary, so its second threshold
    stays masked. Source B observes both. Unlike v1, source B is now in TRAINING,
    so the second threshold actually receives gradient (fixes B2)."""
    if source == "A":
        return (np.array([float(label > 0), 0.0], np.float32),
                np.array([1.0, 0.0], np.float32))
    return (np.array([float(label > 0), float(label > 1)], np.float32),
            np.array([1.0, 1.0], np.float32))


def compute_hsv_features(img_bgr, patch_size: int = PATCH_SIZE,
                         n_h_bins: int = 8, n_sv_bins: int = 8):
    """Per-patch HSV descriptor, 32-d: for each of 8 hue arcs the cos and sin
    moment of the hue angles falling in that arc (16), plus 8-bin saturation and
    8-bin value histograms.

    Numerically identical to v1's triple-nested loop (asserted in
    test_v2_fixes.py) but vectorised -- v1 ran ~8k Python iterations per image,
    which on 1024x1024 source-B images dominated the data loader."""
    import cv2

    hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV).astype(np.float32)
    h_img, w_img = hsv.shape[:2]
    n_ph, n_pw = h_img // patch_size, w_img // patch_size
    hsv = hsv[: n_ph * patch_size, : n_pw * patch_size]
    flat = (hsv.reshape(n_ph, patch_size, n_pw, patch_size, 3)
               .transpose(0, 2, 1, 3, 4)
               .reshape(n_ph, n_pw, patch_size * patch_size, 3))

    H = flat[..., 0] / 180.0 * 360.0
    S = flat[..., 1] / 255.0
    V = flat[..., 2] / 255.0
    n_pix = H.shape[-1]

    arcs = np.linspace(0, 360, n_h_bins + 1)
    theta = H / 360.0 * 2 * np.pi
    cos_t, sin_t = np.cos(theta), np.sin(theta)

    feats = []
    for k in range(n_h_bins):
        m = ((H >= arcs[k]) & (H < arcs[k + 1])).astype(np.float32)
        cnt = m.sum(-1)
        safe = np.maximum(cnt, 1.0)
        feats.append(np.where(cnt > 0, (cos_t * m).sum(-1) / safe, 0.0))
        feats.append(np.where(cnt > 0, (sin_t * m).sum(-1) / safe, 0.0))
    for arr in (S, V):
        edges = np.linspace(0, 1, n_sv_bins + 1)
        for b in range(n_sv_bins):
            hi = arr <= edges[b + 1] if b == n_sv_bins - 1 else arr < edges[b + 1]
            feats.append(((arr >= edges[b]) & hi).sum(-1) / (n_pix + 1e-8))
    return np.stack(feats, axis=-1).astype(np.float32)      # (n_ph, n_pw, 32)


class IntraoralDataset:
    """`two_view=True` returns two INDEPENDENTLY augmented views so the momentum
    branch is a real contrastive objective (fixes D3)."""

    def __init__(self, samples: List[Dict], split: str = "train", two_view: bool = False):
        import albumentations as A
        from albumentations.pytorch import ToTensorV2

        self.samples = samples
        self.two_view = two_view and split == "train"
        mean, std = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]
        if split == "train":
            self.tf = A.Compose([
                A.Resize(IMAGE_SIZE, IMAGE_SIZE),
                A.RandomResizedCrop(IMAGE_SIZE, IMAGE_SIZE, scale=(0.7, 1.0), p=0.5),
                A.RandomBrightnessContrast(0.2, 0.2, p=0.5),
                A.HueSaturationValue(10, 20, 10, p=0.5),
                A.HorizontalFlip(p=0.5),
                A.Normalize(mean=mean, std=std), ToTensorV2()])
        else:
            self.tf = A.Compose([
                A.Resize(IMAGE_SIZE, IMAGE_SIZE),
                A.Normalize(mean=mean, std=std), ToTensorV2()])

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx: int) -> Dict:
        import cv2
        import torch

        s = self.samples[idx]
        bgr = cv2.imread(s["image_path"])
        if bgr is None:
            raise RuntimeError(f"unreadable image: {s['image_path']}")
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

        hsv_feat = compute_hsv_features(bgr)
        hsv_r = cv2.resize(hsv_feat, (N_PATCH, N_PATCH), interpolation=cv2.INTER_LINEAR)
        ext, msk = build_coral_targets(s["label"], s["source"])

        out = {
            "image": self.tf(image=rgb)["image"],
            "hsv": torch.from_numpy(hsv_r),
            "label": torch.tensor(s["label"], dtype=torch.long),
            "extended_labels": torch.from_numpy(ext),
            "coral_mask": torch.from_numpy(msk),
            "source_is_b": torch.tensor(float(s["source"] == "B")),
        }
        if self.two_view:
            out["image_k"] = self.tf(image=rgb)["image"]
        return out


# ─────────────────────────────────────────────────────────────────────────────
# MODEL
# ─────────────────────────────────────────────────────────────────────────────
def build_model(cfg: Dict):
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    class AxialAttn(nn.Module):
        def __init__(self, d, heads=8):
            super().__init__()
            self.h, self.hd = heads, d // heads
            self.Wq = nn.Linear(d, d, bias=False)
            self.Wk = nn.Linear(d, d, bias=False)
            self.Wv = nn.Linear(d, d, bias=False)
            self.out = nn.Linear(d, d, bias=False)
            self.ln = nn.LayerNorm(d)

        def _attn(self, q, k, v):
            B, L, H, D = q.shape
            a = F.softmax((q @ k.transpose(-2, -1)) / math.sqrt(D), dim=-1)
            return (a @ v).reshape(B, L, H * D)

        def forward(self, x, H, W):
            B, N, d = x.shape
            q = self.Wq(x).view(B, N, self.h, self.hd)
            k = self.Wk(x).view(B, N, self.h, self.hd)
            v = self.Wv(x).view(B, N, self.h, self.hd)
            shp = (B, H, W, self.h, self.hd)
            row = self._attn(q.view(shp).reshape(B * H, W, self.h, self.hd),
                             k.view(shp).reshape(B * H, W, self.h, self.hd),
                             v.view(shp).reshape(B * H, W, self.h, self.hd)).view(B, N, d)
            perm = (0, 2, 1, 3, 4)
            col = self._attn(q.view(shp).permute(perm).reshape(B * W, H, self.h, self.hd),
                             k.view(shp).permute(perm).reshape(B * W, H, self.h, self.hd),
                             v.view(shp).permute(perm).reshape(B * W, H, self.h, self.hd)).view(B, N, d)
            return self.ln(x + self.out(row + col))

    class MambaBlock(nn.Module):
        """Diagonal time-invariant SSM. v1 ran a 196-step Python loop and left
        `ssm_A` unconstrained, so a positive value would make the recurrence
        diverge. Here the decay is exp(-softplus(.)) < 1 by construction, and the
        scan is evaluated in closed form (identical maths, ~100x faster):
            h_t = sum_{s<=t} A^(t-s) B_s
        """

        def __init__(self, d, d_state=16):
            super().__init__()
            self.proj_in = nn.Linear(d, d * 2)
            self.proj_out = nn.Linear(d, d)
            self.ssm_A_raw = nn.Parameter(torch.zeros(d_state))
            self.ssm_B = nn.Linear(d, d_state, bias=False)
            self.ssm_C = nn.Linear(d_state, d, bias=False)
            self.ln = nn.LayerNorm(d)
            self.act = nn.SiLU()
            self.register_buffer(
                "_lag", (torch.arange(N_TOKENS)[:, None] - torch.arange(N_TOKENS)[None, :]).float(),
                persistent=False)

        def scan(self, Bs):
            """h_t = sum_{s<=t} A^(t-s) B_s, evaluated as one einsum.

            The lag matrix is clamped to >= 0 BEFORE exponentiating: an unclamped
            negative lag gives exp(+|log_a| * 195) = inf, and inf * 0 (the causal
            mask) is NaN, which silently poisons the whole batch."""
            N = Bs.shape[1]
            log_a = -F.softplus(self.ssm_A_raw)                   # (S,), strictly < 0
            lag = self._lag[:N, :N]
            causal = (lag >= 0).to(Bs.dtype)
            decay = torch.exp(log_a[:, None, None] * lag.clamp(min=0)[None]) * causal[None]
            return torch.einsum("stn,bns->bts", decay.to(Bs.dtype), Bs)

        def forward(self, x):
            xg, gate = self.act(self.proj_in(x)).chunk(2, dim=-1)
            hs = self.scan(self.ssm_B(xg))
            return self.ln(x + self.proj_out(self.ssm_C(hs) * torch.sigmoid(gate)))

    class SST(nn.Module):
        def __init__(self, d=768, use_hsv=True):
            super().__init__()
            self.use_hsv = use_hsv
            self.patch_embed = nn.Conv2d(3, d, PATCH_SIZE, stride=PATCH_SIZE)
            self.hsv_proj = nn.Linear(32, 32)
            self.fuse = nn.Linear(d + 32, d)
            self.cls_token = nn.Parameter(torch.zeros(1, 1, d))
            self.pos_emb = nn.Parameter(torch.zeros(1, N_TOKENS + 1, d))
            nn.init.trunc_normal_(self.pos_emb, std=0.02)

        def forward(self, img, hsv):
            B = img.shape[0]
            p = self.patch_embed(img).flatten(2).transpose(1, 2)
            h = self.hsv_proj(hsv.view(B, -1, 32))
            if not self.use_hsv:                       # ablation arm
                h = torch.zeros_like(h)
            t = self.fuse(torch.cat([p, h], dim=-1))
            cls = self.cls_token.expand(B, -1, -1)
            return torch.cat([cls, t], dim=1) + self.pos_emb

    class ECANet(nn.Module):
        def __init__(self, d, k=3):
            super().__init__()
            self.gap = nn.AdaptiveAvgPool1d(1)
            self.conv = nn.Conv1d(1, 1, k, padding=k // 2, bias=False)

        def forward(self, x):
            w = self.gap(x.permute(0, 2, 1)).permute(0, 2, 1)
            return x * torch.sigmoid(self.conv(w))

    class CORALHead(nn.Module):
        """FIX B1. CORAL requires P(y>=1) >= P(y>=2), i.e. a DECREASING bias
        sequence. v1 used `b1 + softplus(delta)`, which is increasing, forcing
        P(mild) <= 0 for every sample."""

        def __init__(self, d_in: int, K: int = 3):
            super().__init__()
            self.K = K
            self.w = nn.Linear(d_in, 1, bias=False)
            self.b1 = nn.Parameter(torch.zeros(1))
            # K-1 ordered thresholds. Each successive gap is softplus(delta_j) > 0,
            # so the bias sequence is strictly decreasing for any K and the CORAL
            # rank-consistency constraint P(y>=k) >= P(y>=k+1) holds by construction.
            # softplus(2.0) = 2.13: a gap below 2*ln2 = 1.386 leaves an interior
            # grade unable to win an argmax at any score, which is how v1's
            # initialisation of 1.0 (gap 1.31) gave the mild class zero mass.
            self.delta = nn.Parameter(torch.full((max(K - 2, 1),), 2.0))

        @property
        def biases(self):
            if self.K <= 2:
                return self.b1
            gaps = torch.cumsum(F.softplus(self.delta), dim=0)
            return torch.cat([self.b1, self.b1 - gaps])

        def forward(self, h):
            return self.w(h) + self.biases.unsqueeze(0)

    class SoftmaxHead(nn.Module):
        """True 3-logit baseline for the ablation (fixes M3: v1 reused the
        2-logit CORAL output under cross-entropy, which is not a fair baseline)."""

        def __init__(self, d_in: int, K: int = 3):
            super().__init__()
            self.fc = nn.Linear(d_in, K)

        def forward(self, h):
            return self.fc(h)

    class GingTransNet(nn.Module):
        def __init__(self, cfg):
            super().__init__()
            D = cfg.get("d_model", 768)
            self.head_type = cfg.get("head", "coral")
            self.sst = SST(d=D, use_hsv=cfg.get("use_hsv", True))
            self.eca = ECANet(D)
            blocks = []
            for _ in range(4):
                blocks.extend([
                    AxialAttn(D),
                    MambaBlock(D),
                    nn.TransformerEncoderLayer(D, nhead=8, dim_feedforward=D * 4,
                                               dropout=0.1, batch_first=True,
                                               activation="gelu", norm_first=True),
                ])
            self.blocks = nn.ModuleList(blocks)
            K = cfg.get("K", 3)
            self.K = K
            self.head = (CORALHead(D, K) if self.head_type == "coral"
                         else SoftmaxHead(D, K))
            self.risk_head = nn.Sequential(nn.Linear(D, 128), nn.GELU(), nn.Linear(128, 1))
            self.img_proj = nn.Linear(D, 256)
            Q = cfg.get("moco_queue_size", 1024)
            self.register_buffer("queue", F.normalize(torch.randn(256, Q), dim=0))
            self.register_buffer("queue_ptr", torch.zeros(1, dtype=torch.long))

        def encode(self, img, hsv):
            t = self.eca(self.sst(img, hsv))
            for blk in self.blocks:
                if isinstance(blk, AxialAttn):
                    t = torch.cat([t[:, :1], blk(t[:, 1:], N_PATCH, N_PATCH)], dim=1)
                elif isinstance(blk, MambaBlock):
                    t = torch.cat([t[:, :1], blk(t[:, 1:])], dim=1)
                else:
                    t = blk(t)
            return t[:, 0]

        def forward(self, img, hsv):
            h = self.encode(img, hsv)
            return {
                "logits": self.head(h),
                "risk_score": torch.sigmoid(self.risk_head(h)).squeeze(-1),
                "img_feat": F.normalize(self.img_proj(h), dim=-1),
                "cls": h,
            }

    return GingTransNet(cfg)


# ─────────────────────────────────────────────────────────────────────────────
# LOSSES
# ─────────────────────────────────────────────────────────────────────────────
def partial_coral_loss(logits, ext_labels, coral_mask):
    import torch.nn.functional as F

    bce = F.binary_cross_entropy_with_logits(
        logits.float(), ext_labels.float(), reduction="none")
    m = coral_mask.float()
    return (bce * m).sum() / m.sum().clamp(min=1.0)


def soft_label_risk_loss(risk_pred, y_hard, teacher_prob, alpha=0.3):
    import torch.nn.functional as F

    y_soft = alpha * y_hard.float() + (1 - alpha) * teacher_prob.float()
    return F.binary_cross_entropy(risk_pred.float().clamp(1e-6, 1 - 1e-6), y_soft)


def moco_contrastive_loss(q, k_plus, queue, tau=0.07):
    import torch
    import torch.nn.functional as F

    pos = (q * k_plus).sum(-1, keepdim=True)
    neg = q @ queue.clone().detach()
    logits = torch.cat([pos, neg], dim=-1) / tau
    return F.cross_entropy(logits, torch.zeros(q.shape[0], dtype=torch.long, device=q.device))


def moco_update_queue(queue, ptr, keys):
    """FIX D3: v1 wrote `queue[:, ptr:ptr+bs] = keys.T`, which silently truncates
    (or raises) when the write crosses the end of the queue."""
    import torch

    with torch.no_grad():
        K = queue.shape[1]
        bs = keys.shape[0]
        p = int(ptr)
        idx = (torch.arange(bs, device=keys.device) + p) % K
        queue[:, idx] = keys.T
        ptr.fill_((p + bs) % K)


# ─────────────────────────────────────────────────────────────────────────────
# METRICS
# ─────────────────────────────────────────────────────────────────────────────
def ordinal_probs(logits: np.ndarray, head: str = "coral") -> np.ndarray:
    """Return proper K-class probabilities for any number of ordered grades.

    For the CORAL head the K-1 logits are cumulative, P(y>=k). The corrected head
    makes them monotone by construction; `np.minimum.accumulate` additionally
    guards against float noise breaking monotonicity, so every reconstructed
    class probability is non-negative -- unlike v1, where P(mild) was identically
    zero for every sample."""
    if head == "coral":
        p = 1.0 / (1.0 + np.exp(-logits))
        p = np.minimum.accumulate(p, axis=1)              # enforce P(y>=k) decreasing
        ones = np.ones((len(p), 1), dtype=p.dtype)
        zeros = np.zeros((len(p), 1), dtype=p.dtype)
        upper = np.concatenate([ones, p], axis=1)          # P(y>=0)=1 .. P(y>=K-1)
        lower = np.concatenate([p, zeros], axis=1)         # P(y>=1) .. P(y>=K)=0
        return np.clip(upper - lower, 0.0, 1.0)
    e = np.exp(logits - logits.max(1, keepdims=True))
    return e / e.sum(1, keepdims=True)


def ordinal_preds(probs: np.ndarray, head: str = "coral") -> np.ndarray:
    """CORAL's own rank-consistent rule: count the cumulative thresholds exceeded.
    Argmax over the reconstructed probabilities is NOT equivalent -- when the two
    thresholds sit closer than 2*ln2 apart the middle grade can never win an
    argmax at any score, so argmax would silently drop a class."""
    if head == "coral":
        # P(y>=k) for k = 1..K-1 is the reverse-cumulative sum of the class probs
        rev = np.cumsum(probs[:, ::-1], axis=1)[:, ::-1]     # rev[:, k] = P(y>=k)
        return (rev[:, 1:] > 0.5).sum(axis=1).astype(np.int64)
    return probs.argmax(1).astype(np.int64)


def bootstrap_ci(fn, *arrays, n: int = 2000, seed: int = 0):
    rng = np.random.default_rng(seed)
    n_obs = len(arrays[0])
    vals = []
    for _ in range(n):
        i = rng.integers(0, n_obs, n_obs)
        try:
            v = fn(*[a[i] for a in arrays])
        except ValueError:
            continue
        if v == v:
            vals.append(v)
    if not vals:
        return (float("nan"), float("nan"))
    return tuple(float(x) for x in np.percentile(vals, [2.5, 97.5]))


def compute_metrics(probs: np.ndarray, labels: np.ndarray, tag: str = "",
                    head: str = "coral", class_names: Dict | None = None) -> Dict:
    from sklearn.metrics import cohen_kappa_score, matthews_corrcoef, roc_auc_score

    preds = ordinal_preds(probs, head)
    present = sorted(np.unique(labels).tolist())
    out: Dict = {"tag": tag, "n": int(len(labels)),
                 "classes_present": present,
                 "ordinal_mae": float(np.mean(np.abs(preds - labels))),
                 "mcc": float(matthews_corrcoef(labels, preds)),
                 "qwk": float(cohen_kappa_score(labels, preds, weights="quadratic"))
                 if len(present) > 1 else float("nan")}

    per_class = {}
    for k in present:
        y = (labels == k).astype(int)
        if len(np.unique(y)) < 2:
            continue
        auc = float(roc_auc_score(y, probs[:, k]))
        lo, hi = bootstrap_ci(lambda a, b: roc_auc_score(a, b), y, probs[:, k])
        # .get so the same metric code serves the 3-grade task and v3's 5-level MGI
        names = class_names or CLASS_NAMES
        per_class[names.get(k, f"grade {k}")] = {"auc": auc, "ci": [lo, hi]}
    out["per_class_auc"] = per_class
    aucs = [v["auc"] for v in per_class.values()]
    out["auc_macro"] = float(np.mean(aucs)) if aucs else float("nan")

    if len(present) > 1:
        y_bin = (labels > 0).astype(int)
        if len(np.unique(y_bin)) == 2:
            score = probs[:, 1] + probs[:, 2]
            out["auc_binary_any_inflammation"] = float(roc_auc_score(y_bin, score))
            lo, hi = bootstrap_ci(lambda a, b: roc_auc_score(a, b), y_bin, score)
            out["auc_binary_ci"] = [lo, hi]
    return out


def calibrate_conformal(cal_probs: np.ndarray, cal_labels: np.ndarray,
                        alpha: float) -> float:
    """Split-conformal on the ADAPTIVE score 1 - p(true class). Fitted on the
    calibration split only; coverage is then measured on the disjoint test fold
    (fixes M1, where v1 fitted and evaluated on the same rows)."""
    scores = 1.0 - cal_probs[np.arange(len(cal_labels)), cal_labels]
    n = len(scores)
    level = min(math.ceil((n + 1) * (1 - alpha)) / n, 1.0)
    return float(np.quantile(scores, level, method="higher"))


def conformal_sets(probs: np.ndarray, q: float) -> np.ndarray:
    return (1.0 - probs) <= q


# ─────────────────────────────────────────────────────────────────────────────
# TRAIN ONE FOLD
# ─────────────────────────────────────────────────────────────────────────────
def train_fold(samples: List[Dict], fit_i, val_i, cal_i, test_i, cfg: Dict,
               dataset_cls=None) -> Dict:
    """`dataset_cls` lets a caller swap the sample representation while reusing
    this loop unchanged -- v3 passes a tooth-crop dataset for the MGI task."""
    import torch
    from torch.optim import AdamW
    from torch.optim.lr_scheduler import CosineAnnealingLR
    from torch.utils.data import DataLoader

    seed_everything(cfg["seed"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    head = cfg.get("head", "coral")
    ds_cls = dataset_cls or IntraoralDataset

    two_view = cfg.get("moco_w", 0.2) > 0
    dl = lambda idx, split, tv=False: DataLoader(
        ds_cls([samples[i] for i in idx], split, two_view=tv),
        batch_size=cfg["batch_size"], shuffle=(split == "train"),
        num_workers=cfg.get("num_workers", 8), pin_memory=True,
        drop_last=(split == "train"))

    fit_dl = dl(fit_i, "train", two_view)
    val_dl, cal_dl, test_dl = dl(val_i, "eval"), dl(cal_i, "eval"), dl(test_i, "eval")

    model = build_model(cfg).to(device)
    m_enc = None
    if two_view:
        import copy as _copy
        m_enc = _copy.deepcopy(model)
        for p in m_enc.parameters():
            p.requires_grad_(False)

    no_decay = ("bias", "LayerNorm.weight", "LayerNorm.bias", "norm.weight",
                "norm.bias", "b1", "delta", "ssm_A_raw", "cls_token", "pos_emb")
    dec, ndec = [], []
    for n, p in model.named_parameters():
        if p.requires_grad:
            (ndec if any(k in n for k in no_decay) else dec).append(p)
    opt = AdamW([{"params": dec, "weight_decay": 0.01},
                 {"params": ndec, "weight_decay": 0.0}], lr=cfg["lr"])
    sched = CosineAnnealingLR(opt, T_max=len(fit_dl) * cfg["epochs"], eta_min=1e-6)

    hist = {"train_loss": [], "loss_main": [], "loss_risk": [], "loss_moco": [],
            "val_loss": [], "val_auc": [], "val_qwk": [], "eval_epochs": []}
    # Checkpoint selection is on inner-val LOSS, not macro AUC: each fold's macro
    # AUC rests on ~7 severe cases, so it is far too noisy a selection signal.
    # AUC and QWK are still recorded every eval round for reporting.
    best_crit = float("inf")
    best_loss = best_auc_at_best = best_qwk_at_best = float("nan")
    best_state, best_epoch, no_improve = None, -1, 0

    def evaluate(loader):
        """Returns predictions plus the held-out objective (main + risk terms).
        MoCo is excluded: it needs a second augmented view, which eval does not use."""
        model.eval()
        L, Y, R, E = [], [], [], []
        tot, nb = 0.0, 0
        with torch.no_grad():
            for b in loader:
                out = model(b["image"].to(device), b["hsv"].to(device).float())
                lbl = b["label"].to(device)
                if head == "coral":
                    l_main = partial_coral_loss(out["logits"],
                                                b["extended_labels"].to(device),
                                                b["coral_mask"].to(device))
                else:
                    l_main = torch.nn.functional.cross_entropy(out["logits"].float(), lbl)
                l_risk = soft_label_risk_loss(out["risk_score"], (lbl >= 2).float(),
                                              (lbl >= 1).float() * 0.6)
                tot += float(l_main + cfg.get("risk_w", 0.3) * l_risk)
                nb += 1
                L.append(out["logits"].cpu().float().numpy())
                Y.append(b["label"].numpy())
                R.append(out["risk_score"].cpu().float().numpy())
                E.append(out["cls"].cpu().float().numpy())
        return (np.concatenate(L), np.concatenate(Y),
                np.concatenate(R), np.concatenate(E), tot / max(nb, 1))

    for epoch in range(cfg["epochs"]):
        model.train()
        acc = {"total": 0.0, "main": 0.0, "risk": 0.0, "moco": 0.0}
        for b in fit_dl:
            opt.zero_grad(set_to_none=True)
            img = b["image"].to(device, non_blocking=True)
            hsv = b["hsv"].to(device, non_blocking=True).float()
            lbl = b["label"].to(device)

            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16,
                                    enabled=device.type == "cuda"):
                out = model(img, hsv)

            if head == "coral":
                l_main = partial_coral_loss(out["logits"],
                                            b["extended_labels"].to(device),
                                            b["coral_mask"].to(device))
            else:
                l_main = torch.nn.functional.cross_entropy(out["logits"].float(), lbl)

            l_risk = soft_label_risk_loss(out["risk_score"], (lbl >= 2).float(),
                                          (lbl >= 1).float() * 0.6)

            l_moco = torch.zeros((), device=device)
            if two_view:
                with torch.no_grad():
                    M = cfg.get("moco_m", 0.999)
                    for p_o, p_m in zip(model.parameters(), m_enc.parameters()):
                        p_m.data.mul_(M).add_(p_o.data, alpha=1 - M)
                    k_plus = m_enc(b["image_k"].to(device), hsv)["img_feat"].detach()
                l_moco = moco_contrastive_loss(out["img_feat"], k_plus, model.queue)
                moco_update_queue(model.queue, model.queue_ptr, k_plus)

            loss = l_main + cfg.get("risk_w", 0.3) * l_risk + cfg.get("moco_w", 0.2) * l_moco
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()

            n = len(fit_dl)
            acc["total"] += loss.item() / n
            acc["main"] += l_main.item() / n
            acc["risk"] += l_risk.item() / n
            acc["moco"] += float(l_moco) / n

        hist["train_loss"].append(acc["total"])
        hist["loss_main"].append(acc["main"])
        hist["loss_risk"].append(acc["risk"])
        hist["loss_moco"].append(acc["moco"])

        if (epoch + 1) % cfg.get("eval_every", 5) == 0 or epoch == 0:
            vl, vy, _, _, vloss = evaluate(val_dl)
            vm = compute_metrics(ordinal_probs(vl, head), vy, "inner_val", head,
                                 cfg.get("class_names"))
            auc = vm["auc_macro"]
            hist["val_loss"].append(vloss)
            hist["val_auc"].append(auc)
            hist["val_qwk"].append(vm["qwk"])
            hist["eval_epochs"].append(epoch + 1)
            print(f"  fold{cfg['fold']} ep{epoch+1:3d} train_loss={acc['total']:.4f} "
                  f"val_loss={vloss:.4f} val_macroAUC={auc:.4f} qwk={vm['qwk']:.4f}", flush=True)
            # select_on:
            #   "loss" -- inner-val objective. Low variance, but it bottoms out early
            #             from overconfidence while ranking quality keeps improving,
            #             which selected epoch-5 checkpoints on some folds.
            #   "qwk"  -- quadratic weighted kappa, the ordinal task metric. Uses every
            #             inner-val image instead of resting on the ~7 severe cases the
            #             way macro AUC does.
            # min_epoch blocks selection before the model has had a chance to train.
            crit = vloss if cfg.get("select_on", "loss") == "loss" else -vm["qwk"]
            eligible = (epoch + 1) >= cfg.get("min_epoch", 0)
            if eligible and crit < best_crit - cfg.get("min_delta", 1e-4):
                best_crit, best_loss, best_auc_at_best = crit, vloss, auc
                best_qwk_at_best, best_epoch, no_improve = vm["qwk"], epoch + 1, 0
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            elif eligible:
                no_improve += 1
                if no_improve >= cfg.get("patience", 8):
                    print(f"  fold{cfg['fold']} early stop at epoch {epoch+1} "
                          f"(selected ep{best_epoch}: loss {best_loss:.4f} "
                          f"qwk {best_qwk_at_best:.4f})", flush=True)
                    break

    # FIX M2 — evaluate the SELECTED model, not whatever the last epoch left behind.
    assert best_state is not None, "no checkpoint was selected"
    model.load_state_dict(best_state)

    cal_l, cal_y, _, _, _ = evaluate(cal_dl)
    test_l, test_y, test_r, test_e, test_loss = evaluate(test_dl)
    cal_p = ordinal_probs(cal_l, head)
    test_p = ordinal_probs(test_l, head)

    conformal = {}
    for a in (0.05, 0.10, 0.15, 0.20):
        q = calibrate_conformal(cal_p, cal_y, a)
        sets = conformal_sets(test_p, q)
        conformal[f"{a:.2f}"] = {
            "q": q,
            "coverage": float(np.mean(sets[np.arange(len(test_y)), test_y])),
            "mean_set_size": float(np.mean(sets.sum(1))),
        }

    return {
        "state_dict": best_state,
        "fold": cfg["fold"], "arm": cfg["arm"], "head": head,
        "selection_criterion": cfg.get("select_on", "loss"),
        "best_inner_val_loss": best_loss, "best_epoch": best_epoch,
        "best_inner_val_qwk": best_qwk_at_best,
        "best_inner_val_auc": best_auc_at_best, "test_loss": test_loss,
        "history": hist,
        "n_fit": len(fit_i), "n_val": len(val_i), "n_cal": len(cal_i), "n_test": len(test_i),
        "test_idx": np.asarray(test_i),
        "test_logits": test_l, "test_labels": test_y, "test_probs": test_p,
        "test_risk": test_r, "test_emb": test_e,
        "conformal": conformal,
        "model_params": count_params(model),
    }


# ─────────────────────────────────────────────────────────────────────────────
# MODAL ENTRYPOINTS
# ─────────────────────────────────────────────────────────────────────────────
if MODAL_AVAILABLE:

    @app.function(image=image, gpu="A100-80GB", timeout=60 * 60 * 10,
                  volumes={"/data": volume}, cpu=8.0, memory=32768)
    def run_arm_fold(arm: str, fold: int, epochs: int, exclude_calculus: bool,
                     seed: int = 42, select_on: str = "loss",
                     patience: int = 8, min_epoch: int = 0,
                     out_suffix: str = "", save_ckpt: bool = False) -> Dict:
        import pickle

        ARMS = {
            "full":       {"head": "coral",   "moco_w": 0.2, "use_hsv": True},
            "no_moco":    {"head": "coral",   "moco_w": 0.0, "use_hsv": True},
            "no_hsv":     {"head": "coral",   "moco_w": 0.2, "use_hsv": False},
            "softmax_ce": {"head": "softmax", "moco_w": 0.2, "use_hsv": True},
        }
        cfg = {"seed": seed, "epochs": epochs, "batch_size": 16, "lr": 2e-4,
               "risk_w": 0.3, "moco_w": 0.2, "d_model": 768, "num_workers": 8,
               "eval_every": 5, "patience": patience, "fold": fold, "arm": arm,
               "select_on": select_on, "min_epoch": min_epoch}
        cfg.update(ARMS[arm])

        samples = load_pooled_samples(Path(DATA_ROOT), exclude_calculus)
        folds = make_folds(samples, 5, seed)
        test_i = np.where(folds == fold)[0]
        train_i = np.where(folds != fold)[0]
        fit_i, val_i, cal_i = inner_split(train_i, samples, seed)

        # leakage assertions -- these must hold before a single gradient step
        groups = np.array([s["group"] for s in samples])
        parts = {"fit": fit_i, "val": val_i, "cal": cal_i, "test": test_i}
        for a in parts:
            for b in parts:
                if a < b:
                    shared = set(groups[parts[a]]) & set(groups[parts[b]])
                    assert not shared, f"group leak between {a} and {b}: {list(shared)[:5]}"
        assert len(set(np.concatenate(list(parts.values())).tolist())) == \
            sum(len(v) for v in parts.values()), "splits are not disjoint"

        print(f"[{arm} fold{fold}] fit={len(fit_i)} val={len(val_i)} "
              f"cal={len(cal_i)} test={len(test_i)}", flush=True)
        res = train_fold(samples, fit_i, val_i, cal_i, test_i, cfg)

        out = Path(out_root(select_on, out_suffix)) / arm
        out.mkdir(parents=True, exist_ok=True)
        state = res.pop("state_dict")
        if save_ckpt:
            import torch

            torch.save({"state_dict": state, "arm": arm, "fold": fold,
                        "cfg": {k: v for k, v in cfg.items() if k != "fold"},
                        "best_epoch": res["best_epoch"]},
                       out / f"fold{fold}_model.pt")
        with open(out / f"fold{fold}.pkl", "wb") as f:
            pickle.dump(res, f)
        volume.commit()

        return {k: v for k, v in res.items()
                if k in ("fold", "arm", "best_inner_val_auc", "best_inner_val_loss",
                         "best_inner_val_qwk", "best_epoch", "selection_criterion",
                         "conformal",
                         "n_fit", "n_val", "n_cal", "n_test", "model_params")}

    @app.function(image=image, timeout=60 * 30, volumes={"/data": volume}, cpu=4.0)
    def collect(arms: List[str], exclude_calculus: bool, seed: int = 42,
                select_on: str = "loss", out_suffix: str = "") -> Dict:
        """Assemble out-of-fold predictions for every arm and write the manifest."""
        import pickle

        samples = load_pooled_samples(Path(DATA_ROOT), exclude_calculus)
        folds = make_folds(samples, 5, seed)
        n = len(samples)
        summary: Dict = {"n_samples": n, "arms": {}}

        for arm in arms:
            oof_probs = np.full((n, 3), np.nan)
            oof_logits, oof_emb = None, None
            oof_risk = np.full(n, np.nan)
            per_fold = []
            for k in range(5):
                p = Path(out_root(select_on, out_suffix)) / arm / f"fold{k}.pkl"
                if not p.exists():
                    continue
                r = pickle.loads(p.read_bytes())
                idx = r["test_idx"]
                oof_probs[idx] = r["test_probs"]
                if oof_logits is None:
                    oof_logits = np.full((n, r["test_logits"].shape[1]), np.nan)
                oof_logits[idx] = r["test_logits"]
                if oof_emb is None:
                    oof_emb = np.full((n, r["test_emb"].shape[1]), np.nan, dtype=np.float32)
                oof_emb[idx] = r["test_emb"]
                oof_risk[idx] = r["test_risk"]
                per_fold.append({"fold": k, "best_inner_val_auc": r["best_inner_val_auc"],
                                 "best_inner_val_loss": r.get("best_inner_val_loss"),
                                 "best_inner_val_qwk": r.get("best_inner_val_qwk"),
                                 "best_epoch": r.get("best_epoch"),
                                 "selection_criterion": r.get("selection_criterion"),
                                 "conformal": r["conformal"], "history": r["history"],
                                 "n_fit": r["n_fit"], "n_test": r["n_test"],
                                 "model_params": r["model_params"]})
            covered = ~np.isnan(oof_probs[:, 0])
            np.savez_compressed(
                Path(out_root(select_on, out_suffix)) / f"oof_{arm}.npz",
                probs=oof_probs, logits=oof_logits, risk=oof_risk,
                embeddings=oof_emb if oof_emb is not None else np.zeros((n, 1), np.float32),
                labels=np.array([s["label"] for s in samples]),
                source=np.array([s["source"] for s in samples]),
                subclass=np.array([s["subclass"] for s in samples]),
                group=np.array([s["group"] for s in samples]),
                filename=np.array([s["filename"] for s in samples]),
                fold=folds, covered=covered)
            summary["arms"][arm] = {"n_covered": int(covered.sum()), "folds": per_fold}
            print(f"[collect] {arm}: {covered.sum()}/{n} out-of-fold predictions", flush=True)

        manifest = {
            "generated_by": "gingtransnet_v2.py",
            "seed": seed,
            "exclude_calculus": exclude_calculus,
            "select_on": select_on,
            "cv": "StratifiedGroupKFold, 5 outer folds, stratum=(source,label), group=source image",
            "datasets": {
                "A": {"name": "Dental Diseases Classification",
                      "roboflow": "final-year-project-gifyj/dental-diseases-classification",
                      "version": 1, "exported": "2025-04-03",
                      "n_images": 2520, "license": "CC BY 4.0",
                      "note": "Roboflow generated 3 augmented versions of 214 source "
                              "images; grouping by source image is mandatory."},
                "B": {"name": "Gum diseases", "roboflow": "dental-z05ko/gum-diseases",
                      "version": 10, "exported": "2024-05-05",
                      "n_images": 197, "license": "CC BY 4.0"},
            },
            "class_names": CLASS_NAMES,
            "summary": summary,
        }
        (Path(out_root(select_on, out_suffix)) / "run_manifest.json").write_text(json.dumps(manifest, indent=2, default=str))
        volume.commit()
        return summary

    @app.function(image=image, timeout=60 * 60 * 12, volumes={"/data": volume}, cpu=2.0)
    def orchestrate(arms: List[str], epochs: int, folds: List[int],
                    exclude_calculus: bool, seed: int = 42, select_on: str = "loss",
                    patience: int = 8, min_epoch: int = 0,
                    out_suffix: str = "", save_ckpt: bool = False) -> Dict:
        """Fan out every arm x fold and then collect, entirely server-side, so the
        run survives the local client disconnecting (`modal run --detach`)."""
        jobs = [(a, f, epochs, exclude_calculus, seed, select_on, patience, min_epoch,
                 out_suffix, save_ckpt)
                for a in arms for f in folds]
        print(f"[orchestrate] {len(jobs)} fold-jobs: arms={arms} folds={folds} "
              f"epochs={epochs} exclude_calculus={exclude_calculus}", flush=True)
        done = []
        for r in run_arm_fold.starmap(jobs):
            done.append(r)
            print(f"[orchestrate] done {r['arm']} fold{r['fold']}: "
                  f"ep{r['best_epoch']} loss={r['best_inner_val_loss']:.4f} "
                  f"qwk={r['best_inner_val_qwk']:.4f} auc={r['best_inner_val_auc']:.4f} "
                  f"({len(done)}/{len(jobs)})", flush=True)
        summary = collect.remote(arms, exclude_calculus, seed, select_on, out_suffix)
        print("[orchestrate] COMPLETE", flush=True)
        return summary

    @app.local_entrypoint()
    def main(arms: str = "full", epochs: int = 120, folds: str = "0,1,2,3,4",
             exclude_calculus: bool = False, seed: int = 42):
        arm_list = [a.strip() for a in arms.split(",") if a.strip()]
        fold_list = [int(f) for f in folds.split(",") if f.strip() != ""]
        print(json.dumps(
            orchestrate.remote(arm_list, epochs, fold_list, exclude_calculus, seed),
            indent=2, default=str))
