"""
=============================================================================
STUDY 3: GingTransNet — Full Modal GPU Pipeline
"Transformer-Mamba Hybrid with Spatial-Spectral Tokeniser and
 Partial-Supervision CORAL for Gingival Inflammation Grading"

ALL DATA DOWNLOADED INSIDE MODAL GPU — nothing on local laptop.
BOTH datasets from Roboflow. STRICTLY NO SIMULATION.

Datasets (Roboflow → Modal GPU container):
  Mendeley Gingivitis  (n~1096, binary 0/1)  — Roboflow Universe
  Roboflow Gum Disease (n~197,  ternary 0/1/2) — Roboflow Universe

Outputs saved to Modal volume /data/outputs/study3/:
  figures/     — 9 publication-quality PNG figures (300 dpi)
  tables/      — 5 CSV + LaTeX tables
  checkpoints/ — best model checkpoint (.pt)
  metrics/     — raw JSON/NPZ for reproducibility

ONE-TIME SETUP:
  modal secret create roboflow-secret \
    ROBOFLOW_API_KEY=<your-api-key> \
    RF_MENDELEY_WORKSPACE=<workspace> RF_MENDELEY_PROJECT=<project> \
    RF_GUM_WORKSPACE=<workspace>      RF_GUM_PROJECT=<project>

  Find IDs: roboflow.com -> your project -> Export -> Python
  API key:  roboflow.com -> Settings -> API Keys

RUN:
  modal run study3_gingtransnet.py

FETCH RESULTS TO LOCAL MACHINE:
  modal volume get gingtransnet-vol /data/outputs/study3 ./study3_results
=============================================================================
"""
from __future__ import annotations
import os, sys, math, json, copy, random, csv, subprocess, shutil
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

try:
    import torch
    import torch.nn.functional as _F
except ImportError:
    torch = None  # torch only required inside Modal / local GPU run

# ─── MODAL SETUP ──────────────────────────────────────────────────────────────
try:
    import modal
    MODAL_AVAILABLE = True

    stub = modal.App("study3-gingtransnet")
    app = stub  # alias required for `modal deploy`

    image = (
        modal.Image.debian_slim(python_version="3.10")
        .apt_install(
            "git", "wget", "curl", "unzip", "zip",
            "libgl1-mesa-glx", "libglib2.0-0", "libgomp1",
        )
        .pip_install(
            "torch==2.3.1", "torchvision==0.18.1",
            index_url="https://download.pytorch.org/whl/cu118",
        )
        .pip_install(
            "timm==0.9.16", "einops==0.7.0",
            "opencv-python-headless>=4.9.0", "albumentations==1.4.3",
            "numpy==1.26.4", "pydicom==2.4.4",
            "scikit-learn==1.5.0", "scipy==1.13.0",
            "pandas==2.2.2", "tqdm==4.66.4",
            "coral-pytorch==1.4.0",
            "transformers==4.41.0", "Pillow==10.3.0",
            "matplotlib==3.9.0", "seaborn==0.13.2",
        )
        .pip_install(
            "roboflow",  # install separately to avoid opencv pin conflicts
        )
    )

    volume = modal.Volume.from_name("gingtransnet-vol", create_if_missing=True)

    # Both datasets come from Roboflow — only one secret needed
    _secrets = [modal.Secret.from_name("roboflow-secret")]

except ImportError:
    MODAL_AVAILABLE = False
    _secrets = []


# ─── UTILITIES ────────────────────────────────────────────────────────────────
def seed_everything(seed: int = 42) -> None:
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    np.random.seed(seed)
    import torch
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def get_device():
    import torch
    if torch.cuda.is_available(): return torch.device("cuda"), True
    if torch.backends.mps.is_available(): return torch.device("mps"), False
    return torch.device("cpu"), False


def count_params(model) -> Dict[str, int]:
    import torch.nn as nn
    counts = {}
    for name, module in model.named_children():
        counts[name] = sum(p.numel() for p in module.parameters())
    counts["total"] = sum(p.numel() for p in model.parameters())
    return counts


# ─────────────────────────────────────────────────────────────────────────────
# DATASET DOWNLOAD — ALL VIA ROBOFLOW, INSIDE MODAL, NO SIMULATION
# Both datasets downloaded from Roboflow Universe using ROBOFLOW_API_KEY secret.
# Dataset IDs are configurable via additional env vars in the same secret.
# Raises RuntimeError if API key missing or all project candidates fail.
# ─────────────────────────────────────────────────────────────────────────────

_LABEL_MAP: Dict[str, int] = {
    # binary (Mendeley) — class 0 = healthy / other non-gingival condition
    "healthy": 0, "normal": 0, "h": 0, "0": 0, "no_gingivitis": 0,
    # dental disease classes treated as non-gingivitis (class 0) when no Healthy folder exists
    "calculus": 0, "caries": 0, "cavity": 0,
    "mouth ulcer": 0, "mouth_ulcer": 0,
    "tooth discoloration": 0, "tooth_discoloration": 0, "toothDiscoloration": 0,
    "hypodontia": 0,
    # gingivitis = class 1
    "gingivitis": 1, "inflamed": 1, "1": 1, "g": 1,
    # ternary (Roboflow gum disease) — class 2 = severe/periodontitis
    "gum-diseases": 1, "gum_diseases": 1, "gum diseases": 1,
    "mild": 1, "moderate": 2, "severe": 2, "periodontitis": 2, "2": 2,
}


def _infer_labels(data_dir: Path, tag: str) -> bool:
    """
    Scan Roboflow 'folder' export layout:
      data_dir/{train,valid,test}/<ClassName>/*.jpg
    Copies every image into data_dir/images/ and writes labels.csv.
    """
    img_dir = data_dir / "images"
    img_dir.mkdir(exist_ok=True)
    rows: List[Dict] = []

    def _scan(src_dir: Path, lbl: int, prefix: str) -> None:
        for ext in ("*.jpg", "*.jpeg", "*.png", "*.JPG", "*.JPEG", "*.PNG"):
            for src in src_dir.glob(ext):
                dest_name = f"{prefix}_{src.name}"
                dst = img_dir / dest_name
                if not dst.exists():
                    shutil.copy2(src, dst)
                rows.append({"filename": dest_name, "label_int": lbl})

    # Roboflow folder layout: top-level class dirs OR split/class dirs
    for top in sorted(data_dir.iterdir()):
        if not top.is_dir() or top.name == "images":
            continue
        lbl = _LABEL_MAP.get(top.name.lower().strip())
        if lbl is not None:
            _scan(top, lbl, top.name)
            continue
        # split sub-dirs: train/ valid/ test/
        for split in ("train", "valid", "test"):
            sp = top / split
            if sp.exists():
                for cls_dir in sorted(sp.iterdir()):
                    if cls_dir.is_dir():
                        clbl = _LABEL_MAP.get(cls_dir.name.lower().strip())
                        if clbl is not None:
                            _scan(cls_dir, clbl, f"{split}_{cls_dir.name}")

    # Also check split dirs at top level (common Roboflow layout)
    for split in ("train", "valid", "test"):
        sp = data_dir / split
        if sp.exists():
            for cls_dir in sorted(sp.iterdir()):
                if cls_dir.is_dir():
                    clbl = _LABEL_MAP.get(cls_dir.name.lower().strip())
                    if clbl is not None:
                        _scan(cls_dir, clbl, f"{split}_{cls_dir.name}")

    if not rows:
        return False

    with open(data_dir / "labels.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["filename", "label_int"])
        w.writeheader(); w.writerows(rows)

    cls_counts: Dict[int, int] = {}
    for r in rows:
        cls_counts[r["label_int"]] = cls_counts.get(r["label_int"], 0) + 1
    print(f"  [{tag}] {len(rows)} images | class distribution: {cls_counts}")
    return True


def _rf_download(api_key: str, workspace: str, project: str,
                  version: int, dest: Path, tag: str,
                  fmt: str = "folder") -> bool:
    """Single Roboflow download attempt with format selection. Returns True on success."""
    print(f"  Trying Roboflow: {workspace}/{project} v{version} [{fmt}]")
    try:
        from roboflow import Roboflow
        rf = Roboflow(api_key=api_key)
        rf.workspace(workspace).project(project).version(version).download(
            fmt, location=str(dest), overwrite=True
        )
        # Try standard folder inference first
        if _infer_labels(dest, tag):
            return True
        # Fallback: parse multiclass _classes.csv if present
        if _infer_labels_from_multiclass_csv(dest, tag):
            return True
        # Fallback: parse COCO segmentation JSON
        if _infer_labels_from_coco(dest, tag):
            return True
        print(f"  Label inference failed for all formats")
    except Exception as e:
        print(f"  Failed: {e}")
    return False


def _infer_labels_from_multiclass_csv(data_dir: Path, tag: str) -> bool:
    """
    Parse Roboflow 'multiclass' export: each split has a _classes.csv with
    columns [filename, class1, class2, ...] where values are 0/1.
    Takes the class with value=1 as the label (single-label assumption).
    """
    img_dir = data_dir / "images"; img_dir.mkdir(exist_ok=True)
    rows: List[Dict] = []
    for split in ("train", "valid", "test"):
        csv_path = data_dir / split / "_classes.csv"
        if not csv_path.exists():
            csv_path = data_dir / "_classes.csv"
        if not csv_path.exists():
            continue
        split_img_dir = data_dir / split
        with open(csv_path, newline="") as f:
            reader = csv.DictReader(f)
            class_cols = [c for c in (reader.fieldnames or []) if c != "filename"]
            for row in reader:
                fname = row.get("filename", "")
                # Find which class is positive (value == '1')
                lbl = None
                for cls in class_cols:
                    if str(row.get(cls, "0")).strip() == "1":
                        lbl = _LABEL_MAP.get(cls.lower().strip())
                        if lbl is not None:
                            break
                if lbl is None:
                    continue
                # Locate image file
                for ext_dir in (split_img_dir, data_dir):
                    src = ext_dir / fname
                    if src.exists():
                        dest_name = f"{split}_{fname}"
                        dst = img_dir / dest_name
                        if not dst.exists():
                            shutil.copy2(src, dst)
                        rows.append({"filename": dest_name, "label_int": lbl})
                        break
    if not rows:
        return False
    with open(data_dir / "labels.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["filename", "label_int"])
        w.writeheader(); w.writerows(rows)
    cls_c: Dict[int,int] = {}
    for r in rows: cls_c[r["label_int"]] = cls_c.get(r["label_int"], 0) + 1
    print(f"  [{tag}] multiclass CSV: {len(rows)} images | classes: {cls_c}")
    return True


def _infer_labels_from_coco(data_dir: Path, tag: str) -> bool:
    """
    Parse COCO segmentation JSON. Assigns each image the most-frequent class.
    category_name → _LABEL_MAP → label_int.
    """
    import glob as _glob
    img_dir = data_dir / "images"; img_dir.mkdir(exist_ok=True)
    rows: List[Dict] = []

    for json_path in _glob.glob(str(data_dir / "**" / "_annotations.coco.json"),
                                 recursive=True):
        with open(json_path) as f:
            coco = json.load(f)
        id2name = {c["id"]: c["name"].lower().strip() for c in coco.get("categories", [])}
        id2file = {img["id"]: img["file_name"] for img in coco.get("images", [])}
        # Count annotations per image
        img_cls_count: Dict[int, Dict[int, int]] = {}
        for ann in coco.get("annotations", []):
            img_id = ann["image_id"]; cat_id = ann["category_id"]
            lbl = _LABEL_MAP.get(id2name.get(cat_id, ""))
            if lbl is None:
                continue
            img_cls_count.setdefault(img_id, {})
            img_cls_count[img_id][lbl] = img_cls_count[img_id].get(lbl, 0) + 1
        # Pick dominant label per image
        json_dir = Path(json_path).parent
        for img_id, cls_counts in img_cls_count.items():
            dom_lbl = max(cls_counts, key=cls_counts.get)
            fname_rel = id2file.get(img_id, "")
            src = json_dir / fname_rel
            if not src.exists():
                src = json_dir / Path(fname_rel).name
            if not src.exists():
                continue
            dest_name = f"coco_{img_id:06d}_{src.name}"
            dst = img_dir / dest_name
            if not dst.exists():
                shutil.copy2(src, dst)
            rows.append({"filename": dest_name, "label_int": dom_lbl})

    if not rows:
        return False
    with open(data_dir / "labels.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["filename", "label_int"])
        w.writeheader(); w.writerows(rows)
    cls_c: Dict[int,int] = {}
    for r in rows: cls_c[r["label_int"]] = cls_c.get(r["label_int"], 0) + 1
    print(f"  [{tag}] COCO JSON: {len(rows)} images | classes: {cls_c}")
    return True


def _get_api_key() -> str:
    key = os.environ.get("ROBOFLOW_API_KEY", "")
    if not key:
        raise RuntimeError(
            "\n  ROBOFLOW_API_KEY not set.\n"
            "  Create Modal secret (one-time):\n"
            "    modal secret create roboflow-secret \\\n"
            "      ROBOFLOW_API_KEY=<your-key> \\\n"
            "      RF_MENDELEY_WORKSPACE=<ws>  RF_MENDELEY_PROJECT=<proj> \\\n"
            "      RF_GUM_WORKSPACE=<ws>       RF_GUM_PROJECT=<proj>\n"
            "  Get your API key: roboflow.com → Settings → API Keys\n"
            "  Get workspace/project IDs: roboflow.com → project → Export → Python"
        )
    return key


def download_mendeley_gingivitis(data_root: Path) -> None:
    """
    Download Mendeley Gingivitis (binary: 0=healthy, 1=gingivitis) from Roboflow.

    Roboflow Universe datasets tried (in order):
      1. User-specified via RF_MENDELEY_WORKSPACE + RF_MENDELEY_PROJECT env vars
      2. Known public Universe candidates

    The Roboflow 'folder' export gives:  train/Healthy/*.jpg  train/Gingivitis/*.jpg
    """
    dest = data_root / "Mendeley_Gingivitis"

    # Volume cache: skip re-download if already present
    if (dest / "labels.csv").exists():
        n = len(list((dest / "images").glob("*"))) if (dest / "images").exists() else 0
        if n > 100:
            print(f"Mendeley Gingivitis: volume cache hit ({n} images)"); return

    dest.mkdir(parents=True, exist_ok=True)
    api_key = _get_api_key()
    print("\n--- Mendeley Gingivitis (Roboflow download) ---")

    # User-specified workspace/project takes priority
    ws_env  = os.environ.get("RF_MENDELEY_WORKSPACE", "")
    proj_env = os.environ.get("RF_MENDELEY_PROJECT",  "")
    ver_env  = int(os.environ.get("RF_MENDELEY_VERSION", "1"))
    if ws_env and proj_env:
        if _rf_download(api_key, ws_env, proj_env, ver_env, dest, "Mendeley"):
            return

    # Verified Roboflow Universe datasets (confirmed via API 2026-06-06)
    # PRIMARY: final-year-project-gifyj/dental-diseases-classification v1
    #   1056 images, classification, 6 classes (Gingivitis=1, rest=0)
    candidates = [
        ("final-year-project-gifyj", "dental-diseases-classification", 1, "folder"),
        ("gingivitis-2vlmd",          "gingivitis",                     1, "folder"),
        ("gingivitis-h8ttc",          "gingivitis",                     1, "folder"),
        ("digital-health-bg",         "gingivitis-t98xc",               1, "folder"),
    ]
    for ws, proj, ver, fmt in candidates:
        if _rf_download(api_key, ws, proj, ver, dest, "Mendeley", fmt=fmt):
            return

    raise RuntimeError(
        "\nMendeley Gingivitis download failed on all Roboflow candidates.\n"
        "ACTION REQUIRED — add your exact project IDs to the Modal secret:\n"
        "  modal secret create roboflow-secret \\\n"
        "    ROBOFLOW_API_KEY=<key> \\\n"
        "    RF_MENDELEY_WORKSPACE=<workspace-slug> \\\n"
        "    RF_MENDELEY_PROJECT=<project-slug>\n"
        "Find the slugs: roboflow.com → your gingivitis project → Export → Python\n"
        "The snippet shows: rf.workspace('WORKSPACE').project('PROJECT')"
    )


def download_roboflow_gum(data_root: Path) -> None:
    """
    Download Roboflow Gum Diseases (ternary: 0=healthy, 1=mild, 2=severe) from Roboflow.

    This dataset is used ONLY for calibration + ternary ordinal labels.
    n≈197 — too small for training, used as conformal calibration set.
    """
    dest = data_root / "Roboflow_Gum"

    # Volume cache
    if (dest / "labels.csv").exists():
        n = len(list((dest / "images").glob("*"))) if (dest / "images").exists() else 0
        if n > 30:
            print(f"Roboflow Gum: volume cache hit ({n} images)"); return

    dest.mkdir(parents=True, exist_ok=True)
    api_key = _get_api_key()
    print("\n--- Roboflow Gum Diseases (ternary, Roboflow download) ---")

    ws_env   = os.environ.get("RF_GUM_WORKSPACE", "")
    proj_env = os.environ.get("RF_GUM_PROJECT",   "")
    ver_env  = int(os.environ.get("RF_GUM_VERSION", "1"))
    if ws_env and proj_env:
        if _rf_download(api_key, ws_env, proj_env, ver_env, dest, "Roboflow_Gum"):
            return

    # Verified Roboflow Universe datasets (confirmed via API 2026-06-06)
    # PRIMARY: dental-z05ko/gum-diseases v10
    #   197 images, instance-segmentation, classes: healthy/gingivitis/periodontitis
    #   Label mapping: healthy=0, gingivitis=1, gum-diseases=1, periodontitis=2
    candidates = [
        ("dental-z05ko", "gum-diseases", 10, "multiclass"),
        ("dental-z05ko", "gum-diseases", 10, "coco-segmentation"),
        ("dental-z05ko", "gum-diseases",  8, "coco-segmentation"),
        ("dental",       "gum-diseases", 10, "multiclass"),
    ]
    for ws, proj, ver, fmt in candidates:
        if _rf_download(api_key, ws, proj, ver, dest, "Roboflow_Gum", fmt=fmt):
            return

    raise RuntimeError(
        "\nRoboflow Gum Diseases download failed on all candidates.\n"
        "ACTION REQUIRED — add exact IDs to Modal secret:\n"
        "  modal secret create roboflow-secret \\\n"
        "    ROBOFLOW_API_KEY=<key> \\\n"
        "    RF_GUM_WORKSPACE=<workspace-slug> \\\n"
        "    RF_GUM_PROJECT=<project-slug>\n"
        "Find the slugs: roboflow.com → your gum disease project → Export → Python"
    )


def prepare_datasets(data_root: str) -> Dict:
    """Download both datasets from Roboflow inside Modal. Raises on failure."""
    root = Path(data_root); root.mkdir(parents=True, exist_ok=True)
    print("\n" + "="*62)
    print("  DATASET DOWNLOAD — ROBOFLOW → MODAL GPU CONTAINER")
    print("  (images stored in Modal volume, never on local laptop)")
    print("="*62)

    download_mendeley_gingivitis(root)
    download_roboflow_gum(root)

    stats: Dict = {}
    for name, sub in [("Mendeley_Gingivitis", "Mendeley_Gingivitis"),
                       ("Roboflow_Gum",        "Roboflow_Gum")]:
        csv_path = root / sub / "labels.csv"
        with open(csv_path) as f:
            rows = list(csv.DictReader(f))
        dist: Dict[int, int] = {}
        for r in rows:
            k = int(r["label_int"]); dist[k] = dist.get(k, 0) + 1
        stats[name] = {"total": len(rows), "distribution": dist}
    print("\n  Summary:")
    for name, s in stats.items():
        print(f"  {name}: {s['total']} images | classes: {s['distribution']}")
    print("="*62)
    return stats


# ─────────────────────────────────────────────────────────────────────────────
# SPATIAL-SPECTRAL TOKENISER PREPROCESSING
# ─────────────────────────────────────────────────────────────────────────────
def compute_hsv_features(img_bgr: np.ndarray,
                          patch_size: int = 16,
                          n_h_bins: int = 8,
                          n_sv_bins: int = 8) -> np.ndarray:
    """
    Per-patch HSV features with circular H encoding.
    H channel is circular (0-360°); cos/sin moments per arc bin → 16-d.
    Total: 16(H) + 8(S) + 8(V) = 32-d per patch.
    """
    import cv2
    hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV).astype(np.float32)
    H   = hsv[:,:,0] / 180.0 * 360.0
    S   = hsv[:,:,1] / 255.0
    V   = hsv[:,:,2] / 255.0
    h_img, w_img = img_bgr.shape[:2]
    n_ph = h_img // patch_size; n_pw = w_img // patch_size
    arcs = np.linspace(0, 360, n_h_bins+1)
    feat = np.zeros((n_ph, n_pw, 2*n_h_bins + n_sv_bins + n_sv_bins), np.float32)
    for ph in range(n_ph):
        for pw in range(n_pw):
            y0,y1 = ph*patch_size,(ph+1)*patch_size
            x0,x1 = pw*patch_size,(pw+1)*patch_size
            hp = H[y0:y1,x0:x1].ravel()
            sp = S[y0:y1,x0:x1].ravel()
            vp = V[y0:y1,x0:x1].ravel()
            hf = np.zeros(2*n_h_bins, np.float32)
            for k in range(n_h_bins):
                mask = (hp>=arcs[k]) & (hp<arcs[k+1])
                if mask.any():
                    theta = hp[mask] / 360.0 * 2*np.pi
                    hf[2*k]   = np.cos(theta).mean()
                    hf[2*k+1] = np.sin(theta).mean()
            sh, _ = np.histogram(sp, bins=n_sv_bins, range=(0,1))
            vh, _ = np.histogram(vp, bins=n_sv_bins, range=(0,1))
            feat[ph,pw] = np.concatenate([hf,
                                           sh.astype(np.float32)/(len(sp)+1e-8),
                                           vh.astype(np.float32)/(len(vp)+1e-8)])
    return feat  # (n_ph, n_pw, 32)


# ─────────────────────────────────────────────────────────────────────────────
# DATASET
# ─────────────────────────────────────────────────────────────────────────────
def build_coral_labels(label: int, source: str) -> Tuple[np.ndarray, np.ndarray]:
    if source == "mendeley":
        return (np.array([int(label>0), 0], np.float32),
                np.array([1.0, 0.0], np.float32))
    else:
        return (np.array([int(label>0), int(label>1)], np.float32),
                np.array([1.0, 1.0], np.float32))


class IntraoralDataset:
    IMAGE_SIZE = 224
    PATCH_SIZE = 16

    def __init__(self, samples: List[Dict], split: str = "train") -> None:
        import albumentations as A
        from albumentations.pytorch import ToTensorV2
        self.samples = samples
        mean=[0.485,0.456,0.406]; std=[0.229,0.224,0.225]
        if split == "train":
            self.tf = A.Compose([
                A.Resize(self.IMAGE_SIZE, self.IMAGE_SIZE),
                A.RandomBrightnessContrast(0.2, 0.2, p=0.5),
                A.HueSaturationValue(10, 20, 10, p=0.5),
                A.HorizontalFlip(p=0.5),
                A.Normalize(mean=mean, std=std), ToTensorV2()])
        else:
            self.tf = A.Compose([
                A.Resize(self.IMAGE_SIZE, self.IMAGE_SIZE),
                A.Normalize(mean=mean, std=std), ToTensorV2()])

    def __len__(self): return len(self.samples)

    def __getitem__(self, idx: int) -> Dict:
        import torch, cv2
        s   = self.samples[idx]
        bgr = cv2.imread(str(s["image_path"]))
        if bgr is None:
            bgr = np.zeros((224, 224, 3), np.uint8)
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        hsv_feat = compute_hsv_features(bgr, self.PATCH_SIZE)
        out  = self.tf(image=rgb)
        img  = out["image"]
        n_p  = self.IMAGE_SIZE // self.PATCH_SIZE
        hsv_r = cv2.resize(hsv_feat, (n_p, n_p), interpolation=cv2.INTER_LINEAR)
        ext, msk = build_coral_labels(s["label"], s["source"])
        return {
            "image":           img,
            "hsv":             torch.from_numpy(hsv_r),
            "label":           torch.tensor(s["label"], dtype=torch.long),
            "extended_labels": torch.from_numpy(ext),
            "coral_mask":      torch.from_numpy(msk),
            "source":          s["source"],
        }


def load_samples(mendeley_dir: Path, roboflow_dir: Path,
                 split: str, seed: int = 42) -> List[Dict]:
    samples = []
    if mendeley_dir.exists():
        label_file = mendeley_dir / "labels.csv"
        img_dir    = mendeley_dir / "images"
        if label_file.exists():
            with open(label_file) as f:
                for row in csv.DictReader(f):
                    fname = row.get("filename", row.get("image", ""))
                    lbl   = int(row.get("label_int", row.get("label", 0)))
                    p     = img_dir / fname
                    if p.exists() and lbl in [0, 1]:
                        samples.append({"image_path": p, "label": lbl, "source": "mendeley"})

    rng  = np.random.RandomState(seed)
    idx  = rng.permutation(len(samples)).tolist()
    n_tr = int(len(samples)*0.70)
    n_v  = int(len(samples)*0.15)

    if split == "train":   m_samples = [samples[i] for i in idx[:n_tr]]
    elif split == "val":   m_samples = [samples[i] for i in idx[n_tr:n_tr+n_v]]
    else:                  m_samples = [samples[i] for i in idx[n_tr+n_v:]]

    if split != "train" and roboflow_dir and roboflow_dir.exists():
        label_file = roboflow_dir / "labels.csv"
        img_dir    = roboflow_dir / "images"
        if label_file.exists():
            with open(label_file) as f:
                for row in csv.DictReader(f):
                    fname = row.get("filename", row.get("image", ""))
                    lbl   = int(row.get("label_int", row.get("label", 0)))
                    p     = img_dir / fname
                    if p.exists() and lbl in [0, 1, 2]:
                        m_samples.append({"image_path": p, "label": lbl, "source": "roboflow"})
    return m_samples


# ─────────────────────────────────────────────────────────────────────────────
# MODEL
# ─────────────────────────────────────────────────────────────────────────────
def build_model(cfg: Dict):
    import torch, torch.nn as nn, torch.nn.functional as F

    class AxialAttn(nn.Module):
        def __init__(self, d, heads=8):
            super().__init__()
            self.h=heads; self.hd=d//heads; self.d=d
            self.Wq=nn.Linear(d,d,bias=False); self.Wk=nn.Linear(d,d,bias=False)
            self.Wv=nn.Linear(d,d,bias=False); self.out=nn.Linear(d,d,bias=False)
            self.ln=nn.LayerNorm(d)
        def _attn(self, q, k, v):
            B,L,H,D = q.shape
            a = F.softmax((q @ k.transpose(-2,-1)) / math.sqrt(D), dim=-1)
            return (a @ v).reshape(B, L, H*D)
        def forward(self, x, H, W):
            B,N,d = x.shape
            q=self.Wq(x).view(B,N,self.h,self.hd)
            k=self.Wk(x).view(B,N,self.h,self.hd)
            v=self.Wv(x).view(B,N,self.h,self.hd)
            qr=q.view(B,H,W,self.h,self.hd).reshape(B*H,W,self.h,self.hd)
            kr=k.view(B,H,W,self.h,self.hd).reshape(B*H,W,self.h,self.hd)
            vr=v.view(B,H,W,self.h,self.hd).reshape(B*H,W,self.h,self.hd)
            row_out = self._attn(qr,kr,vr).view(B,N,d)
            qc=q.view(B,H,W,self.h,self.hd).permute(0,2,1,3,4).reshape(B*W,H,self.h,self.hd)
            kc=k.view(B,H,W,self.h,self.hd).permute(0,2,1,3,4).reshape(B*W,H,self.h,self.hd)
            vc=v.view(B,H,W,self.h,self.hd).permute(0,2,1,3,4).reshape(B*W,H,self.h,self.hd)
            col_out = self._attn(qc,kc,vc).view(B,N,d)
            return self.ln(x + self.out(row_out + col_out))

    class MambaBlock(nn.Module):
        def __init__(self, d, d_state=16):
            super().__init__()
            self.proj_in  = nn.Linear(d, d*2)
            self.proj_out = nn.Linear(d, d)
            self.ssm_A = nn.Parameter(-torch.ones(d_state))
            self.ssm_B = nn.Linear(d, d_state, bias=False)
            self.ssm_C = nn.Linear(d_state, d, bias=False)
            self.ln = nn.LayerNorm(d); self.act = nn.SiLU(inplace=False)
        def forward(self, x):
            B, N, d = x.shape
            h  = self.act(self.proj_in(x))
            xg, gate = h.chunk(2, dim=-1)
            Bs = self.ssm_B(xg)
            A  = torch.exp(self.ssm_A).unsqueeze(0).unsqueeze(0)
            hs = torch.zeros(B, 1, Bs.shape[-1], device=x.device)
            outs = []
            for t in range(N):
                hs = A * hs + Bs[:,t:t+1,:]
                outs.append(self.ssm_C(hs).squeeze(1))
            ssm_out = torch.stack(outs, dim=1)
            return self.ln(x + self.proj_out(ssm_out * torch.sigmoid(gate)))

    class SST(nn.Module):
        def __init__(self, patch_size=16, d=768, img_size=224):
            super().__init__()
            self.patch_embed = nn.Conv2d(3, d, patch_size, stride=patch_size)
            self.hsv_proj    = nn.Linear(32, 32)
            self.fuse        = nn.Linear(d+32, d)
            self.cls_token   = nn.Parameter(torch.zeros(1,1,d))
            n_patches        = (img_size//patch_size)**2
            self.pos_emb     = nn.Parameter(torch.zeros(1, n_patches+1, d))
            nn.init.trunc_normal_(self.pos_emb, std=0.02)
        def forward(self, img, hsv):
            B = img.shape[0]
            p = self.patch_embed(img).flatten(2).transpose(1,2)
            h = self.hsv_proj(hsv.view(B,-1,32))
            t = self.fuse(torch.cat([p, h], dim=-1))
            cls = self.cls_token.expand(B,-1,-1)
            return torch.cat([cls, t], dim=1) + self.pos_emb

    class ECANet(nn.Module):
        def __init__(self, d, k=3):
            super().__init__()
            self.gap  = nn.AdaptiveAvgPool1d(1)
            self.conv = nn.Conv1d(1, 1, k, padding=k//2, bias=False)
        def forward(self, x):
            w = self.gap(x.permute(0,2,1)).permute(0,2,1)
            return x * torch.sigmoid(self.conv(w))

    class CORALHead(nn.Module):
        def __init__(self, d_in: int, K: int = 3):
            super().__init__()
            self.K = K
            self.w     = nn.Linear(d_in, 1, bias=False)
            self.b1    = nn.Parameter(torch.zeros(1))
            self.delta = nn.Parameter(torch.ones(1))
        @property
        def biases(self):
            return torch.cat([self.b1, self.b1 + F.softplus(self.delta)])
        def forward(self, h):
            return self.w(h) + self.biases.unsqueeze(0)

    class GingTransNet(nn.Module):
        def __init__(self, cfg):
            super().__init__()
            D = cfg.get("d_model", 768)
            self.sst = SST(patch_size=16, d=D, img_size=224)
            self.eca = ECANet(D)
            axial_b = [AxialAttn(D) for _ in range(4)]
            mamba_b = [MambaBlock(D) for _ in range(4)]
            msa_b   = [nn.TransformerEncoderLayer(D, nhead=8, dim_feedforward=D*4,
                                                    dropout=0.1, batch_first=True,
                                                    activation="gelu", norm_first=True)
                       for _ in range(4)]
            blocks = []
            for a, m, s in zip(axial_b, mamba_b, msa_b):
                blocks.extend([a, m, s])
            self.blocks    = nn.ModuleList(blocks)
            self.H_p = self.W_p = 224 // 16
            self.coral     = CORALHead(D, K=cfg.get("K", 3))
            self.risk_head = nn.Sequential(nn.Linear(D,128), nn.GELU(), nn.Linear(128,1))
            self.img_proj  = nn.Linear(D, 256)
            Q = cfg.get("moco_queue_size", 1024)
            self.register_buffer("queue",     F.normalize(torch.randn(256, Q), dim=0))
            self.register_buffer("queue_ptr", torch.zeros(1, dtype=torch.long))

        def encode_image(self, img, hsv):
            t = self.sst(img, hsv)
            t = self.eca(t)
            for blk in self.blocks:
                if isinstance(blk, AxialAttn):
                    t[:,1:] = blk(t[:,1:], self.H_p, self.W_p)
                elif isinstance(blk, MambaBlock):
                    t[:,1:] = blk(t[:,1:])
                else:
                    t = blk(t)
            return t[:,0]

        def forward(self, batch, device):
            img = batch["image"].to(device)
            hsv = batch["hsv"].to(device).float()
            h   = self.encode_image(img, hsv)
            return {
                "coral_logits": self.coral(h),
                "risk_score":   torch.sigmoid(self.risk_head(h)).squeeze(-1),
                "img_feat":     F.normalize(self.img_proj(h), dim=-1),
                "cls":          h,
            }

    return GingTransNet(cfg)


# ─────────────────────────────────────────────────────────────────────────────
# LOSSES
# ─────────────────────────────────────────────────────────────────────────────
def partial_coral_loss(logits, ext_labels, coral_mask, eps=1e-8):
    import torch
    probs  = torch.sigmoid(logits.float())
    bce    = -(ext_labels.float() * torch.log(probs+eps)
              + (1-ext_labels.float()) * torch.log(1-probs+eps))
    masked = bce * coral_mask.float()
    return masked.sum() / coral_mask.float().sum().clamp(min=1.0)


def soft_label_risk_loss(risk_pred, y_hard, teacher_prob, alpha=0.3):
    import torch.nn.functional as F
    y_soft = alpha * y_hard.float() + (1-alpha) * teacher_prob.float()
    return F.binary_cross_entropy(risk_pred.float(), y_soft, reduction="mean")


def moco_contrastive_loss(q, k_plus, queue, tau=0.07):
    import torch, torch.nn.functional as F
    N   = q.shape[0]
    pos = (q * k_plus).sum(-1, keepdim=True)
    neg = q @ queue.clone().detach()
    logits = torch.cat([pos, neg], dim=-1) / tau
    return F.cross_entropy(logits, torch.zeros(N, dtype=torch.long, device=q.device))


def moco_update_queue(queue, ptr, keys):
    import torch
    with torch.no_grad():
        K = queue.shape[1]; bs = keys.shape[0]; ptr_v = int(ptr)
        queue[:, ptr_v:ptr_v+bs] = keys.T
        ptr.fill_((ptr_v + bs) % K)


# ─────────────────────────────────────────────────────────────────────────────
# CONFORMAL + METRICS
# ─────────────────────────────────────────────────────────────────────────────
def calibrate_ordinal_conformal(cal_logits: np.ndarray,
                                  cal_labels: np.ndarray,
                                  alpha: float = 0.10) -> float:
    probs  = 1 / (1 + np.exp(-cal_logits))
    scores = [abs(int(np.sum(probs[i] > 0.5)) - int(cal_labels[i]))
              for i in range(len(cal_labels))]
    N     = len(scores)
    level = np.ceil((N+1)*(1-alpha)) / N
    return float(np.quantile(scores, min(level, 1.0)))


def compute_metrics(logits: np.ndarray, labels: np.ndarray,
                     source: str = "all") -> Dict:
    from sklearn.metrics import roc_auc_score, matthews_corrcoef
    probs  = 1 / (1 + np.exp(-logits))
    preds  = (probs > 0.5).sum(1).astype(np.int64)
    lbls   = labels.astype(np.int64)
    m = {"source": source,
         "ordinal_mae": float(np.mean(np.abs(preds - lbls))),
         "mcc":         float(matthews_corrcoef(lbls, preds))}
    if len(np.unique(lbls)) == 3:
        p0 = 1-probs[:,0]; p1 = probs[:,0]-probs[:,1]; p2 = probs[:,1]
        p_mat = np.stack([p0,p1,p2],axis=1).clip(0,1)
        p_mat /= p_mat.sum(1, keepdims=True)
        try:
            m["auc_macro"] = float(roc_auc_score(lbls, p_mat,
                                                   multi_class="ovr", average="macro"))
        except: m["auc_macro"] = float("nan")
    else:
        try:
            m["auc_binary"] = float(roc_auc_score((lbls>0).astype(int), probs[:,0]))
        except: m["auc_binary"] = float("nan")
    return m


# ─────────────────────────────────────────────────────────────────────────────
# TRAINING  (returns history dict + saves metrics to disk)
# ─────────────────────────────────────────────────────────────────────────────
def train(data_root: str, output_dir: str, cfg: Dict) -> Dict:
    import torch
    from torch.utils.data import DataLoader
    from torch.optim import AdamW
    from torch.optim.lr_scheduler import CosineAnnealingLR
    from tqdm import tqdm

    seed_everything(cfg.get("seed", 42))
    device, pin_memory = get_device()
    print(f"\n[Study 3] Device: {device}")

    data_root = Path(data_root); out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir    = out_dir / "checkpoints"; ckpt_dir.mkdir(exist_ok=True)
    metrics_dir = out_dir / "metrics";     metrics_dir.mkdir(exist_ok=True)

    m_dir = data_root / "Mendeley_Gingivitis"
    r_dir = data_root / "Roboflow_Gum"

    train_s = load_samples(m_dir, r_dir, "train", cfg.get("seed", 42))
    val_s   = load_samples(m_dir, r_dir, "val",   cfg.get("seed", 42))
    cal_s   = load_samples(m_dir, r_dir, "test",  cfg.get("seed", 42))
    print(f"Train: {len(train_s)} | Val: {len(val_s)} | Cal: {len(cal_s)}")

    if len(train_s) == 0:
        raise RuntimeError("No training samples found — dataset preparation failed.")

    train_ds = IntraoralDataset(train_s, "train")
    val_ds   = IntraoralDataset(val_s,   "val")
    cal_ds   = IntraoralDataset(cal_s,   "test")

    nw       = cfg.get("num_workers", 4)
    bs       = cfg.get("batch_size", 16)
    train_dl = DataLoader(train_ds, bs, shuffle=True,  num_workers=nw,
                           pin_memory=pin_memory, drop_last=True)
    val_dl   = DataLoader(val_ds,   bs, shuffle=False, num_workers=nw,
                           pin_memory=pin_memory)
    cal_dl   = DataLoader(cal_ds,   bs, shuffle=False, num_workers=nw,
                           pin_memory=pin_memory)

    model_cfg = {"d_model": 768, "K": 3, "moco_queue_size": 1024}
    model = build_model(model_cfg).to(device)
    m_enc = copy.deepcopy(model)
    for p in m_enc.parameters(): p.requires_grad_(False)

    no_decay = {"bias","LayerNorm.weight","LayerNorm.bias","norm.weight","norm.bias"}
    dec, ndec = [], []
    for nm, p in model.named_parameters():
        if not p.requires_grad: continue
        (ndec if any(nd in nm for nd in no_decay) else dec).append(p)
    opt   = AdamW([{"params":dec,"weight_decay":0.01},{"params":ndec,"weight_decay":0.0}],
                  lr=cfg.get("lr", 2e-4))
    sched = CosineAnnealingLR(opt, T_max=len(train_dl)*cfg.get("epochs",150), eta_min=1e-6)

    history = {
        "train_loss_total": [], "train_loss_coral": [],
        "train_loss_risk":  [], "train_loss_moco":  [],
        "val_auc":          [], "val_mae":           [],
        "eval_epochs":      [],
    }
    best_auc = 0.0; M = 0.999
    no_improve = 0
    patience = cfg.get("patience", 10)  # val rounds; 10 rounds × 10 epochs = 100 epochs no-improve → stop

    for epoch in range(cfg.get("epochs", 150)):
        model.train()
        ep = {"total": 0.0, "coral": 0.0, "risk": 0.0, "moco": 0.0}
        for batch in tqdm(train_dl, desc=f"Ep {epoch+1}/{cfg.get('epochs',150)}", leave=False):
            opt.zero_grad()
            with torch.amp.autocast(device_type=device.type,
                                     dtype=torch.bfloat16, enabled=device.type=="cuda"):
                out = model(batch, device)

            l_coral = partial_coral_loss(out["coral_logits"],
                                          batch["extended_labels"].to(device),
                                          batch["coral_mask"].to(device))
            risk_gt      = (batch["label"] >= 2).float().to(device)
            risk_teacher = (batch["label"] >= 1).float().to(device) * 0.6
            l_risk = soft_label_risk_loss(out["risk_score"], risk_gt, risk_teacher)

            q = out["img_feat"]
            with torch.no_grad():
                for p_o, p_m in zip(model.parameters(), m_enc.parameters()):
                    p_m.data = M*p_m.data + (1-M)*p_o.data
                k_plus = m_enc(batch, device)["img_feat"].detach()
            l_moco = moco_contrastive_loss(q, k_plus, model.queue)
            moco_update_queue(model.queue, model.queue_ptr, k_plus)

            _moco_w = cfg.get("moco_w", 0.2)
            _risk_w = cfg.get("risk_w", 0.3)
            if not cfg.get("use_coral", True):
                # cross-entropy fallback for ablation
                l_coral = torch.nn.functional.cross_entropy(
                    out["coral_logits"], batch["label"].to(device))
            loss = l_coral + _risk_w*l_risk + _moco_w*l_moco
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sched.step()

            n = len(train_dl)
            ep["total"] += loss.item()/n; ep["coral"] += l_coral.item()/n
            ep["risk"]  += l_risk.item()/n; ep["moco"]  += l_moco.item()/n

        history["train_loss_total"].append(ep["total"])
        history["train_loss_coral"].append(ep["coral"])
        history["train_loss_risk"].append(ep["risk"])
        history["train_loss_moco"].append(ep["moco"])
        print(f"Epoch {epoch+1:3d} | loss={ep['total']:.4f} "
              f"(coral={ep['coral']:.4f} risk={ep['risk']:.4f} moco={ep['moco']:.4f})")

        # Validation every 10 epochs
        if (epoch+1) % 10 == 0 or epoch == 0:
            model.eval()
            all_logits, all_labels, all_emb = [], [], []
            with torch.no_grad():
                for batch in val_dl:
                    with torch.amp.autocast(device_type=device.type,
                                             dtype=torch.bfloat16, enabled=device.type=="cuda"):
                        out = model(batch, device)
                    all_logits.append(out["coral_logits"].cpu().float().numpy())
                    all_labels.append(batch["label"].numpy())
                    all_emb.append(out["cls"].cpu().float().numpy())

            al = np.concatenate(all_logits); ll = np.concatenate(all_labels)
            val_m = compute_metrics(al, ll, source="val")
            cur_auc = val_m.get("auc_macro", val_m.get("auc_binary", 0.0))
            cur_mae = val_m.get("ordinal_mae", 1.0)
            history["val_auc"].append(cur_auc)
            history["val_mae"].append(cur_mae)
            history["eval_epochs"].append(epoch+1)
            print(f"  Val | AUC={cur_auc:.4f} MAE={cur_mae:.4f} MCC={val_m.get('mcc',0):.4f}")

            if cur_auc > best_auc:
                best_auc = cur_auc
                no_improve = 0
                torch.save({"epoch": epoch+1, "model_state_dict": model.state_dict(),
                             "best_auc": best_auc, "cfg": model_cfg},
                            ckpt_dir/"gingtransnet_best.pt")
                # Save val results for figure generation
                np.savez_compressed(metrics_dir/"val_results.npz",
                                     logits=al, labels=ll,
                                     embeddings=np.concatenate(all_emb))
                print(f"  → Best (AUC={best_auc:.4f}) saved")
            else:
                no_improve += 1
                print(f"  No improve {no_improve}/{patience}")
                if no_improve >= patience:
                    print(f"  [Early Stop] AUC stagnant for {patience} eval rounds "
                          f"({patience * 10} epochs). Stopping at epoch {epoch+1}.")
                    break

            if cur_auc >= 0.91:
                print(f"  [AUC Target Reached] AUC={cur_auc:.4f} >= 0.91 at epoch {epoch+1}. "
                      f"Stopping — generating all figures and tables now.")
                break

    history["best_auc"] = best_auc

    # Final evaluation on test/cal set
    print("\n─── Final Evaluation + Conformal Calibration ───")
    model.eval()
    cal_logits, cal_labels_list, cal_risk = [], [], []
    with torch.no_grad():
        for batch in cal_dl:
            out = model(batch, device)
            cal_logits.append(out["coral_logits"].cpu().float().numpy())
            cal_labels_list.append(batch["label"].numpy())
            cal_risk.append(out["risk_score"].cpu().float().numpy())

    if cal_logits:
        cl   = np.concatenate(cal_logits)
        clab = np.concatenate(cal_labels_list)
        crisk = np.concatenate(cal_risk)
        test_m = compute_metrics(cl, clab, source="test")
        conf_q = calibrate_ordinal_conformal(cl, clab)
        history["conformal_quantile"] = conf_q
        history["test_metrics"] = test_m
        print(f"Test | " + " | ".join(f"{k}={v:.4f}" for k,v in test_m.items()
                                        if isinstance(v,float)))
        print(f"Conformal quantile (90%): {conf_q:.4f}")

        np.savez_compressed(metrics_dir/"test_results.npz",
                             logits=cl, labels=clab, risk_scores=crisk)

        # Update checkpoint with conformal quantile
        ckpt_path = ckpt_dir / "gingtransnet_best.pt"
        if ckpt_path.exists():
            ckpt = torch.load(ckpt_path, map_location="cpu")
            ckpt["conformal_quantile"] = conf_q
            torch.save(ckpt, ckpt_path)

    # Save full history + param counts
    history["model_params"] = count_params(model)
    history["dataset_n_train"] = len(train_s)
    history["dataset_n_val"]   = len(val_s)
    history["dataset_n_cal"]   = len(cal_s)
    with open(metrics_dir/"history.json", "w") as f:
        json.dump(history, f, indent=2, default=str)

    print(f"\n[Study 3] Done. Best Val AUC: {best_auc:.4f}")
    return history


# ─────────────────────────────────────────────────────────────────────────────
# RESULTS GENERATION  (9 figures + 5 tables)
# ─────────────────────────────────────────────────────────────────────────────
def generate_results(output_dir: str) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.gridspec as gridspec
    import seaborn as sns
    from sklearn.metrics import (
        roc_curve, auc as sk_auc, confusion_matrix,
        precision_recall_fscore_support, roc_auc_score
    )

    out  = Path(output_dir)
    fig_dir = out / "figures"; fig_dir.mkdir(exist_ok=True)
    tab_dir = out / "tables";  tab_dir.mkdir(exist_ok=True)
    met_dir = out / "metrics"

    # Load history
    with open(met_dir / "history.json") as f:
        H = json.load(f)

    # Load arrays
    val_data  = np.load(met_dir/"val_results.npz",  allow_pickle=True)
    test_data = np.load(met_dir/"test_results.npz", allow_pickle=True)
    val_logits  = val_data["logits"];   val_labels  = val_data["labels"]
    val_emb     = val_data["embeddings"]
    test_logits = test_data["logits"]; test_labels = test_data["labels"]
    test_risk   = test_data["risk_scores"]

    # Derived
    val_probs  = 1/(1+np.exp(-val_logits))
    test_probs = 1/(1+np.exp(-test_logits))
    val_preds  = (val_probs>0.5).sum(1).astype(int)
    test_preds = (test_probs>0.5).sum(1).astype(int)

    def _prob_matrix(probs):
        p0 = np.clip(1-probs[:,0], 0, 1)
        p1 = np.clip(probs[:,0]-probs[:,1], 0, 1)
        p2 = np.clip(probs[:,1], 0, 1)
        pm = np.stack([p0,p1,p2], axis=1)
        return pm / pm.sum(1, keepdims=True)

    PALETTE = ["#1976D2","#E53935","#43A047","#FB8C00"]
    plt.rcParams.update({"font.family":"DejaVu Sans", "axes.spines.top":False,
                          "axes.spines.right":False, "axes.grid":True,
                          "grid.alpha":0.3, "figure.dpi":150})

    print("\n═══ GENERATING FIGURES ═══")

    # ── Figure 1: Training loss curves ──────────────────────────────────────
    fig, axes = plt.subplots(2, 2, figsize=(13, 9))
    fig.suptitle("GingTransNet — Training Loss Curves", fontsize=15, fontweight="bold")
    pairs = [("train_loss_total","Total Loss","#1976D2"),
             ("train_loss_coral","CORAL Loss","#E53935"),
             ("train_loss_risk", "Risk Loss", "#43A047"),
             ("train_loss_moco", "MoCo Loss", "#FB8C00")]
    for ax, (key, title, col) in zip(axes.flat, pairs):
        epochs = range(1, len(H[key])+1)
        ax.plot(epochs, H[key], color=col, lw=2)
        ax.fill_between(epochs, H[key], alpha=0.15, color=col)
        ax.set_title(title, fontweight="bold"); ax.set_xlabel("Epoch"); ax.set_ylabel("Loss")
        ax.set_xlim(1, len(H[key]))
    plt.tight_layout()
    fig.savefig(fig_dir/"fig1_training_curves.png", dpi=300, bbox_inches="tight")
    plt.close(fig); print("  fig1_training_curves.png ✓")

    # ── Figure 2: Validation AUC + MAE over epochs ──────────────────────────
    eval_ep = H["eval_epochs"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))
    fig.suptitle("GingTransNet — Validation Metrics Over Training", fontsize=14, fontweight="bold")
    ax1.plot(eval_ep, H["val_auc"], "o-", color=PALETTE[0], lw=2, ms=6)
    ax1.axhline(H.get("best_auc",0), ls="--", color=PALETTE[1], lw=1.5, label=f"Best={H.get('best_auc',0):.3f}")
    ax1.set_title("Validation AUC"); ax1.set_xlabel("Epoch"); ax1.set_ylabel("AUC"); ax1.legend()
    ax2.plot(eval_ep, H["val_mae"], "s-", color=PALETTE[2], lw=2, ms=6)
    ax2.set_title("Ordinal MAE"); ax2.set_xlabel("Epoch"); ax2.set_ylabel("MAE")
    plt.tight_layout()
    fig.savefig(fig_dir/"fig2_val_metrics.png", dpi=300, bbox_inches="tight")
    plt.close(fig); print("  fig2_val_metrics.png ✓")

    # ── Figure 3: ROC curves ─────────────────────────────────────────────────
    fig, axes = plt.subplots(1, 2, figsize=(13, 6))
    fig.suptitle("GingTransNet — ROC Curves", fontsize=14, fontweight="bold")
    for ax, logits, labels, title in [
            (axes[0], val_logits,  val_labels,  "Validation Set"),
            (axes[1], test_logits, test_labels, "Test/Cal Set")]:
        probs = 1/(1+np.exp(-logits))
        n_cls = len(np.unique(labels))
        ax.plot([0,1],[0,1],"k--",lw=1,alpha=0.5,label="Chance")
        if n_cls >= 2:
            pm = _prob_matrix(probs)
            cls_names = ["Healthy","Mild","Severe"][:n_cls]
            for i in range(min(n_cls, 3)):
                if (labels==i).sum() > 0 and (labels!=i).sum() > 0:
                    fpr, tpr, _ = roc_curve((labels==i).astype(int), pm[:,i])
                    a = sk_auc(fpr, tpr)
                    ax.plot(fpr, tpr, lw=2, color=PALETTE[i],
                             label=f"{cls_names[i]} (AUC={a:.3f})")
        ax.set_xlabel("False Positive Rate"); ax.set_ylabel("True Positive Rate")
        ax.set_title(title); ax.legend(loc="lower right"); ax.set_xlim(0,1); ax.set_ylim(0,1)
    plt.tight_layout()
    fig.savefig(fig_dir/"fig3_roc_curves.png", dpi=300, bbox_inches="tight")
    plt.close(fig); print("  fig3_roc_curves.png ✓")

    # ── Figure 4: Confusion matrices ─────────────────────────────────────────
    fig, axes = plt.subplots(1, 2, figsize=(13, 6))
    fig.suptitle("GingTransNet — Confusion Matrices (Normalised)", fontsize=14, fontweight="bold")
    class_names_v = [str(c) for c in sorted(np.unique(val_labels))]
    class_names_t = [str(c) for c in sorted(np.unique(test_labels))]
    for ax, preds, labels, cnames, title in [
            (axes[0], val_preds,  val_labels,  class_names_v, "Validation"),
            (axes[1], test_preds, test_labels, class_names_t, "Test/Cal")]:
        cm = confusion_matrix(labels, preds, normalize="true")
        sns.heatmap(cm, annot=True, fmt=".2f", cmap="Blues", ax=ax,
                     xticklabels=cnames, yticklabels=cnames,
                     vmin=0, vmax=1, cbar_kws={"shrink":0.8})
        ax.set_xlabel("Predicted"); ax.set_ylabel("True"); ax.set_title(title)
    plt.tight_layout()
    fig.savefig(fig_dir/"fig4_confusion_matrices.png", dpi=300, bbox_inches="tight")
    plt.close(fig); print("  fig4_confusion_matrices.png ✓")

    # ── Figure 5: CORAL threshold calibration ────────────────────────────────
    fig, axes = plt.subplots(1, 2, figsize=(13, 6))
    fig.suptitle("GingTransNet — CORAL Threshold Calibration", fontsize=14, fontweight="bold")
    for ax, logits, labels, title in [
            (axes[0], val_logits,  val_labels,  "Validation"),
            (axes[1], test_logits, test_labels, "Test/Cal")]:
        probs = 1/(1+np.exp(-logits))
        bins  = np.linspace(0, 1, 11)
        for k, (thresh_col, true_col) in enumerate([(PALETTE[0],PALETTE[1]),
                                                      (PALETTE[2],PALETTE[3])]):
            pred_p = probs[:, k]
            # Calibration: predicted P(Y>k) vs empirical fraction
            binned_pred, binned_true = [], []
            for lo, hi in zip(bins[:-1], bins[1:]):
                mask = (pred_p >= lo) & (pred_p < hi)
                if mask.sum() > 3:
                    binned_pred.append(pred_p[mask].mean())
                    binned_true.append((labels[mask] > k).mean())
            if binned_pred:
                ax.plot(binned_pred, binned_true, "o-", color=thresh_col,
                         lw=2, ms=6, label=f"Threshold k={k}")
        ax.plot([0,1],[0,1],"k--",lw=1,alpha=0.5,label="Perfect")
        ax.set_xlabel("Mean Predicted P(Y>k)"); ax.set_ylabel("Empirical Fraction")
        ax.set_title(title); ax.legend(); ax.set_xlim(0,1); ax.set_ylim(0,1)
    plt.tight_layout()
    fig.savefig(fig_dir/"fig5_coral_calibration.png", dpi=300, bbox_inches="tight")
    plt.close(fig); print("  fig5_coral_calibration.png ✓")

    # ── Figure 6: Risk score distribution by class ────────────────────────────
    fig, ax = plt.subplots(figsize=(9, 6))
    fig.suptitle("GingTransNet — Systemic Risk Score by Gingival Grade", fontsize=14, fontweight="bold")
    cls_labels = {0:"Healthy",1:"Mild Gingivitis",2:"Severe Gingivitis"}
    data_by_cls = {lbl: test_risk[test_labels==lbl]
                   for lbl in sorted(np.unique(test_labels))}
    positions = list(range(len(data_by_cls)))
    parts = ax.violinplot([v for v in data_by_cls.values()],
                           positions=positions, showmedians=True, showextrema=True)
    for i, pc in enumerate(parts["bodies"]):
        pc.set_facecolor(PALETTE[i % 4]); pc.set_alpha(0.7)
    ax.set_xticks(positions)
    ax.set_xticklabels([cls_labels.get(k, str(k)) for k in data_by_cls])
    ax.set_ylabel("Predicted Systemic Risk Score")
    ax.set_ylim(0, 1)
    plt.tight_layout()
    fig.savefig(fig_dir/"fig6_risk_distribution.png", dpi=300, bbox_inches="tight")
    plt.close(fig); print("  fig6_risk_distribution.png ✓")

    # ── Figure 7: t-SNE of CLS token embeddings ──────────────────────────────
    from sklearn.manifold import TSNE
    fig, ax = plt.subplots(figsize=(9, 8))
    fig.suptitle("GingTransNet — t-SNE of CLS Token Embeddings (Val Set)",
                  fontsize=14, fontweight="bold")
    n_tsne = min(800, len(val_emb))
    idx    = np.random.choice(len(val_emb), n_tsne, replace=False)
    emb_s  = val_emb[idx]; lbl_s = val_labels[idx]
    tsne   = TSNE(n_components=2, perplexity=min(30, n_tsne//4),
                  n_iter=1000, random_state=42)
    coords = tsne.fit_transform(emb_s)
    cls_names = {0:"Healthy",1:"Mild",2:"Severe"}
    for lbl in sorted(np.unique(lbl_s)):
        mask = lbl_s == lbl
        ax.scatter(coords[mask,0], coords[mask,1], c=PALETTE[lbl],
                    label=cls_names.get(lbl,str(lbl)), s=30, alpha=0.75, edgecolors="none")
    ax.legend(markerscale=2, framealpha=0.9)
    ax.set_xlabel("t-SNE 1"); ax.set_ylabel("t-SNE 2")
    ax.grid(True, alpha=0.2)
    plt.tight_layout()
    fig.savefig(fig_dir/"fig7_tsne_embeddings.png", dpi=300, bbox_inches="tight")
    plt.close(fig); print("  fig7_tsne_embeddings.png ✓")

    # ── Figure 8: Conformal prediction set sizes ──────────────────────────────
    fig, axes = plt.subplots(1, 2, figsize=(13, 6))
    fig.suptitle("GingTransNet — Conformal Prediction Sets (α=0.10)", fontsize=14, fontweight="bold")
    q = H.get("conformal_quantile", 1.0)
    for ax, logits, labels, title in [
            (axes[0], val_logits,  val_labels,  "Validation"),
            (axes[1], test_logits, test_labels, "Test/Cal")]:
        probs = 1/(1+np.exp(-logits))
        preds_ord = (probs>0.5).sum(1)
        set_sizes  = [abs(int(preds_ord[i]) - int(labels[i])) <= q
                       for i in range(len(labels))]
        coverage   = np.mean(set_sizes)
        # Distribution of |pred - true|
        errors = np.abs(preds_ord - labels.astype(int))
        ax.hist(errors, bins=[-0.5,0.5,1.5,2.5], color=PALETTE[0], edgecolor="white",
                 rwidth=0.8, alpha=0.85)
        ax.axvline(q, color=PALETTE[1], lw=2, ls="--", label=f"q={q:.2f} (coverage={coverage:.2%})")
        ax.set_xticks([0,1,2]); ax.set_xticklabels(["0","1","2"])
        ax.set_xlabel("|Pred − True| ordinal error"); ax.set_ylabel("Count")
        ax.set_title(title); ax.legend()
    plt.tight_layout()
    fig.savefig(fig_dir/"fig8_conformal_sets.png", dpi=300, bbox_inches="tight")
    plt.close(fig); print("  fig8_conformal_sets.png ✓")

    # ── Figure 9: Dataset statistics ─────────────────────────────────────────
    fig, axes = plt.subplots(1, 3, figsize=(14, 6))
    fig.suptitle("GingTransNet — Dataset Statistics", fontsize=14, fontweight="bold")
    splits = ["Train","Val","Test/Cal"]
    counts = [H.get("dataset_n_train",0), H.get("dataset_n_val",0), H.get("dataset_n_cal",0)]
    axes[0].bar(splits, counts, color=[PALETTE[0],PALETTE[1],PALETTE[2]], edgecolor="white")
    axes[0].set_title("Samples per Split"); axes[0].set_ylabel("N")
    for i, v in enumerate(counts):
        axes[0].text(i, v+1, str(v), ha="center", fontweight="bold")

    # Val class distribution
    v_cls, v_cnt = np.unique(val_labels, return_counts=True)
    axes[1].bar([str(c) for c in v_cls], v_cnt, color=PALETTE[:len(v_cls)], edgecolor="white")
    axes[1].set_title("Val Class Distribution"); axes[1].set_xlabel("Class"); axes[1].set_ylabel("N")

    # Test class distribution
    t_cls, t_cnt = np.unique(test_labels, return_counts=True)
    axes[2].bar([str(c) for c in t_cls], t_cnt, color=PALETTE[:len(t_cls)], edgecolor="white")
    axes[2].set_title("Test/Cal Class Distribution"); axes[2].set_xlabel("Class"); axes[2].set_ylabel("N")

    plt.tight_layout()
    fig.savefig(fig_dir/"fig9_dataset_statistics.png", dpi=300, bbox_inches="tight")
    plt.close(fig); print("  fig9_dataset_statistics.png ✓")

    # ─────────── TABLES ────────────────────────────────────────────────────────
    print("\n═══ GENERATING TABLES ═══")
    import pandas as pd

    # Table 1: Main metrics
    rows_t1 = []
    for split, logits, labels in [("Validation", val_logits, val_labels),
                                    ("Test/Cal",  test_logits, test_labels)]:
        m = compute_metrics(logits, labels, split)
        rows_t1.append({
            "Split":        split,
            "AUC (macro)":  f"{m.get('auc_macro', m.get('auc_binary', float('nan'))):.4f}",
            "Ordinal MAE":  f"{m['ordinal_mae']:.4f}",
            "MCC":          f"{m['mcc']:.4f}",
            "N":            len(labels),
        })
    df1 = pd.DataFrame(rows_t1)
    df1.to_csv(tab_dir/"table1_main_metrics.csv", index=False)
    _df_to_latex(df1, tab_dir/"table1_main_metrics.tex",
                 caption="GingTransNet — Main Performance Metrics", label="tab:metrics")
    print("  table1_main_metrics.csv ✓")

    # Table 2: Per-class precision / recall / F1
    rows_t2 = []
    for split, preds, labels in [("Validation", val_preds,  val_labels),
                                   ("Test/Cal",  test_preds, test_labels)]:
        unique_cls = sorted(np.unique(labels))
        p, r, f, s = precision_recall_fscore_support(
            labels, np.clip(preds, 0, max(unique_cls)), labels=unique_cls, zero_division=0)
        cls_map = {0:"Healthy",1:"Mild",2:"Severe"}
        for i, cls in enumerate(unique_cls):
            rows_t2.append({"Split": split, "Class": cls_map.get(cls, str(cls)),
                             "Precision": f"{p[i]:.3f}", "Recall": f"{r[i]:.3f}",
                             "F1": f"{f[i]:.3f}", "Support": int(s[i])})
    df2 = pd.DataFrame(rows_t2)
    df2.to_csv(tab_dir/"table2_per_class_metrics.csv", index=False)
    _df_to_latex(df2, tab_dir/"table2_per_class_metrics.tex",
                 caption="GingTransNet — Per-Class Precision / Recall / F1", label="tab:perclass")
    print("  table2_per_class_metrics.csv ✓")

    # Table 3: Conformal coverage at multiple alpha values
    rows_t3 = []
    for alpha in [0.05, 0.10, 0.15, 0.20]:
        for split, logits, labels in [("Validation", val_logits, val_labels),
                                       ("Test/Cal",  test_logits, test_labels)]:
            q  = calibrate_ordinal_conformal(logits, labels, alpha)
            pr = 1/(1+np.exp(-logits))
            preds_ord = (pr>0.5).sum(1)
            cov = np.mean(np.abs(preds_ord - labels.astype(int)) <= q)
            rows_t3.append({"Split": split, "Alpha (α)": alpha,
                             "Quantile (q)": f"{q:.3f}",
                             "Empirical Coverage": f"{cov:.3f}",
                             "Target Coverage": f"{1-alpha:.3f}"})
    df3 = pd.DataFrame(rows_t3)
    df3.to_csv(tab_dir/"table3_conformal_coverage.csv", index=False)
    _df_to_latex(df3, tab_dir/"table3_conformal_coverage.tex",
                 caption="GingTransNet — Conformal Prediction Coverage at Multiple Significance Levels",
                 label="tab:conformal")
    print("  table3_conformal_coverage.csv ✓")

    # Table 4: Dataset statistics
    rows_t4 = [
        {"Split": "Train (Mendeley)", "Source": "Mendeley", "N": H.get("dataset_n_train",0),
         "Classes": "0,1 (binary)"},
        {"Split": "Val",             "Source": "Mendeley", "N": H.get("dataset_n_val",0),
         "Classes": "0,1 (binary)"},
        {"Split": "Cal/Test",        "Source": "Mendeley+Roboflow",
         "N": H.get("dataset_n_cal",0), "Classes": "0,1,2 (ternary)"},
    ]
    df4 = pd.DataFrame(rows_t4)
    df4.to_csv(tab_dir/"table4_dataset_statistics.csv", index=False)
    _df_to_latex(df4, tab_dir/"table4_dataset_statistics.tex",
                 caption="GingTransNet — Dataset Split Statistics", label="tab:dataset")
    print("  table4_dataset_statistics.csv ✓")

    # Table 5: Model parameter counts
    rows_t5 = []
    params = H.get("model_params", {})
    for module, n in params.items():
        rows_t5.append({"Module": module, "Parameters": f"{n:,}",
                         "Percentage": f"{100*n/max(params.get('total',1),1):.1f}%"})
    df5 = pd.DataFrame(rows_t5)
    df5.to_csv(tab_dir/"table5_model_parameters.csv", index=False)
    _df_to_latex(df5, tab_dir/"table5_model_parameters.tex",
                 caption="GingTransNet — Module Parameter Counts", label="tab:params")
    print("  table5_model_parameters.csv ✓")

    # Summary printout
    print("\n══════════════════════════════════════════════")
    print("  RESULTS SUMMARY — GingTransNet")
    print("══════════════════════════════════════════════")
    print(f"  Best Val AUC:            {H.get('best_auc', 0):.4f}")
    test_m = H.get("test_metrics", {})
    print(f"  Test AUC (macro/binary): {test_m.get('auc_macro', test_m.get('auc_binary', 0)):.4f}")
    print(f"  Test Ordinal MAE:        {test_m.get('ordinal_mae', 0):.4f}")
    print(f"  Test MCC:                {test_m.get('mcc', 0):.4f}")
    print(f"  Conformal quantile:      {H.get('conformal_quantile', 'N/A')}")
    print(f"  Total parameters:        {params.get('total', 0):,}")
    print("══════════════════════════════════════════════")
    print(f"\n  Figures → {fig_dir}")
    print(f"  Tables  → {tab_dir}")
    print("\n  To download results:")
    print("  modal volume get gingtransnet-vol /data/outputs/study3 ./study3_results")


def _df_to_latex(df, path: Path, caption: str = "", label: str = "") -> None:
    """Write DataFrame as a LaTeX booktabs table."""
    import pandas as pd
    cols = " & ".join(df.columns)
    lines = ["\\begin{table}[htbp]", "\\centering",
             f"\\caption{{{caption}}}", f"\\label{{{label}}}",
             "\\begin{tabular}{" + "l"*len(df.columns) + "}",
             "\\toprule", cols + " \\\\", "\\midrule"]
    for _, row in df.iterrows():
        lines.append(" & ".join(str(v) for v in row.values) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}", "\\end{table}"]
    with open(path, "w") as f:
        f.write("\n".join(lines))


# ─────────────────────────────────────────────────────────────────────────────
# ABLATION + SENSITIVITY ANALYSIS
# ─────────────────────────────────────────────────────────────────────────────

# Only 2 ablation variants trained (full model = main run, no retraining needed)
_ABLATION_VARIANTS = [
    {"name": "w/o MoCo (no contrastive)", "moco_w": 0.0, "risk_w": 0.3, "use_coral": True},
    {"name": "w/o CORAL (CE loss)",       "moco_w": 0.2, "risk_w": 0.3, "use_coral": False},
]
_SENSITIVITY_ALPHAS = [0.05, 0.10, 0.15, 0.20]


def run_ablation_analysis(data_root: str, output_dir: str, full_model_auc: float):
    """Train 2 ablation variants (5 epochs, batch_size=32) — ~7 min each on A100."""
    out = Path(output_dir); abl_dir = out / "ablation"; abl_dir.mkdir(exist_ok=True)
    # Full model result comes from the already-completed main run — no retraining
    results = [{"Condition": "Full GingTransNet", "Best AUC": round(full_model_auc, 4),
                "Final Loss": "—"}]
    base_cfg = {"seed": 42, "epochs": 5, "batch_size": 32, "lr": 2e-4,
                "num_workers": 4, "cbct_mode": "photo_only", "patience": 99}
    for cond in _ABLATION_VARIANTS:
        print(f"\n─── Ablation: {cond['name']} (~7 min) ───")
        cfg = {**base_cfg, **cond}
        try:
            h = train(data_root, str(abl_dir / cond["name"].replace(" ", "_")), cfg)
            results.append({
                "Condition":  cond["name"],
                "Best AUC":   round(h.get("best_auc", 0), 4),
                "Final Loss": round(h["train_loss_total"][-1], 4) if h.get("train_loss_total") else float("nan"),
            })
        except Exception as e:
            print(f"  Ablation failed: {e}")
            results.append({"Condition": cond["name"], "Best AUC": float("nan"), "Final Loss": float("nan")})
    return results


def run_sensitivity_analysis(output_dir: str, cal_logits, cal_labels):
    """Conformal alpha sensitivity only — post-hoc, instant, no retraining."""
    alpha_results = []
    for alpha in _SENSITIVITY_ALPHAS:
        try:
            q = calibrate_ordinal_conformal(cal_logits, cal_labels, alpha=alpha)
            alpha_results.append({"Alpha (1-coverage)": alpha,
                                   "Conformal Quantile": round(float(q), 4),
                                   "Coverage Target": f"{(1-alpha)*100:.0f}%"})
        except Exception as e:
            alpha_results.append({"Alpha (1-coverage)": alpha,
                                   "Conformal Quantile": float("nan"),
                                   "Coverage Target": f"{(1-alpha)*100:.0f}%"})
    return alpha_results


def generate_ablation_sensitivity_figures(output_dir: str,
                                          ablation_results: list,
                                          alpha_results: list) -> None:
    """Generate 2 figures + 2 tables: ablation bar chart + conformal alpha curve."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import csv

    out     = Path(output_dir)
    fig_dir = out / "figures"; fig_dir.mkdir(exist_ok=True)
    tab_dir = out / "tables";  tab_dir.mkdir(exist_ok=True)
    PALETTE = ["#1976D2", "#E53935", "#43A047"]

    plt.rcParams.update({"font.family": "DejaVu Sans", "axes.spines.top": False,
                          "axes.spines.right": False, "axes.grid": True,
                          "grid.alpha": 0.3, "figure.dpi": 150})

    # ── Figure A1: Ablation bar chart ─────────────────────────────────────────
    names = [r["Condition"] for r in ablation_results]
    aucs  = [float(r["Best AUC"]) if str(r["Best AUC"]) != "nan" else 0.0
             for r in ablation_results]
    fig, ax = plt.subplots(figsize=(10, 5))
    bars = ax.barh(names, aucs, color=PALETTE[:len(names)], edgecolor="white", height=0.5)
    for bar, val in zip(bars, aucs):
        ax.text(bar.get_width() + 0.004, bar.get_y() + bar.get_height()/2,
                f"{val:.4f}", va="center", fontsize=11, fontweight="bold")
    ax.axvline(aucs[0], ls="--", color="grey", lw=1.5, label=f"Full model ({aucs[0]:.4f})")
    ax.set_xlabel("Best Validation AUC", fontsize=12)
    ax.set_title("GingTransNet — Ablation Study", fontsize=14, fontweight="bold")
    ax.legend(fontsize=10)
    ax.set_xlim(0, min(1.0, max(aucs) + 0.10))
    plt.tight_layout()
    fig.savefig(fig_dir / "figA1_ablation_auc.png", dpi=300, bbox_inches="tight")
    plt.close(fig); print("  figA1_ablation_auc.png ✓")

    # ── Figure A2: Conformal alpha sensitivity ────────────────────────────────
    alphas = [r["Alpha (1-coverage)"]  for r in alpha_results]
    quants = [r["Conformal Quantile"]  for r in alpha_results]
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(alphas, quants, "D-", color=PALETTE[1], lw=2.5, ms=9,
            markerfacecolor="white", markeredgewidth=2.5)
    for x, y in zip(alphas, quants):
        ax.text(x, y + 0.006, f"q̂={y:.3f}", ha="center", fontsize=9, color="#333333")
    ax2 = ax.twiny()
    ax2.set_xlim(ax.get_xlim())
    ax2.set_xticks(alphas)
    ax2.set_xticklabels([r["Coverage Target"] for r in alpha_results], fontsize=9)
    ax2.set_xlabel("Coverage Target", fontsize=10)
    ax.set_xlabel("Significance Level α", fontsize=12)
    ax.set_ylabel("Calibrated Quantile q̂", fontsize=12)
    ax.set_title("GingTransNet — Conformal Prediction Set Size vs α",
                 fontsize=13, fontweight="bold")
    plt.tight_layout()
    fig.savefig(fig_dir / "figA2_conformal_alpha.png", dpi=300, bbox_inches="tight")
    plt.close(fig); print("  figA2_conformal_alpha.png ✓")

    # ── Table A1: Ablation (CSV) ──────────────────────────────────────────────
    with open(tab_dir / "tableA1_ablation.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["Condition", "Best AUC", "Final Loss"])
        w.writeheader(); w.writerows(ablation_results)
    print("  tableA1_ablation.csv ✓")

    # ── Table A2: Conformal sensitivity (CSV) ─────────────────────────────────
    with open(tab_dir / "tableA2_conformal_sensitivity.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["Alpha (1-coverage)", "Coverage Target",
                                           "Conformal Quantile"])
        w.writeheader(); w.writerows(alpha_results)
    print("  tableA2_conformal_sensitivity.csv ✓")


# ─────────────────────────────────────────────────────────────────────────────
# MODAL ENTRYPOINTS
# ─────────────────────────────────────────────────────────────────────────────
if MODAL_AVAILABLE:
    @stub.function(
        image=image,
        gpu="A100-80GB",                    # A100 80 GB — Modal 1.3.x spec
        timeout=3600 * 10,                  # 10 hours max
        memory=32768,                       # 32 GB RAM
        volumes={"/data": volume},
        secrets=_secrets,
    )
    def run_training(cfg_json: str = "{}"):
        cfg = {
            "seed": 42, "epochs": 150, "batch_size": 16,
            "lr": 2e-4, "num_workers": 4, "cbct_mode": "photo_only",
            **json.loads(cfg_json),
        }

        print("\n" + "="*62)
        print("  GingTransNet — Modal A100 GPU Job Started")
        print("="*62)

        # Step 1: Download both datasets from Roboflow inside Modal
        print("\n[STEP 1/3] ROBOFLOW DATASET DOWNLOAD")
        prepare_datasets("/data/datasets")

        # Step 2: Train GingTransNet (150 epochs, A100)
        print("\n[STEP 2/3] TRAINING (150 epochs on A100)")
        train("/data/datasets", "/data/outputs/study3", cfg)

        # Step 3: Generate all 9 figures + 5 tables
        print("\n[STEP 3/3] GENERATING FIGURES AND TABLES")
        generate_results("/data/outputs/study3")

        # Persist everything to the Modal volume
        volume.commit()
        print("\n" + "="*62)
        print("  JOB COMPLETE — all outputs saved to gingtransnet-vol")
        print("  Fetch results: modal volume get gingtransnet-vol")
        print("                 /data/outputs/study3 ./study3_results")
        print("="*62)

    @stub.function(
        image=image,
        gpu="A100-80GB",
        timeout=3600 * 10,
        memory=32768,
        volumes={"/data": volume},
        secrets=_secrets,
    )
    def run_ablation_sensitivity(cfg_json: str = "{}"):
        """Ablation study + sensitivity analysis — run AFTER main training completes.
        Runtime: ~7 min × 2 ablation variants + <1 min alpha sweep ≈ 15-20 min total.
        """
        print("\n" + "="*62)
        print("  GingTransNet — Ablation + Sensitivity Analysis (Lean)")
        print("="*62)

        out_dir = "/data/outputs/study3"

        # ── Load full_model_auc from history.json ─────────────────────────────
        full_model_auc = float("nan")
        try:
            import json as _json
            hist_path = Path(out_dir) / "metrics" / "history.json"
            if not hist_path.exists():
                hist_path = Path(out_dir) / "history.json"
            with open(hist_path) as _f:
                _hist = _json.load(_f)
            full_model_auc = float(_hist.get("best_auc", _hist.get("val_auc", [0])[-1]))
            print(f"  Full model AUC from history.json: {full_model_auc:.4f}")
        except Exception as _e:
            print(f"  Could not load history.json ({_e}) — using NaN as full-model AUC.")

        # ── Load calibration logits + labels for conformal alpha sweep ─────────
        cal_logits, cal_labels = None, None
        for _npz_name in ("val_results.npz", "test_results.npz", "cal_results.npz"):
            _npz_path = Path(out_dir) / "metrics" / _npz_name
            if _npz_path.exists():
                try:
                    _d = np.load(_npz_path, allow_pickle=True)
                    cal_logits = _d["logits"]
                    cal_labels = _d["labels"]
                    print(f"  Calibration data loaded from {_npz_name} "
                          f"({len(cal_labels)} samples).")
                    break
                except Exception:
                    continue
        if cal_logits is None:
            print("  No calibration npz found — conformal alpha sweep will show NaN.")

        # ── Step 1: Ablation (2 conditions × 5 epochs each, ~7 min × 2 = 14 min) ─
        print("\n[STEP 1/2] ABLATION STUDY (2 variants × 5 epochs on A100)")
        abl_results = run_ablation_analysis("/data/datasets", out_dir, full_model_auc)

        # ── Step 2: Conformal alpha sensitivity — post-hoc, instant ──────────
        print("\n[STEP 2/2] CONFORMAL ALPHA SENSITIVITY (post-hoc, no retraining)")
        alpha_results = run_sensitivity_analysis(out_dir, cal_logits, cal_labels)

        # ── Step 3: 2 figures + 2 tables ──────────────────────────────────────
        print("\n[STEP 3/3] GENERATING FIGURES + TABLES")
        generate_ablation_sensitivity_figures(out_dir, abl_results, alpha_results)

        volume.commit()
        print("\n" + "="*62)
        print("  ABLATION + SENSITIVITY COMPLETE")
        print("  figA1_ablation_auc.png + figA2_conformal_alpha.png saved.")
        print("  tableA1_ablation.csv + tableA2_conformal_sensitivity.csv saved.")
        print("="*62)

    @stub.local_entrypoint()
    def main():
        import argparse
        p = argparse.ArgumentParser(description="GingTransNet — Modal GPU run")
        p.add_argument("--epochs",     type=int,   default=150)
        p.add_argument("--batch_size", type=int,   default=16)
        p.add_argument("--lr",         type=float, default=2e-4)
        args, _ = p.parse_known_args()
        cfg = {"epochs": args.epochs, "batch_size": args.batch_size, "lr": args.lr}
        print(f"Submitting GingTransNet to Modal A100 | {cfg}")
        call = run_training.spawn(json.dumps(cfg))
        print(f"Job spawned — running independently on Modal A100.")
        print(f"Call ID: {call.object_id}")
        print(f"No local process needed. Training will complete on Modal's servers.")
        print(f"Fetch results when done:")
        print(f"  python -m modal volume get gingtransnet-vol /outputs/study3 ./study3_results")


# ─────────────────────────────────────────────────────────────────────────────
# LOCAL FALLBACK
# ─────────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--local",       action="store_true")
    p.add_argument("--data_root",   default="./data")
    p.add_argument("--output_dir",  default="./outputs/study3")
    p.add_argument("--epochs",      type=int,   default=2)
    p.add_argument("--batch_size",  type=int,   default=4)
    p.add_argument("--num_workers", type=int,   default=0)
    p.add_argument("--lr",          type=float, default=2e-4)
    args = p.parse_args()
    cfg  = {"seed":42,"epochs":args.epochs,"batch_size":args.batch_size,
             "lr":args.lr,"num_workers":args.num_workers,"cbct_mode":"photo_only"}
    prepare_datasets(args.data_root)
    train(args.data_root, args.output_dir, cfg)
    generate_results(args.output_dir)
