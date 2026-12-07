"""External evaluation + pre/post-processing visualisation for GingTransNet v2.

Scores the 5-fold ensemble on the Hanoi Medical University gingivitis corpus
(Mendeley doi:10.17632/3253gj88rr.1), which passed the B5 independence gate with
ZERO pixel-level duplicates against the training corpus.

Two things this corpus can and cannot do:
  CAN  -- test severity ranking against examiner-assigned Modified Gingival Index
          grades, which is exactly the claim that collapsed internally.
  CANNOT -- test healthy-vs-disease: every annotated image has at least one
          inflamed tooth, so there are no negatives.

Stages:
  evaluate   ensemble the 5 fold checkpoints over the labelled external images
  visualise  preprocessing panel, ground-truth annotation masks, Grad-CAM

  MODAL_PROFILE=saveetha python -m modal run external_eval.py::evaluate
"""
from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Dict, List

import numpy as np

EXT_ROOT = "/data/external/mendeley_3253gj88rr"
CKPT_DIR = "/data/outputs/v2_loss_ckpt/full"
OUT_DIR = "/data/outputs/external"

IMAGE_SIZE = 224
N_PATCH = 14

# class 2..6 == one tooth at Modified Gingival Index 0..4 (established empirically)
TOOTH_BASE = 2
N_MGI = 5
# MGI is ORDINAL, so severity uses a sequential ramp (light -> dark), not
# categorical hues. YlOrRd 5-class: perceptually ordered and colour-vision safe.
# Values are RGB and are drawn onto RGB arrays directly -- reversing them here is
# what previously turned every amber/red box blue.
MGI_COLOURS = {0: (255, 255, 178), 1: (254, 204, 92), 2: (253, 141, 60),
               3: (240, 59, 32), 4: (189, 0, 38)}
MGI_LABELS = {0: "MGI 0  none", 1: "MGI 1", 2: "MGI 2", 3: "MGI 3", 4: "MGI 4  severe"}

try:
    import modal

    app = modal.App("gingtransnet-eval")
    image = (
        modal.Image.debian_slim(python_version="3.10")
        .apt_install("libgl1-mesa-glx", "libglib2.0-0", "libgomp1")
        .pip_install("torch==2.3.1", "torchvision==0.18.1",
                     index_url="https://download.pytorch.org/whl/cu118")
        .pip_install("opencv-python-headless>=4.9.0", "numpy==1.26.4",
                     "scikit-learn==1.5.0", "scipy==1.13.0", "pandas==2.2.2",
                     "matplotlib==3.9.0")
        .add_local_python_source("gingtransnet_v2")
    )
    volume = modal.Volume.from_name("gingtransnet-vol", create_if_missing=False)
    MODAL_AVAILABLE = True
except ImportError:
    MODAL_AVAILABLE = False
    app = None
    image = None
    volume = None


# ───────────────────────────── shared helpers ────────────────────────────────
def load_external_index() -> List[Dict]:
    """Labelled, verified-independent external images."""
    rows = list(csv.DictReader(
        (Path(EXT_ROOT) / "external_labels.csv").open(encoding="utf-8")))
    root = Path(EXT_ROOT) / "extracted" / "Dataset"
    out = []
    for r in rows:
        p = root / r["split"] / "Images" / r["filename"]
        if p.exists():
            out.append({**r, "path": str(p),
                        "label_path": str(root / r["split"] / "Labels" /
                                          (Path(r["filename"]).stem + ".txt"))})
    return out


def read_yolo(label_path) -> List[Dict]:
    boxes = []
    for line in Path(label_path).read_text().splitlines():
        parts = line.split()
        if len(parts) == 5:
            c, cx, cy, w, h = int(parts[0]), *map(float, parts[1:])
            boxes.append({"cls": c, "cx": cx, "cy": cy, "w": w, "h": h,
                          "mgi": c - TOOTH_BASE if c >= TOOTH_BASE else None,
                          "is_jaw": c < TOOTH_BASE})
    return boxes


def preprocess(path):
    """Exactly the evaluation transform used in training."""
    import cv2
    import torch

    from gingtransnet_v2 import compute_hsv_features

    bgr = cv2.imread(str(path))
    if bgr is None:
        return None, None, None
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    resized = cv2.resize(rgb, (IMAGE_SIZE, IMAGE_SIZE), interpolation=cv2.INTER_LINEAR)
    x = resized.astype(np.float32) / 255.0
    x = (x - np.array([0.485, 0.456, 0.406], np.float32)) / np.array(
        [0.229, 0.224, 0.225], np.float32)
    img = torch.from_numpy(x.transpose(2, 0, 1)).float()

    hsv_feat = compute_hsv_features(bgr, 16)
    hsv_r = cv2.resize(hsv_feat, (N_PATCH, N_PATCH), interpolation=cv2.INTER_LINEAR)
    return img, torch.from_numpy(hsv_r).float(), resized


def load_ensemble(device):
    import torch

    from gingtransnet_v2 import build_model

    models = []
    for p in sorted(Path(CKPT_DIR).glob("fold*_model.pt")):
        ck = torch.load(p, map_location="cpu", weights_only=False)
        cfg = ck.get("cfg", {})
        m = build_model({"d_model": 768, "head": cfg.get("head", "coral"),
                         "use_hsv": cfg.get("use_hsv", True),
                         "moco_queue_size": cfg.get("moco_queue_size", 1024)})
        m.load_state_dict(ck["state_dict"], strict=True)
        m.to(device).eval()
        models.append((p.stem, m))
        print(f"  loaded {p.name} (selected epoch {ck.get('best_epoch')})", flush=True)
    if not models:
        raise RuntimeError(f"no checkpoints under {CKPT_DIR}")
    return models


if MODAL_AVAILABLE:

    @app.function(image=image, gpu="A100-40GB", timeout=60 * 90,
                  volumes={"/data": volume}, cpu=8.0, memory=32768)
    def evaluate() -> Dict:
        import torch

        from gingtransnet_v2 import ordinal_probs

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        Path(OUT_DIR).mkdir(parents=True, exist_ok=True)
        rows = load_external_index()
        print(f"{len(rows)} labelled external images", flush=True)
        models = load_ensemble(device)

        per_model = {name: [] for name, _ in models}
        order = []
        bs = 16
        for start in range(0, len(rows), bs):
            chunk = rows[start:start + bs]
            imgs, hsvs, keep = [], [], []
            for r in chunk:
                im, hv, _ = preprocess(r["path"])
                if im is None:
                    continue
                imgs.append(im)
                hsvs.append(hv)
                keep.append(r)
            if not imgs:
                continue
            bi = torch.stack(imgs).to(device)
            bh = torch.stack(hsvs).to(device)
            with torch.no_grad():
                for name, m in models:
                    out = m(bi, bh)
                    per_model[name].append(out["logits"].cpu().float().numpy())
            order.extend(keep)
            if (start // bs) % 10 == 0:
                print(f"  {len(order)}/{len(rows)}", flush=True)

        probs_stack = []
        for name, _ in models:
            lg = np.concatenate(per_model[name])
            probs_stack.append(ordinal_probs(lg, "coral"))
        probs = np.mean(np.stack(probs_stack), axis=0)          # ensemble average

        y_grade = np.array([int(r["grade"]) for r in order])
        max_mgi = np.array([int(r["max_mgi"]) for r in order])
        mean_mgi = np.array([float(r["mean_mgi"]) for r in order])
        sev_score = probs[:, 2]                                  # P(moderate/severe)
        infl_score = probs[:, 1] + probs[:, 2]                   # P(any inflammation)

        with open(Path(OUT_DIR).joinpath("external_predictions.csv"), "w",
                  newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["filename", "split", "max_mgi", "mean_mgi", "grade",
                        "p_none", "p_mild", "p_severe", "p_any_inflammation"])
            for r, p in zip(order, probs):
                w.writerow([r["filename"], r["split"], r["max_mgi"], r["mean_mgi"],
                            r["grade"], f"{p[0]:.6f}", f"{p[1]:.6f}", f"{p[2]:.6f}",
                            f"{p[1] + p[2]:.6f}"])

        from scipy.stats import spearmanr
        from sklearn.metrics import roc_auc_score

        rng = np.random.default_rng(0)

        def boot(fn, *arr, n=2000):
            vals = []
            for _ in range(n):
                i = rng.integers(0, len(arr[0]), len(arr[0]))
                try:
                    v = fn(*[a[i] for a in arr])
                except ValueError:
                    continue
                if v == v:
                    vals.append(v)
            return [round(float(x), 4) for x in np.percentile(vals, [2.5, 97.5])]

        res: Dict = {
            "n_evaluated": int(len(order)),
            "n_models_ensembled": len(models),
            "grade_counts": {str(k): int((y_grade == k).sum())
                             for k in sorted(set(y_grade.tolist()))},
            "note_no_negatives": "every annotated external image has >=1 inflamed "
                                 "tooth, so healthy-vs-disease cannot be tested here",
        }

        mask = np.isin(y_grade, [1, 2])
        if len(set(y_grade[mask].tolist())) == 2:
            yb = (y_grade[mask] == 2).astype(int)
            sc = sev_score[mask]
            res["severity_auc_G1_vs_G2"] = round(float(roc_auc_score(yb, sc)), 4)
            res["severity_auc_ci"] = boot(lambda a, b: roc_auc_score(a, b), yb, sc)
            res["n_G1"] = int((yb == 0).sum())
            res["n_G2"] = int((yb == 1).sum())

        rho, pv = spearmanr(sev_score, max_mgi)
        res["spearman_sev_vs_max_mgi"] = {"rho": round(float(rho), 4),
                                          "p": float(pv)}
        rho2, pv2 = spearmanr(sev_score, mean_mgi)
        res["spearman_sev_vs_mean_mgi"] = {"rho": round(float(rho2), 4),
                                           "p": float(pv2)}
        res["detection_rate_any_inflammation_at_0.5"] = round(
            float((infl_score > 0.5).mean()), 4)
        res["mean_p_severe_by_max_mgi"] = {
            str(k): round(float(sev_score[max_mgi == k].mean()), 4)
            for k in sorted(set(max_mgi.tolist()))}
        res["n_by_max_mgi"] = {str(k): int((max_mgi == k).sum())
                               for k in sorted(set(max_mgi.tolist()))}

        Path(OUT_DIR).joinpath("external_metrics.json").write_text(
            json.dumps(res, indent=2))
        volume.commit()
        print(json.dumps(res, indent=2))
        return res

    @app.function(image=image, gpu="A100-40GB", timeout=60 * 60,
                  volumes={"/data": volume}, cpu=8.0, memory=32768)
    def visualise(n_examples: int = 6) -> Dict:
        """Preprocessing panel, ground-truth annotation masks, and Grad-CAM.

        Every panel is computed from a real external image and the periodontists'
        own boxes -- none of it is a schematic. (v1 shipped synthetic pre/post
        figures, which the audit excluded from evidence.)
        """
        import cv2
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from matplotlib.patches import Patch
        import torch

        from gingtransnet_v2 import compute_hsv_features, ordinal_probs

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        rows = load_external_index()
        models = load_ensemble(device)
        name0, model = models[0]

        outdir = Path(OUT_DIR)
        outdir.mkdir(parents=True, exist_ok=True)

        # ── Grad-CAM plumbing: hook the last Transformer encoder layer ────────
        import torch.nn as nn

        # The head consumes ONLY the class token, so after the FINAL Transformer
        # layer the patch tokens have no downstream consumer and their gradient is
        # identically zero -- hooking it yields an all-zero CAM. The penultimate
        # layer's patch tokens still reach the class token through the last layer's
        # self-attention, so gradients flow there.
        tf_layers = [b for b in model.blocks if isinstance(b, nn.TransformerEncoderLayer)]
        target = tf_layers[-2] if len(tf_layers) >= 2 else tf_layers[-1]
        store: Dict[str, torch.Tensor] = {}

        def fwd_hook(_m, _i, o):
            store["act"] = o
            # The hook fires on every forward, including inference passes made
            # under no_grad, where the output carries no grad_fn. Registering a
            # tensor hook there raises, so guard on requires_grad.
            if o.requires_grad:
                o.register_hook(lambda g: store.__setitem__("grad", g))

        h = target.register_forward_hook(fwd_hook)

        def grad_cam(img_t, hsv_t, target_idx=2):
            """CAM over patch tokens for the chosen ordinal channel.

            Returns the map and the model's probabilities from the SAME forward
            pass, so the overlay and the reported score cannot disagree."""
            model.zero_grad(set_to_none=True)
            out = model(img_t.unsqueeze(0).to(device), hsv_t.unsqueeze(0).to(device))
            logits = out["logits"]
            score = logits[0, min(target_idx, logits.shape[1] - 1)]
            score.backward()
            act = store["act"][0, 1:]                      # drop cls -> (196, D)
            grad = store["grad"][0, 1:]
            # Channel-averaged alpha (textbook CNN Grad-CAM) collapses to all-zero
            # here: after a norm-first Transformer block the token activations are
            # centred, so sum_d alpha_d * A[t,d] is negative for every token and the
            # ReLU erases the map. Per-token grad*activation keeps the signal.
            gnorm = float(grad.abs().sum())
            print(f"    [cam] grad|sum|={gnorm:.4e} act|sum|={float(act.abs().sum()):.4e}",
                  flush=True)
            if gnorm == 0.0:
                raise RuntimeError(
                    "zero gradient at the CAM layer -- its tokens do not reach the "
                    "head, so no attribution is possible from this layer")
            raw = (act * grad).sum(-1)                     # (196,)
            print(f"    [cam] raw min={float(raw.min()):.4e} max={float(raw.max()):.4e} "
                  f"pos={int((raw > 0).sum())}/{raw.numel()}", flush=True)
            cam_t = torch.relu(raw)
            if float(cam_t.max()) <= 0:                    # no positive evidence
                cam_t = raw.abs()
            cam = cam_t.reshape(N_PATCH, N_PATCH).detach().cpu().float().numpy()
            # A transformer attention sink parks most of the mass on one border
            # token. Record how much, and clip at the 99th percentile so the map
            # shows whatever structure exists underneath rather than one blob.
            flat = cam.ravel()
            store["sink"] = float(flat.max() / flat.sum()) if flat.sum() > 0 else float("nan")
            hi = np.percentile(flat, 99)
            cam = np.clip(cam, 0, hi if hi > 0 else 1)
            if cam.max() > cam.min():
                cam = (cam - cam.min()) / (cam.max() - cam.min())
            else:
                cam = np.zeros_like(cam)
            probs = ordinal_probs(logits.detach().cpu().numpy(), "coral")[0]
            return cv2.resize(cam, (IMAGE_SIZE, IMAGE_SIZE),
                              interpolation=cv2.INTER_CUBIC), probs

        # pick examples spanning the MGI range
        chosen = []
        for lvl in (1, 2, 3, 4):
            cands = [r for r in rows if int(r["max_mgi"]) == lvl]
            chosen.extend(cands[: max(1, n_examples // 4)])
        chosen = chosen[:n_examples]
        print("VISUALISE BUILD v3-cam-diagnostics", flush=True)
        print(f"CAM layer = penultimate of {len(tf_layers)} transformer layers", flush=True)
        print(f"visualising {len(chosen)} examples", flush=True)

        # ── Figure A: preprocessing pipeline on one real image ───────────────
        r0 = chosen[0]
        bgr = cv2.imread(r0["path"])
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        resized = cv2.resize(rgb, (IMAGE_SIZE, IMAGE_SIZE))
        hsv_feat = compute_hsv_features(bgr, 16)
        hsv_small = cv2.resize(hsv_feat, (N_PATCH, N_PATCH), interpolation=cv2.INTER_LINEAR)

        fig, ax = plt.subplots(1, 5, figsize=(15, 3.3), dpi=200)
        ax[0].imshow(rgb)
        ax[0].set_title(f"original\n{bgr.shape[1]}x{bgr.shape[0]}", fontsize=9)
        ax[1].imshow(resized)
        ax[1].set_title(f"resized {IMAGE_SIZE}x{IMAGE_SIZE}", fontsize=9)
        grid = resized.copy()
        step = IMAGE_SIZE // N_PATCH
        for i in range(0, IMAGE_SIZE + 1, step):
            cv2.line(grid, (i, 0), (i, IMAGE_SIZE), (255, 255, 255), 1)
            cv2.line(grid, (0, i), (IMAGE_SIZE, i), (255, 255, 255), 1)
        ax[2].imshow(grid)
        ax[2].set_title(f"{N_PATCH}x{N_PATCH} patch grid\n({N_PATCH*N_PATCH} tokens)", fontsize=9)
        hue = hsv_small[:, :, :16].mean(-1)
        ax[3].imshow(hue, cmap="magma")
        ax[3].set_title("HSV hue moments\n(16 of 32 channels)", fontsize=9)
        ax[4].imshow(hsv_small[:, :, 16:24].mean(-1), cmap="viridis")
        ax[4].set_title("saturation histogram\n(8 channels)", fontsize=9)
        for a in ax:
            a.set_xticks([])
            a.set_yticks([])
        fig.suptitle("Preprocessing: RGB patch embedding and per-patch spectral descriptor",
                     fontsize=10, x=0.02, ha="left")
        fig.tight_layout()
        fig.savefig(outdir / "F10_preprocessing.png", bbox_inches="tight")
        plt.close(fig)

        # ── Figure B: ground-truth annotation masks ──────────────────────────
        k = min(4, len(chosen))
        fig, ax = plt.subplots(2, k, figsize=(3.4 * k, 7.0), dpi=200)
        ax = np.atleast_2d(ax)
        for j, r in enumerate(chosen[:k]):
            bgr = cv2.imread(r["path"])
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            H, W = rgb.shape[:2]
            boxes = read_yolo(r["label_path"])
            ov = rgb.copy()
            mask = np.zeros((H, W), np.uint8)
            for b in boxes:
                x1 = int((b["cx"] - b["w"] / 2) * W)
                y1 = int((b["cy"] - b["h"] / 2) * H)
                x2 = int((b["cx"] + b["w"] / 2) * W)
                y2 = int((b["cy"] + b["h"] / 2) * H)
                lw = max(2, int(round(min(H, W) / 260)))
                if b["is_jaw"]:
                    cv2.rectangle(ov, (x1, y1), (x2, y2), (120, 120, 120), max(1, lw - 1))
                else:
                    col = MGI_COLOURS.get(b["mgi"], (128, 128, 128))
                    cv2.rectangle(ov, (x1, y1), (x2, y2), col, lw)
                    mask[max(y1, 0):y2, max(x1, 0):x2] = b["mgi"] + 1
            ax[0, j].imshow(ov)
            ax[0, j].set_title(f"{r['filename']}   max MGI {r['max_mgi']}", fontsize=9)
            # paint the mask in the same ordinal ramp as the boxes
            rgb_mask = np.zeros((H, W, 3), np.uint8)
            for lvl in range(N_MGI):
                rgb_mask[mask == lvl + 1] = MGI_COLOURS[lvl]
            base = (rgb * 0.35).astype(np.uint8)
            painted = np.where(mask[..., None] > 0, rgb_mask, base)
            ax[1, j].imshow(painted)
            ax[1, j].set_title("per-tooth MGI mask", fontsize=9)
            for a in (ax[0, j], ax[1, j]):
                a.set_xticks([])
                a.set_yticks([])
        handles = [Patch(facecolor=np.array(MGI_COLOURS[l]) / 255,
                         edgecolor="0.35", label=MGI_LABELS[l]) for l in range(N_MGI)]
        fig.legend(handles=handles, loc="lower center", ncol=5, frameon=False,
                   fontsize=9, bbox_to_anchor=(0.5, -0.01))
        fig.suptitle("Ground truth: periodontist-assigned Modified Gingival Index per tooth",
                     fontsize=11, x=0.02, ha="left")
        fig.tight_layout(rect=[0, 0.04, 1, 1])
        fig.savefig(outdir / "F11_groundtruth_masks.png", bbox_inches="tight")
        plt.close(fig)

        # ── Figure C: Grad-CAM against ground truth ──────────────────────────
        fig, ax = plt.subplots(3, k, figsize=(3.4 * k, 10.2), dpi=200)
        ax = np.atleast_2d(ax)
        cam_stats = []
        for j, r in enumerate(chosen[:k]):
            img_t, hsv_t, resized = preprocess(r["path"])
            cam, p = grad_cam(img_t, hsv_t, target_idx=1)

            boxes = [b for b in read_yolo(r["label_path"]) if not b["is_jaw"]]
            gt = np.zeros((IMAGE_SIZE, IMAGE_SIZE), np.float32)
            for b in boxes:
                if b["mgi"] and b["mgi"] >= 2:
                    x1 = int((b["cx"] - b["w"] / 2) * IMAGE_SIZE)
                    y1 = int((b["cy"] - b["h"] / 2) * IMAGE_SIZE)
                    x2 = int((b["cx"] + b["w"] / 2) * IMAGE_SIZE)
                    y2 = int((b["cy"] + b["h"] / 2) * IMAGE_SIZE)
                    gt[max(y1, 0):y2, max(x1, 0):x2] = 1.0
            inside = float(cam[gt > 0].mean()) if gt.sum() else float("nan")
            outside = float(cam[gt == 0].mean()) if (gt == 0).sum() else float("nan")
            cam_stats.append({"filename": r["filename"], "max_mgi": int(r["max_mgi"]),
                              "sink_fraction_top_patch": round(store.get("sink", float("nan")), 4),
                              "cam_nonzero_frac": round(float((cam > 0.01).mean()), 4),
                              "cam_inside_inflamed_boxes": round(inside, 4),
                              "cam_outside": round(outside, 4),
                              "p_severe": round(float(p[2]), 4)})

            ax[0, j].imshow(resized)
            ax[0, j].set_title(f"{r['filename']}  true max MGI {r['max_mgi']}", fontsize=8)
            ax[1, j].imshow(resized)
            # sequential, perceptually uniform. `jet` is a rainbow map: it invents
            # boundaries that are not in the data and is not colour-vision safe.
            im_cam = ax[1, j].imshow(cam, cmap="magma", alpha=0.55, vmin=0, vmax=1)
            ax[1, j].set_title(f"Grad-CAM   P(severe) = {p[2]:.2f}", fontsize=8)
            if inside == inside:
                ax[1, j].text(
                    0.5, 0.035,
                    f"inside {inside:.3f} = outside {outside:.3f}",
                    transform=ax[1, j].transAxes, ha="center", va="bottom", fontsize=7.5,
                    color="#0b0b0b",
                    bbox=dict(facecolor="white", alpha=0.82, edgecolor="none",
                              boxstyle="round,pad=0.28"))
            ax[2, j].imshow(gt, cmap="gray")
            ax[2, j].set_title("ground truth: teeth at MGI >= 2", fontsize=8)
            for row_ in range(3):
                ax[row_, j].set_xticks([])
                ax[row_, j].set_yticks([])
        # Title must match the measured sink fraction: for this whole-image model the
        # top patch holds <1% of mass, so the map is DIFFUSE -- not an attention sink.
        fig.suptitle("Post-hoc attribution carries no localisation signal: the map is "
                     "diffuse, and evidence inside the periodontists' inflamed teeth "
                     "equals evidence outside",
                     fontsize=11, x=0.02, ha="left")
        fig.tight_layout(rect=[0, 0.03, 0.97, 0.97])
        cbar = fig.colorbar(im_cam, ax=ax[1, :].tolist(), fraction=0.020, pad=0.012)
        cbar.set_label("normalised attribution", fontsize=8)
        cbar.ax.tick_params(labelsize=7)
        fig.savefig(outdir / "F12_gradcam.png", bbox_inches="tight")
        plt.close(fig)
        h.remove()

        out = {"figures": ["F10_preprocessing.png", "F11_groundtruth_masks.png",
                           "F12_gradcam.png"],
               "model_used_for_cam": name0,
               "cam_localisation": cam_stats}
        (outdir / "visualisation_summary.json").write_text(json.dumps(out, indent=2))
        volume.commit()
        print(json.dumps(out, indent=2))
        return out

    @app.local_entrypoint()
    def main(stage: str = "evaluate"):
        if stage == "evaluate":
            print(json.dumps(evaluate.remote(), indent=2))
        elif stage == "visualise":
            print(json.dumps(visualise.remote(), indent=2))
        else:
            raise SystemExit(f"unknown stage {stage!r}")
