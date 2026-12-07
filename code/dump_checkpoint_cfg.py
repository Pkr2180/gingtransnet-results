"""Read the training configuration stored INSIDE each saved checkpoint.

The manuscript's hyperparameter table must come from what the models were actually
trained with, not from code defaults (the v2 run was launched with a 100-epoch cap
passed at spawn time, which no source default records). Every fold checkpoint saves
its cfg dict; this dumps them to the volume and returns them.

    MODAL_PROFILE=saveetha MODAL_ENVIRONMENT=main python -m modal run dump_checkpoint_cfg.py
"""
from __future__ import annotations

import json
from pathlib import Path

import modal

app = modal.App("gingtransnet-cfgdump")
image = (modal.Image.debian_slim(python_version="3.10")
         .pip_install("torch==2.3.1", index_url="https://download.pytorch.org/whl/cpu")
         .pip_install("numpy==1.26.4"))
volume = modal.Volume.from_name("gingtransnet-vol", create_if_missing=False)

TREES = {"study1_v2_ckpt": "/data/outputs/v2_loss_ckpt",
         "study2_v3": "/data/outputs/v3"}


@app.function(image=image, volumes={"/data": volume}, timeout=1800, memory=16384)
def dump() -> dict:
    import torch

    out = {}
    for label, root in TREES.items():
        out[label] = {}
        for arm_dir in sorted(p for p in Path(root).iterdir() if p.is_dir()):
            for ck in sorted(arm_dir.glob("fold*_model.pt")):
                d = torch.load(ck, map_location="cpu", weights_only=False)
                cfg = {k: v for k, v in d.get("cfg", {}).items()
                       if isinstance(v, (int, float, str, bool))}
                out[label].setdefault(arm_dir.name, {})[ck.stem] = {
                    "cfg": cfg, "best_epoch": d.get("best_epoch")}
    Path("/data/outputs/checkpoint_cfg.json").write_text(json.dumps(out, indent=2))
    volume.commit()
    return out


@app.local_entrypoint()
def main():
    res = dump.remote()
    Path("manuscript_data").mkdir(exist_ok=True)
    Path("manuscript_data/checkpoint_cfg.json").write_text(json.dumps(res, indent=2))
    for label, arms in res.items():
        for arm, folds in arms.items():
            f0 = next(iter(folds.values()))
            print(label, arm, "epochs=", f0["cfg"].get("epochs"),
                  "selected:", [v["best_epoch"] for v in folds.values()])
