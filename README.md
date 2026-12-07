# GingTransNet: results and audit records (v4 rerun)

Results only. This repository contains no manuscript files and no source code.

- `v4_results/metrics.json`: per-seed and summary metrics, paired cluster-bootstrap differences, caption-concordance sensitivity analysis.
- `v4_results/oof/`: saved out-of-fold probabilities for the frozen DINOv2 probes, fine-tuned ConvNeXt-Tiny and hybrid transformer (seeds 43-46); seed 42 of the hybrid transformer is in `v3_results/oof_full.npz`.
- `v4_results/oof_v40_narrowgrid/`, `oof_convnext_v40_biasbug/`: superseded runs, kept for transparency (narrower probe L2 grid; first ConvNeXt configuration that failed to train).
- `v3_results/`: earlier seed-42 out-of-fold predictions and ablation arms.
- `manuscript_data/`: tables and the numbers file the manuscript values were read from.
- `AUDIT.md`, `FIGURES.md`, `logs/`: audit notes and run logs.

Data: Hanoi gingivitis image dataset, Mendeley Data doi:10.17632/3253gj88rr.1 (CC BY 4.0), and two Roboflow Universe collections cited in the paper. The images themselves are not included.

Headline (five seeds, tooth-level QWK): hybrid transformer 0.470, frozen DINOv2 ordinal probe 0.485, fine-tuned ConvNeXt-Tiny 0.577. The architecture is not credited with the result; see AUDIT.md.
