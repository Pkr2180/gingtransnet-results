# GingTransNet: results and audit records (v4 rerun)

**Question.** Can deep learning grade gingivitis from photographs of the mouth?

**Answer.** Moderately. A standard network, ConvNeXt-Tiny, agreed best with the examiners (kappa 0.577). The new hybrid transformer reached 0.470, so the new design is not credited with the result.

![Agreement with examiners for three models over five seeds: ConvNeXt-Tiny 0.577, DINOv2 probe 0.485, hybrid transformer 0.470](docs/readme_figure.png)

*Five training runs (seeds) per model. Drawn by `docs/readme_figure.py` from `v4_results/metrics.json`.*

[Project page](https://pkr2180.github.io/projects/gingtransnet-results/) · [How to cite](CITATION.cff) · [More projects](https://pkr2180.github.io/projects/)

This repository holds the results, audit notes and code (see *Code* below). It contains no manuscript files.

- `v4_results/metrics.json`: per-seed and summary metrics, paired cluster-bootstrap differences, caption-concordance sensitivity analysis.
- `v4_results/oof/`: saved out-of-fold probabilities for the frozen DINOv2 probes, fine-tuned ConvNeXt-Tiny and hybrid transformer (seeds 43-46); seed 42 of the hybrid transformer is in `v3_results/oof_full.npz`.
- `v4_results/oof_v40_narrowgrid/`, `oof_convnext_v40_biasbug/`: superseded runs, kept for transparency (narrower probe L2 grid; first ConvNeXt configuration that failed to train).
- `v3_results/`: earlier seed-42 out-of-fold predictions and ablation arms.
- `manuscript_data/`: tables and the numbers file the manuscript values were read from.
- `AUDIT.md`, `FIGURES.md`, `logs/`: audit notes and run logs.

Data: Hanoi gingivitis image dataset, Mendeley Data doi:10.17632/3253gj88rr.1 (CC BY 4.0), and two Roboflow Universe collections cited in the paper. The images themselves are not included.

Headline (five seeds, tooth-level QWK): hybrid transformer 0.470, frozen DINOv2 ordinal probe 0.485, fine-tuned ConvNeXt-Tiny 0.577. The architecture is not credited with the result; see AUDIT.md.

## Code

`code/` holds the training, evaluation, bootstrap, figure and audit scripts (Python 3.10 containers with PyTorch 2.3.1 on NVIDIA A100 for training; analysis scripts also run locally). `gingtransnet_v4.py` is the tooth-level baseline and repeated-seed run, `gingtransnet_v2.py`/`v3.py` the whole-image analyses, `external_*.py` the independent external test, `analyse_v4.py` the paired bootstrap, and `audit_*.py`/`verify_*.py`/`test_*.py` the checks against the result files. Roboflow downloads need your own `ROBOFLOW_API_KEY`; none is stored here. Manuscript-building scripts are not included. Code is released under the MIT licence (see LICENSE); result files are derived from CC BY 4.0 public image datasets.
