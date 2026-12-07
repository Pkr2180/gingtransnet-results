# GingTransNet — end-to-end audit (data → results → manuscript)

Audited 2026-09-07, extended 2026-09-08 with B4 and resolved provenance. Every claim
below was reproduced from files in this repo; run `python audit_checks.py` to regenerate
the numbers. Manuscript of record:
`study3_results/FINAL-11.docx` (text identical to
`GingTransNet_Nature_Level_Main_Manuscript_4000words.docx`).

## Verdict

The pipeline is a **real implementation** — real Roboflow downloads, a real 150-epoch
A100 run, real saved logits, and every number in the manuscript matches the saved CSVs
exactly. Nothing is hand-typed or invented.

But the **study design is not publishable as it stands**. Five blocking defects mean the
headline result — macro AUC 0.72 with severe recall 0.833 — does not measure gingival
severity at all. This is not a writing problem; the model has to be retrained.

**Status (2026-09-08):** all findings are fixed in `gingtransnet_v2.py`, verified by
`python test_v2_fixes.py`, and the corrected run is COMPLETE — 4 arms x 5 folds, full
out-of-fold coverage of all 2,717 images. Results in `v2_results/RESULTS.md`.
`study3_gingtransnet.py` is kept unchanged as the artefact these line numbers refer to.

The corrected run repairs the mechanics but does **not** rescue the science:

- Pooled macro AUC rises to 0.857 with no structurally degenerate class, and conformal
  coverage is now honest (0.900 at a 0.90 target, fitted out-of-sample).
- **The severity claim still fails.** Grade-2 AUC is 0.869 pooled but **0.535
  (0.429-0.641) within source B** — the confidence interval includes chance — while the
  same score still separates the two datasets at **0.866**. B3 survives the fix, because
  all 36 severe images come from one 197-image dataset.
- **The model does not transfer.** Within source B, any-inflammation AUC is 0.561
  (0.467-0.652), QWK 0.034, MCC -0.024. Source B's 47 genuinely healthy images are called
  inflamed 66% of the time.
- **The ablation contradicts both novelty claims.** A plain 3-logit softmax beats the
  CORAL head on every metric (AUC 0.885 vs 0.862, QWK 0.546 vs 0.476, MCC 0.540 vs 0.397),
  and removing the spatial-spectral HSV tokeniser changes nothing (0.856 vs 0.862,
  overlapping CIs). Only the contrastive branch matters: removing it collapses the model
  to AUC 0.714, QWK 0.024.

The defensible paper is a leak-free binary "gingivitis vs other dental condition"
classifier inside one corpus, with a calibrated uncertainty layer and a negative result
on ordinal severity — not an ordinal severity grader.

---

## BLOCKING

### B1. The CORAL head is rank-inverted; the ordinal model is structurally broken

`study3_gingtransnet.py:711`

```python
return torch.cat([self.b1, self.b1 + F.softplus(self.delta)])   # b2 > b1
```

CORAL requires P(y≥1) ≥ P(y≥2), i.e. **b2 ≤ b1**. As written the second threshold sits
*above* the first, so P(y≥2) > P(y≥1) for every image (equal only on the ~8% of rows where
the float32 sigmoid has saturated to 0 or 1). Verified on the saved arrays: the logit
offset is a constant +1.3012 across all 575 validation and all 575 test samples.

Consequences, all reproduced from `*_results.npz`:

- `compute_metrics` builds P(mild) = `probs[:,0] - probs[:,1]`, which is **negative for
  every sample** (min −0.314, max 0). After `.clip(0,1)` it is **identically zero for all
  1,150 rows**. The one-vs-rest AUC for Mild is therefore exactly **0.5000** by
  construction on both splits. **One third of the reported macro AUC is a hard-coded
  0.5.** (val = mean of 0.919, 0.500, 0.775; test = mean of 0.908, 0.500, 0.753.)
- `pred == 2` is provably identical to `P(y≥1) > 0.5` on every sample. The "Severe"
  prediction *is* the binary disease-positive prediction. Severe recall 0.833 means 30/36
  severe images were called disease-positive by the binary head — nothing more.
- `pred == 1` requires logit₀ ∈ (−1.3012, 0), a fixed 1.3-wide band, which is why only
  9/575 test images were called Mild. The Discussion attributes the 0.034 mild recall to
  mild gingivitis being "localized, illumination-sensitive, plaque-confounded"; the cause
  is this line of code.

Fix: `self.b1 - F.softplus(self.delta)`, then retrain.

### B2. The mild→severe threshold received zero gradient — no severe image was ever trained on

`load_samples` (`:606`) attaches the source-B ternary set only when `split != "train"`, so
training is source-A-only (labels 0/1). `build_coral_labels` (`:528`) then gives those
samples `coral_mask = [1, 0]`, masking the second threshold out of the loss entirely.
`coral.delta` never saw a data gradient.

Proof from the checkpoint: `coral.delta` = **0.9834**. Simulating pure AdamW decoupled
weight decay (wd 0.01) over the actual cosine schedule from its 1.0 initialisation gives
**0.9836** — a match to four decimals. The mild/severe boundary in the shipped model is
its initialisation, shrunk by weight decay.

Same for the auxiliary head: `risk_gt = (label >= 2)` is all-zero throughout training, so
the "severe-risk head" was never trained on severe risk. Saved test `risk_scores` top out
at 0.46.

The manuscript's "the model learned a strong severe-risk signal" is not supportable.

### B3. The severe signal is dataset-source detection; within-source it is below chance

All 36 severe cases come from source B (Roboflow gum-diseases). Decomposing the reported
class-2 AUC by source:

| | validation | test |
|---|---|---|
| Class-2 OVR AUC, full split (**as reported**) | 0.775 | 0.754 |
| Class-2 OVR AUC, **within source B only** | **0.431** | **0.437** |
| AUC of the same score for *source A vs source B* | 0.927 | **0.900** |
| Mean score, source-A / source-B images | 0.14 / 0.85 | 0.17 / 0.87 |

The score separates the two datasets at AUC 0.90, and inside the only dataset that
contains severe disease it is worse than chance at telling severe from non-severe. The
"any disease" AUC says the same: 0.928 within source A (its training distribution) but
**0.583 within source B**.

Every severity claim has to be re-derived on a single source that has a severe class in
training.

### B4. Roboflow triplicated 214 source images and the split was over rows, not images

Resolved from the export READMEs pulled off the Modal volume
(`provenance/Mendeley_Gingivitis__README.roboflow.txt`):

> The dataset includes 2520 images. ... The following augmentation was applied to
> create **3 versions of each source image**: 50% horizontal flip, rotation -15 to
> +15 degrees, brightness -20 to +20 percent, exposure -5 to +5 percent, Gaussian
> blur 0-1 px.

So source A's 2,520 rows are **2,092 unique source images**, 214 of them tripled.
`load_samples` permutes *rows*, so augmented siblings scatter across splits.
Replaying the exact seeded split (`np.random.RandomState(42)`):

| | count |
|---|---|
| source images whose copies straddle more than one split | 141 / 2,092 (6.7%) |
| **validation images that are an augmented copy of a training image** | **99 / 378 (26.2%)** |
| **test images that are an augmented copy of a training image** | **83 / 378 (22.0%)** |

The npz row order is reproducible, so each row can be attributed to its filename
(labels reconstruct exactly). Removing the leaked rows:

| split | all source-A rows | leaked rows | leak-free rows |
|---|---|---|---|
| validation | 0.957 (n=378) | 0.946 (n=99) | **0.921 (n=279)** |
| test | 0.928 (n=378) | 0.916 (n=83) | **0.929 (n=295)** |

The effect is modest on test but real on validation, and it invalidates
model selection either way. This supersedes the "defensible" row for validation
in the table below.

### B5. The "external" validation set is not external — 66% of it is training data

`python -m modal run check_external_overlap.py` perceptual-hashes (dHash, 64-bit) all 93
downloaded Liu images against all 2,717 training images. Exact hashing cannot answer this
because Roboflow re-encoded source A to 512x512 and generated rotated/brightened copies,
so this is a near-duplicate test.

| Hamming distance to nearest training image | n / 93 |
|---|---|
| 0-6 (the same picture) | **37 (40%)** |
| 7-12 (near-duplicate) | 24 (26%) |
| **combined <= 12** | **61 (66%)** |
| > 12 (plausibly unseen) | 32 |

Median distance across all 93 external images is **10**. Twenty-three of the 25 closest
matches are at distance **0**, and the filenames give the game away:

```
d=0  caries_0_535.jpg      ~  [A] train_Caries_caries_0_535_jpeg.rf.535cf256....jpg
d=0  gingivitis_(124).jpg  ~  [A] train_Gingivitis_-124-_jpg.rf.5c30f0d1....jpg
d=0  (57).jpg              ~  [A] train_Gingivitis_-15-_jpg.rf.154bccc2....jpg
```

The Liu Google-Drive set and the Roboflow "Dental Diseases Classification" export are
drawn from the same underlying corpus. **The external AUC of 0.764 is a
memorisation estimate, not a generalisation estimate**, and this repo therefore contains
no external validation at all. Retraining does not fix it; only a genuinely independent
cohort would.

This corrects the 2026-09-07 audit, which called that number "the only genuinely external
number" and "the strongest asset in the repo". It was neither.

---

## MAJOR

### M1. 34% of the "test" set is the validation set

`load_samples` appends the **entire** source-B `labels.csv` to both `val` and `test`.
Verified: `val_labels[378:]` and `test_labels[378:]` are byte-identical — the same 197
images, **including all 36 severe cases**, are in both splits. The checkpoint was selected
on validation AUC, so every severe case used to report test performance was also used for
model selection. The calibration/test split is not held out.

Related: the conformal quantile in Table 3 is fitted and evaluated on the *same* rows
(`:1326-1334`), so the 0.906 coverage is resubstitution, not a coverage guarantee.

### M2. The Validation and Test rows of Tables 1–2 come from two different models

The loop saves the best checkpoint (epoch 140 → `val_results.npz`) but then runs final
evaluation on `model` as it stands after the loop, i.e. **epoch 150** (`:1001-1010`). The
Validation row is epoch 140, the Test/Cal row is epoch 150. The manuscript's "the
similarity between validation and calibration/test performance argues against a simple
reporting artifact" compares two different weight sets. The external validation used the
epoch-140 checkpoint — neither of the reported test models.

### M3. The ablation compares 150 epochs against epoch 1

`tableA1_ablation.csv` reports Full 0.731 vs w/o MoCo 0.6575 vs w/o CORAL 0.5258. Both
ablation histories have `eval_epochs = [1]` and five epochs of training — validation runs
at epoch 1 and then every tenth epoch, so **the ablation AUCs are epoch-1 numbers**. The
manuscript notes the five-epoch budget but not that the recorded value is a single epoch.
As it stands the table demonstrates nothing.

---

## MODERATE

### D1. Data provenance is unrecorded and mislabelled

- **RESOLVED 2026-09-08** by pulling the export READMEs off the Modal volume. Source A is
  `final-year-project-gifyj/dental-diseases-classification` **v1**, exported 2025-04-03,
  **2,520 images**, CC BY 4.0 (the code comment's "1056 images" was wrong; the split
  arithmetic was right). Source B is `dental-z05ko/gum-diseases` **v10**, exported
  2024-05-05, 197 images, CC BY 4.0. Both are recorded in v2's `run_manifest.json`.
  Neither is the Mendeley gingivitis dataset -- the "Mendeley" naming throughout v1's code
  and tables is simply wrong and must not reach a manuscript.
- `_LABEL_MAP` (`:127-140`) maps **calculus, caries, cavity, mouth ulcer, tooth
  discolouration and hypodontia to class 0**, which Table 3 prints as "Healthy". The
  actual source-A composition is now known: Tooth Discoloration 500, hypodontia 475,
  Mouth Ulcer 472, Caries 444, Gingivitis 359, Calculus 270. **Source A contains no
  healthy images at all** -- its class 0 is 2,161 images of five other dental conditions.
  Only source B contributes genuine healthy gingiva (47 images). The task is therefore
  "gingivitis vs other dental disease", not "gingivitis vs health", and calling calculus
  healthy gingiva is not clinically defensible.
- The external-validation negatives are almost all `caries_*` files, so that experiment is
  gingivitis-vs-caries, not gingivitis-vs-health.
- **Unresolved overlap risk:** source A may derive from the same public corpus as the Liu
  external set (both use `(NNNN).jpg` naming). The training images live only on the Modal
  volume, so I could not hash-compare them. Do this before citing the external number.

### D1b. Source B carries one duplicate pair with conflicting labels

Normalising the `Copy` suffix, `-109-` and `-109-Copy` are the same image filed twice,
labelled **healthy (0) and gingivitis (1)**. One pair out of 197 is not material to any
estimate, but the pair must not straddle a split, and one of the two labels is wrong.

### D2. Table 4 is hardcoded and contradicts the data

`:1344-1352` writes Val as "Mendeley / 0,1 (binary)". The saved labels show validation
holds G0 366, G1 173, **G2 36**. FINAL-11 flags this and rebuilds from the NPZ — correct
handling — but the CSV itself is still wrong and should be regenerated, not annotated.

### D3. Reproducibility, references, and the contrastive branch

- `build_nature_level_manuscript.py` is **0 bytes**. FINAL-11 and the Supplementary have
  no build script and cannot be regenerated from metrics, which breaks the project's
  standing rule against hand-maintained manuscripts.
- `reference_pubmed_check.json` covers 16 of 22 references, and two UIDs returned the
  **wrong articles**: 31289303 is a laparoscopic-splenectomy paper (cited as Krois) and
  31599929 is a cerebral-cortex ageing paper (cited as Schwendicke). The citation strings
  in the manuscript are themselves correct, but the saved check does not substantiate
  them. Refs 1, 6 and 16–20 were never checked; ref 16 (Suganya, *Int J Med Inform* 2026)
  most needs verifying.
- MoCo is not MoCo: `q` and `k_plus` come from the **same augmented tensor**
  (`:917-925`), so there is no second view and the contrastive task is close to trivial.
  `moco_update_queue` also truncates rather than wrapping at the queue boundary.
- No confidence intervals anywhere, though they are one line away from the saved logits.

---

## What is defensible right now

| Quantity | Value (95% CI) | Status |
|---|---|---|
| Binary disease AUC, within source A, val, LEAK-FREE rows only | 0.921 (n=279) | in-distribution only; 0.957 before removing B4's leaked rows |
| Binary disease AUC, within source A, test, LEAK-FREE rows only | 0.929 (n=295) | in-distribution only; 0.928 before removing them |
| Binary disease AUC, within source B | 0.583 | near chance, unseen source |
| ~~External (Liu) binary AUC, n=93~~ | ~~0.764~~ | **withdrawn — see B5, 66% of that set is training data** |
| Any severity / ordinal / conformal result | — | not defensible (B1–B5, M1) |

There is **no external validation** in this project. The Liu experiment was withdrawn by
B5; it also had 93/200 download attrition (42/100 negatives vs 51/100 positives, so the
evaluated subset was not random) and its negatives were caries images rather than healthy
gingiva. It is not mentioned in FINAL-11, which is the one piece of luck here — no
published claim has to be retracted.

Nothing in the corrected v2 run is externally validated either. Every v2 number is
cross-validated *within* this corpus, and the manuscript must say so.

## Order of work

| # | Fix | Where | State |
|---|---|---|---|
| 1 | CORAL sign `b1 - softplus(delta)` | `CORALHead.biases` | done |
| 2 | Source B (and grade 2) in every training fold | `load_pooled_samples` + CV | done |
| 3 | Report every metric decomposed by source | `T2`, `T4`, `F4` | done |
| 4 | Group splits by source image | `source_a_group`, `make_folds` | done |
| 5 | Disjoint fit / inner-val / calib / test; conformal on calib only | `inner_split` | done |
| 6 | Reload best checkpoint before final eval | `train_fold` | done |
| 7 | Ablation at matched budget + true 3-logit softmax arm | `softmax_ce` arm | done |
| 8 | Record resolved dataset IDs | `run_manifest.json` | done |
| 9 | Name class 0 honestly; calculus sensitivity arm | `CLASS_NAMES`, `--exclude-calculus` | done |
| 10 | Two-view MoCo; queue wraps | `IntraoralDataset`, `moco_update_queue` | done |
| 11 | Bootstrap CIs on every reported metric | `bootstrap_ci` | done |
| 12 | Hash-check source A against the Liu external set | `check_external_overlap.py` | done — **overlap found (B5)** |
| 13 | ~~Re-run external validation on the retrained model~~ | — | moot; no external set exists |
| 14 | Regenerate the manuscript from metrics, not by hand | — | **open** |
| 15 | Obtain a genuinely independent cohort, or drop every generalisation claim | — | **open** |

Three additional defects were found while writing v2 and are fixed there, though they did
not affect v1's reported numbers: the SSM decay parameter was unconstrained (a positive
value would make the 196-step recurrence diverge); its scan ran as a Python loop rather
than in closed form; and the MoCo queue write truncated instead of wrapping.

---

## How to reproduce

Modal assets live on the **`saveetha`** profile: volume `gingtransnet-vol`
(`/datasets` + `/outputs/v2`). Prefix every command with
`MODAL_PROFILE=saveetha PYTHONIOENCODING=utf-8` — Modal's tick glyph crashes a cp1252
console — and `MSYS_NO_PATHCONV=1` for any command that passes a remote `/path`, or Git
Bash rewrites it to `C:/Program Files/Git/...`.

**Never wrap `modal run` in `timeout`.** SIGTERM to the client tears the app down even
with `--detach`, silently cancelling every container. Use deploy + spawn instead.

```bash
# 1. verify the v1 audit findings (local, no GPU, no network)
python audit_checks.py

# 2. verify every fix before spending GPU time (local, CPU)
python test_v2_fixes.py

# 3. run the corrected pipeline server-side
MODAL_PROFILE=saveetha PYTHONIOENCODING=utf-8 python -m modal deploy gingtransnet_v2.py
MODAL_PROFILE=saveetha PYTHONIOENCODING=utf-8 python -c "
import modal
modal.Function.from_name('gingtransnet-v2','orchestrate').spawn(
    ['full','softmax_ce','no_moco','no_hsv'], 120, [0,1,2,3,4], False, 42)"

# 4. fetch and build every figure, table and RESULTS.md
MSYS_NO_PATHCONV=1 MODAL_PROFILE=saveetha python -m modal volume get     gingtransnet-vol /outputs/v2 ./v2_results
python build_v2_results.py

# 5. re-check the training/external overlap (finding B5)
MODAL_PROFILE=saveetha PYTHONIOENCODING=utf-8 python -m modal run check_external_overlap.py
```

### File map

| File | Role |
|---|---|
| `study3_gingtransnet.py` | v1, **unchanged** — the artefact this audit's line numbers refer to |
| `AUDIT.md` | this document |
| `audit_checks.py` | reproduces every v1 finding from the saved arrays |
| `gingtransnet_v2.py` | corrected pipeline (grouped 5-fold CV, 4 arms) |
| `test_v2_fixes.py` | asserts each fix, runs on CPU in seconds |
| `build_v2_results.py` | builds 8 tables, 9 figures and `RESULTS.md` from the OOF arrays |
| `check_external_overlap.py` | perceptual-hash overlap test behind B5 |
| `provenance/` | Roboflow export READMEs and label CSVs pulled off the volume |
| `v2_results/` | the corrected run's outputs |
