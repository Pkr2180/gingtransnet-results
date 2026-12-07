"""Single source of truth for every number in the BMC Oral Health manuscript.

Reads ONLY saved artefacts in this folder and writes:
    manuscript_data/numbers.json   every reported value, with its formatted text and
                                   the file it was computed from
    manuscript_data/tables/*.csv   every table, main and supplementary

Nothing is simulated and nothing is typed. The manuscript builder may only print values
that exist in numbers.json or in these tables; the audit re-derives the headline values
independently from the raw arrays and checks they agree.

Declared decision rule: predicted grade = argmax of the class probabilities, for every
head in both studies. The CORAL cumulative-threshold rule is reported as a sensitivity
analysis only.

    python build_manuscript_data.py
"""
from __future__ import annotations

import csv
import json
import math
import re
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import (cohen_kappa_score, confusion_matrix, matthews_corrcoef,
                             precision_recall_fscore_support, roc_auc_score)

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "manuscript_data"
TAB = OUT / "tables"
TAB.mkdir(parents=True, exist_ok=True)

BOOT_N = 2000
PAIRED_N = 2000
SEED = 0
ARMS = ["full", "softmax_ce", "no_moco", "no_hsv"]
ARM_NAME = {"full": "Full model (CORAL ordinal head)", "softmax_ce": "Softmax head",
            "no_moco": "Without contrastive branch", "no_hsv": "Without HSV tokeniser"}
G_NAME = {0: "G0 no gingival inflammation", 1: "G1 gingivitis/mild",
          2: "G2 periodontitis/severe"}
MGI_NAME = {k: f"MGI {k}" for k in range(5)}

NUM: dict = {}


# ── helpers ──────────────────────────────────────────────────────────────────
def rec(key, value, text, source):
    if key in NUM:
        raise KeyError(f"duplicate number key {key}")
    NUM[key] = {"value": value, "text": text, "source": source}
    return value


def f3(v):
    return f"{v:.3f}"


def ci_text(v, lo, hi, d=3):
    return f"{v:.{d}f} (95% CI {lo:.{d}f}–{hi:.{d}f})"


def cluster_resample(groups, rng):
    """Row indices of one cluster-bootstrap draw: whole source images/groups are resampled
    with replacement, so teeth (or augmented copies) of one photograph stay together."""
    _, inv = np.unique(groups, return_inverse=True)
    k = inv.max() + 1
    mult = np.bincount(rng.integers(0, k, k), minlength=k)
    return np.repeat(np.arange(len(inv)), mult[inv])


def boot(fn, *arr, n=BOOT_N, seed=SEED, groups=None):
    """Percentile bootstrap. Pass `groups` (one label per row) to resample clusters."""
    rng = np.random.default_rng(seed)
    vals = []
    m = len(arr[0])
    for _ in range(n):
        i = rng.integers(0, m, m) if groups is None else cluster_resample(groups, rng)
        try:
            v = fn(*[a[i] for a in arr])
        except ValueError:
            continue
        if v == v:
            vals.append(v)
    return tuple(float(x) for x in np.percentile(vals, [2.5, 97.5]))


def qwk(y, p):
    return cohen_kappa_score(y, p, weights="quadratic")


def auc(y, s):
    return roc_auc_score(y, s)


def write(df, name):
    df.to_csv(TAB / f"{name}.csv", index=False)
    print(f"  table {name}  ({len(df)} rows)")


def load_oof(study, arm):
    base = {"s1": ROOT / "v2_results", "s2": ROOT / "v3_results"}[study]
    d = np.load(base / f"oof_{arm}.npz", allow_pickle=True)
    c = d["covered"].astype(bool)
    return d, c


def thr_rule(P):
    """CORAL cumulative-threshold rule, sensitivity analysis only."""
    rev = np.cumsum(P[:, ::-1], axis=1)[:, ::-1]
    return (rev[:, 1:] > 0.5).sum(1)


def src_regex(path, pattern, key, source_label=None):
    """Pull a hyperparameter literal straight out of the training source file."""
    text = (ROOT / path).read_text(encoding="utf-8")
    m = re.search(pattern, text)
    if not m:
        raise SystemExit(f"hyperparameter {key!r} not found in {path} with {pattern!r}")
    return m.group(1)


# ═════════════════════════════════════════════════════════════════════════════
def corpora():
    man1 = json.loads((ROOT / "v2_results/run_manifest.json").read_text(encoding="utf-8"))
    d, c = load_oof("s1", "full")
    y = d["labels"].astype(int)[c]
    src = d["source"].astype(str)[c]
    rec("A_n", int((src == "A").sum()), f"{int((src == 'A').sum()):,}", "v2 oof_full.npz")
    rec("B_n", int((src == "B").sum()), f"{int((src == 'B').sum()):,}", "v2 oof_full.npz")
    rec("AB_n", int(len(y)), f"{len(y):,}", "v2 oof_full.npz")
    rec("AB_groups", len(set(d["group"].astype(str)[c])),
        f"{len(set(d['group'].astype(str)[c])):,}", "v2 oof_full.npz group")
    for k in range(3):
        rec(f"AB_G{k}", int((y == k).sum()), f"{int((y == k).sum()):,}", "v2 oof labels")
        for s in ("A", "B"):
            rec(f"{s}_G{k}", int(((y == k) & (src == s)).sum()),
                f"{int(((y == k) & (src == s)).sum()):,}", "v2 oof labels by source")
    for s in ("A", "B"):
        ds = man1["datasets"][s]
        rec(f"{s}_roboflow", ds["roboflow"], ds["roboflow"], "v2 run_manifest.json")
        rec(f"{s}_version", ds["version"], str(ds["version"]), "v2 run_manifest.json")
        rec(f"{s}_licence", ds["license"], ds["license"], "v2 run_manifest.json")

    # what source-A grade 0 actually is
    folders = ["Tooth Discoloration_Tooth_Discoloration", "Mouth Ulcer_Mouth_Ulcer",
               "Caries_caries", "Gingivitis", "Calculus", "hypodontia"]
    names = [re.sub(r"^(train|valid|test)_", "", f) for f in d["filename"].astype(str)[c]]
    sub = []
    for n, s in zip(names, src):
        if s != "A":
            sub.append("source B")
            continue
        sub.append(next((f.split("_")[0].lower() for f in folders if n.startswith(f)), "unknown"))
    sub = np.array(sub)
    rows = []
    for k in ["caries", "calculus", "mouth ulcer", "tooth discoloration", "hypodontia", "gingivitis"]:
        m = sub == k
        rows.append({"Source A class folder": k, "Images": int(m.sum()),
                     "Mapped grade": "G1" if k == "gingivitis" else "G0"})
        rec(f"A_folder_{k.replace(' ', '_')}", int(m.sum()), f"{int(m.sum()):,}",
            "v2 oof filenames")
    write(pd.DataFrame(rows), "S_sourceA_composition")

    # corpus H
    lab = json.loads((ROOT / "ext_probe/labels_summary.json").read_text())
    diag = json.loads((ROOT / "ext_probe/label_diagnosis.json").read_text())
    grp = json.loads((ROOT / "ext_probe/image_groups_summary.json").read_text())
    rec("H_label_files", lab["n_label_files"], f"{lab['n_label_files']:,}", "labels_summary.json")
    rec("H_images_labelled", lab["n_labelled"], f"{lab['n_labelled']:,}", "labels_summary.json")
    rec("H_images_empty", lab["n_excluded_empty"], f"{lab['n_excluded_empty']:,}",
        "labels_summary.json")
    rec("H_caption_checked", lab["mapping_check_n"], f"{lab['mapping_check_n']:,}",
        "labels_summary.json")
    rec("H_caption_agree", lab["mapping_check_agree"], f"{lab['mapping_check_agree']:,}",
        "labels_summary.json")
    rec("H_caption_rate", lab["mapping_agreement_rate"],
        f"{100*lab['mapping_agreement_rate']:.1f}%", "labels_summary.json")
    rec("H_firstpass_rate", diag["conventions"]["A_offset2"]["rate"],
        f"{100*diag['conventions']['A_offset2']['rate']:.1f}%", "label_diagnosis.json")
    rec("H_altconv_rate", diag["conventions"]["B_offset0"]["rate"],
        f"{100*diag['conventions']['B_offset0']['rate']:.1f}%", "label_diagnosis.json")
    rec("H_groups", grp["n_groups"], f"{grp['n_groups']:,}", "image_groups_summary.json")
    rec("H_merged_groups", grp["n_merged_groups"], str(grp["n_merged_groups"]),
        "image_groups_summary.json")
    for sp, v in lab["by_split"].items():
        rec(f"H_split_{sp}", v, f"{v:,}", "labels_summary.json")
    mm = {int(k): v for k, v in lab["max_mgi_distribution"].items()}
    for k, v in mm.items():
        rec(f"H_img_maxmgi{k}", v, f"{v:,}", "labels_summary.json")

    d2, c2 = load_oof("s2", "full")
    y2 = d2["labels"].astype(int)[c2]
    rec("H_teeth", int(len(y2)), f"{len(y2):,}", "v3 oof_full.npz")
    for k in range(5):
        rec(f"H_teeth_mgi{k}", int((y2 == k).sum()), f"{int((y2 == k).sum()):,}",
            "v3 oof labels")
        rec(f"H_teeth_mgi{k}_pct", float(100 * (y2 == k).mean()),
            f"{100*(y2 == k).mean():.1f}%", "v3 oof labels")

    rows = [
        {"Corpus": "A", "Identifier": f"{NUM['A_roboflow']['text']} v{NUM['A_version']['text']}",
         "Unit": "image", "N": NUM["A_n"]["text"], "Label source": "Roboflow folder name",
         "Grades": f"G0 {NUM['A_G0']['text']}; G1 {NUM['A_G1']['text']}; G2 {NUM['A_G2']['text']}",
         "Licence": NUM["A_licence"]["text"]},
        {"Corpus": "B", "Identifier": f"{NUM['B_roboflow']['text']} v{NUM['B_version']['text']}",
         "Unit": "image", "N": NUM["B_n"]["text"], "Label source": "Roboflow multiclass label",
         "Grades": f"G0 {NUM['B_G0']['text']}; G1 {NUM['B_G1']['text']}; G2 {NUM['B_G2']['text']}",
         "Licence": NUM["B_licence"]["text"]},
        {"Corpus": "H", "Identifier": "Mendeley Data doi:10.17632/3253gj88rr.1",
         "Unit": "tooth", "N": f"{NUM['H_teeth']['text']} teeth / {NUM['H_images_labelled']['text']} images",
         "Label source": "Modified Gingival Index, three periodontists",
         "Grades": "; ".join(f"MGI {k} {NUM[f'H_teeth_mgi{k}']['text']}" for k in range(5)),
         "Licence": "CC BY 4.0"},
    ]
    write(pd.DataFrame(rows), "T1_corpora")


# ═════════════════════════════════════════════════════════════════════════════
def gating_and_leakage():
    ov = json.loads((ROOT / "ext_probe/overlap.json").read_text())
    ver = json.loads((ROOT / "ext_probe/overlap_verified.json").read_text())
    liu = json.loads((ROOT / "external_validation/liu2024_oral_screening/overlap_check.json")
                     .read_text())
    rec("gate_n_external", ov["n_external"], f"{ov['n_external']:,}", "overlap.json")
    rec("gate_n_training", ov["n_training"], f"{ov['n_training']:,}", "overlap.json")
    rec("gate_dhash_dup", ov["n_duplicate"], str(ov["n_duplicate"]), "overlap.json")
    rec("gate_dhash_near", ov["n_near_duplicate"], str(ov["n_near_duplicate"]), "overlap.json")
    rec("gate_dhash_median", ov["median_distance"], f"{ov['median_distance']:.0f}", "overlap.json")
    rec("gate_dup_thr", ov["dup_threshold"], str(ov["dup_threshold"]), "overlap.json")
    rec("gate_near_thr", ov["near_threshold"], str(ov["near_threshold"]), "overlap.json")
    rec("gate_pixel_dup", ver["n_pixel_duplicates"], str(ver["n_pixel_duplicates"]),
        "overlap_verified.json")
    rec("gate_corr_thr", ver["corr_threshold_for_duplicate"],
        f"{ver['corr_threshold_for_duplicate']:.2f}", "overlap_verified.json")
    rec("gate_corr_max", float(ver["pixel_corr_percentiles"]["100"]),
        f"{float(ver['pixel_corr_percentiles']['100']):.3f}", "overlap_verified.json")
    rec("gate_corr_median", float(ver["pixel_corr_percentiles"]["50"]),
        f"{float(ver['pixel_corr_percentiles']['50']):.3f}", "overlap_verified.json")
    rec("gate_null_max", ver["null_random_pair_corr"]["max"],
        f"{ver['null_random_pair_corr']['max']:.3f}", "overlap_verified.json")
    rec("gate_null_n", ver["null_random_pair_corr"]["n"],
        str(ver["null_random_pair_corr"]["n"]), "overlap_verified.json")
    liu_over = liu["n_duplicates"] + liu["n_near_duplicates"]
    rec("liu_n", liu["n_external"], str(liu["n_external"]), "liu overlap_check.json")
    rec("liu_dup", liu["n_duplicates"], str(liu["n_duplicates"]), "liu overlap_check.json")
    rec("liu_near", liu["n_near_duplicates"], str(liu["n_near_duplicates"]),
        "liu overlap_check.json")
    rec("liu_overlap_pct", 100 * liu_over / liu["n_external"],
        f"{100*liu_over/liu['n_external']:.1f}%", "liu overlap_check.json")

    # leakage in the original pipeline, recomputed from its own split code and saved arrays
    rows_a = list(csv.DictReader((ROOT / "provenance/Mendeley_Gingivitis__labels.csv")
                                 .open(encoding="utf-8")))
    base = lambda fn: fn.split("_jpg.rf.")[0]
    idx = np.random.RandomState(42).permutation(len(rows_a)).tolist()
    n_tr, n_v = int(len(rows_a) * 0.70), int(len(rows_a) * 0.15)
    tr = [rows_a[i] for i in idx[:n_tr]]
    va = [rows_a[i] for i in idx[n_tr:n_tr + n_v]]
    te = [rows_a[i] for i in idx[n_tr + n_v:]]
    tb = {base(r["filename"]) for r in tr}
    leak_v = sum(base(r["filename"]) in tb for r in va)
    leak_t = sum(base(r["filename"]) in tb for r in te)
    groups = Counter(base(r["filename"]) for r in rows_a)
    rec("leak_A_rows", len(rows_a), f"{len(rows_a):,}", "provenance labels.csv")
    rec("leak_A_sources", len(groups), f"{len(groups):,}", "provenance labels.csv")
    rec("leak_A_tripled", sum(1 for v in groups.values() if v > 1),
        str(sum(1 for v in groups.values() if v > 1)), "provenance labels.csv")
    rec("leak_val_n", leak_v, str(leak_v), "v1 split replay")
    rec("leak_val_den", len(va), str(len(va)), "v1 split replay")
    rec("leak_val_pct", 100 * leak_v / len(va), f"{100*leak_v/len(va):.1f}%", "v1 split replay")
    rec("leak_test_n", leak_t, str(leak_t), "v1 split replay")
    rec("leak_test_pct", 100 * leak_t / len(te), f"{100*leak_t/len(te):.1f}%", "v1 split replay")

    v1v = np.load(ROOT / "study3_results/study3/metrics/val_results.npz")
    v1t = np.load(ROOT / "study3_results/study3/metrics/test_results.npz")
    nA = len(va)
    shared = int(np.array_equal(v1v["labels"][nA:], v1t["labels"][nA:])) * (len(v1t["labels"]) - nA)
    rec("leak_shared_n", shared, str(shared), "v1 val/test npz")
    rec("leak_shared_den", len(v1t["labels"]), str(len(v1t["labels"])), "v1 val/test npz")
    rec("leak_shared_pct", 100 * shared / len(v1t["labels"]),
        f"{100*shared/len(v1t['labels']):.1f}%", "v1 val/test npz")
    # original conformal: quantile fitted and coverage scored on the same rows
    rec("leak_conformal_pct", 100.0, "100%", "study3_gingtransnet.py table3 code path")

    def v1_probs(npz):
        return 1 / (1 + np.exp(-npz["logits"]))
    p = v1_probs(v1t)
    lab_t = v1t["labels"].astype(int)
    pm = np.stack([1 - p[:, 0], p[:, 0] - p[:, 1], p[:, 1]], 1).clip(0, 1)
    pm /= pm.sum(1, keepdims=True)
    rec("v1_mild_auc", auc((lab_t == 1).astype(int), pm[:, 1]),
        f3(auc((lab_t == 1).astype(int), pm[:, 1])), "v1 test_results.npz")
    srcB = np.zeros(len(lab_t), bool)
    srcB[nA:] = True
    rec("v1_G2_pooled", auc((lab_t == 2).astype(int), p[:, 1]),
        f3(auc((lab_t == 2).astype(int), p[:, 1])), "v1 test_results.npz")
    rec("v1_G2_within_B", auc((lab_t[srcB] == 2).astype(int), p[srcB, 1]),
        f3(auc((lab_t[srcB] == 2).astype(int), p[srcB, 1])), "v1 test_results.npz")
    rec("v1_source_auc", auc(srcB.astype(int), p[:, 1]), f3(auc(srcB.astype(int), p[:, 1])),
        "v1 test_results.npz")

    rows = [
        {"Route": "Augmented copies of training images inside validation",
         "Affected": f"{leak_v}/{len(va)}", "Percent": NUM["leak_val_pct"]["text"],
         "Closed by": "Splitting grouped by source image"},
        {"Route": "Augmented copies of training images inside test",
         "Affected": f"{leak_t}/{len(te)}", "Percent": NUM["leak_test_pct"]["text"],
         "Closed by": "Splitting grouped by source image"},
        {"Route": "Validation rows reused as test rows",
         "Affected": f"{shared}/{len(v1t['labels'])}", "Percent": NUM["leak_shared_pct"]["text"],
         "Closed by": "Four mutually disjoint partitions"},
        {"Route": "Conformal quantile fitted and scored on the same rows",
         "Affected": "all calibration rows", "Percent": NUM["leak_conformal_pct"]["text"],
         "Closed by": "Separate calibration partition"},
        {"Route": "Earlier external set overlapping the training corpora",
         "Affected": f"{liu_over}/{liu['n_external']}", "Percent": NUM["liu_overlap_pct"]["text"],
         "Closed by": "Independence gate; set withdrawn"},
    ]
    write(pd.DataFrame(rows), "S_leakage_taxonomy")
    write(pd.DataFrame([
        {"Check": "dHash duplicates (<= %s of 64 bits)" % NUM["gate_dup_thr"]["text"],
         "Result": NUM["gate_dhash_dup"]["text"]},
        {"Check": "dHash near-duplicates (%s-%s bits)" % (int(NUM["gate_dup_thr"]["value"]) + 1,
                                                        NUM["gate_near_thr"]["text"]),
         "Result": NUM["gate_dhash_near"]["text"]},
        {"Check": "Median nearest-neighbour Hamming distance", "Result": NUM["gate_dhash_median"]["text"]},
        {"Check": "Pixel-level duplicates (correlation >= %s)" % NUM["gate_corr_thr"]["text"],
         "Result": NUM["gate_pixel_dup"]["text"]},
        {"Check": "Maximum correlation to nearest training image", "Result": NUM["gate_corr_max"]["text"]},
        {"Check": "Maximum correlation, random image pairs (n=%s)" % NUM["gate_null_n"]["text"],
         "Result": NUM["gate_null_max"]["text"]},
    ]), "S_independence_gate")
    write(pd.DataFrame([
        {"Candidate annotation convention": "Tooth grade = class - 2, MGI 0-3 counted",
         "Caption agreement": NUM["H_firstpass_rate"]["text"]},
        {"Candidate annotation convention": "Tooth grade = class, no jaw boxes",
         "Caption agreement": NUM["H_altconv_rate"]["text"]},
        {"Candidate annotation convention": "Tooth grade = class - 2, MGI 0-4 counted (adopted)",
         "Caption agreement": f"{NUM['H_caption_rate']['text']} "
                              f"({NUM['H_caption_agree']['text']}/{NUM['H_caption_checked']['text']})"},
    ]), "S_label_provenance")


# ═════════════════════════════════════════════════════════════════════════════
def perf_block(y, P, K, names, prefix, src_label, groups=None):
    pred = P.argmax(1)
    out = {}
    aucs = []
    for k in range(K):
        yk = (y == k).astype(int)
        if len(set(yk.tolist())) < 2:
            continue
        a = auc(yk, P[:, k])
        lo, hi = boot(auc, yk, P[:, k], groups=groups)
        rec(f"{prefix}_auc_{k}", a, ci_text(a, lo, hi), src_label)
        aucs.append(a)
    rec(f"{prefix}_macro_auc", float(np.mean(aucs)), f3(np.mean(aucs)), src_label)
    q = qwk(y, pred)
    lo, hi = boot(qwk, y, pred, groups=groups)
    rec(f"{prefix}_qwk", q, ci_text(q, lo, hi), src_label)
    rec(f"{prefix}_qwk_lo", lo, f3(lo), src_label)
    rec(f"{prefix}_qwk_hi", hi, f3(hi), src_label)
    rec(f"{prefix}_mcc", matthews_corrcoef(y, pred), f3(matthews_corrcoef(y, pred)), src_label)
    rec(f"{prefix}_acc", float((y == pred).mean()), f3((y == pred).mean()), src_label)
    rec(f"{prefix}_mae", float(np.abs(y - pred).mean()), f3(np.abs(y - pred).mean()), src_label)
    rec(f"{prefix}_within1", float((np.abs(y - pred) <= 1).mean()),
        f"{100*(np.abs(y - pred) <= 1).mean():.1f}%", src_label)
    return pred


def study1():
    src_label = "v2_results/oof_*.npz"
    d, c = load_oof("s1", "full")
    y = d["labels"].astype(int)[c]
    P = d["probs"][c]
    src = d["source"].astype(str)[c]
    grp = d["group"].astype(str)[c]
    pred = perf_block(y, P, 3, G_NAME, "s1", src_label, groups=grp)
    yb = (y > 0).astype(int)
    sany = P[:, 1] + P[:, 2]
    a = auc(yb, sany)
    lo, hi = boot(auc, yb, sany, groups=grp)
    rec("s1_any_auc", a, ci_text(a, lo, hi), src_label)
    for s in ("A", "B"):
        m = src == s
        a = auc(yb[m], sany[m])
        lo, hi = boot(auc, yb[m], sany[m], groups=grp[m])
        rec(f"s1_any_auc_{s}", a, ci_text(a, lo, hi), src_label)
        q = qwk(y[m], pred[m])
        rec(f"s1_qwk_{s}", q, f3(q), src_label)
        rec(f"s1_mcc_{s}", matthews_corrcoef(y[m], pred[m]), f3(matthews_corrcoef(y[m], pred[m])),
            src_label)
    g2 = (y == 2).astype(int)
    a = auc(g2, P[:, 2])
    lo, hi = boot(auc, g2, P[:, 2], groups=grp)
    rec("s1_g2_pooled", a, ci_text(a, lo, hi), src_label)
    mB = src == "B"
    a = auc(g2[mB], P[mB, 2])
    lo, hi = boot(auc, g2[mB], P[mB, 2], groups=grp[mB])
    rec("s1_g2_within_B", a, ci_text(a, lo, hi), src_label)
    sb = (src == "B").astype(int)
    a = auc(sb, P[:, 2])
    lo, hi = boot(auc, sb, P[:, 2], groups=grp)
    rec("s1_source_auc", a, ci_text(a, lo, hi), src_label)

    rows = []
    for lab, m in (("All images", np.ones(len(y), bool)), ("Corpus A", src == "A"),
                   ("Corpus B", src == "B")):
        r = {"Stratum": lab, "N": int(m.sum())}
        r["Any-inflammation AUC"] = NUM["s1_any_auc" if lab == "All images" else
                                        f"s1_any_auc_{lab[-1]}"]["text"]
        r["QWK"] = NUM["s1_qwk"]["text"] if lab == "All images" else NUM[f"s1_qwk_{lab[-1]}"]["text"]
        r["MCC"] = NUM["s1_mcc"]["text"] if lab == "All images" else NUM[f"s1_mcc_{lab[-1]}"]["text"]
        rows.append(r)
    write(pd.DataFrame(rows), "T3_study1_performance")
    write(pd.DataFrame([
        {"Quantity": "G2 one-vs-rest AUC, pooled over both corpora", "Value": NUM["s1_g2_pooled"]["text"]},
        {"Quantity": "G2 one-vs-rest AUC, within corpus B only", "Value": NUM["s1_g2_within_B"]["text"]},
        {"Quantity": "Same score used to separate corpus B from A", "Value": NUM["s1_source_auc"]["text"]},
    ]), "T4_study1_source_decomposition")

    # grade-0 constituents: fraction called inflamed
    folders = ["Tooth Discoloration_Tooth_Discoloration", "Mouth Ulcer_Mouth_Ulcer",
               "Caries_caries", "Gingivitis", "Calculus", "hypodontia"]
    names = [re.sub(r"^(train|valid|test)_", "", f) for f in d["filename"].astype(str)[c]]
    sub = np.array(["healthy (corpus B)" if s == "B" else
                    next((f.split("_")[0].lower() for f in folders if n.startswith(f)), "unknown")
                    for n, s in zip(names, src)])
    rows = []
    for k in ["caries", "calculus", "mouth ulcer", "tooth discoloration", "hypodontia",
              "healthy (corpus B)"]:
        m = (sub == k) & (y == 0)
        fp = float((pred[m] > 0).mean())
        rows.append({"Grade-0 constituent": k, "N": int(m.sum()),
                     "Called inflamed": f"{100*fp:.1f}%",
                     "Mean P(any inflammation)": f3(sany[m].mean())})
        rec(f"s1_fp_{k.split(' ')[0]}", 100 * fp, f"{100*fp:.1f}%", src_label)
    write(pd.DataFrame(rows), "S_study1_grade0_constituents")

    # refit used for external validation
    rb = np.load(ROOT / "manuscript_data/ckpt_oof_full.npz", allow_pickle=True)
    cb = rb["covered"].astype(bool)
    Pr, yr = rb["probs"][cb], rb["labels"].astype(int)[cb]
    a = auc((yr > 0).astype(int), Pr[:, 1] + Pr[:, 2])
    rec("s1_refit_any_auc", a, f3(a), "manuscript_data/ckpt_oof_full.npz")
    rec("s1_refit_qwk", qwk(yr, Pr.argmax(1)), f3(qwk(yr, Pr.argmax(1))),
        "manuscript_data/ckpt_oof_full.npz")
    cfg = json.loads((ROOT / "manuscript_data/checkpoint_cfg.json").read_text())
    ep_refit = [v["best_epoch"] for v in cfg["study1_v2_ckpt"]["full"].values()]
    man1 = json.loads((ROOT / "v2_results/run_manifest.json").read_text(encoding="utf-8"))
    ep_rep = [f["best_epoch"] for f in man1["summary"]["arms"]["full"]["folds"]]
    rec("s1_epochs_reported", ep_rep, ", ".join(map(str, ep_rep)), "v2 run_manifest.json")
    rec("s1_epochs_refit", ep_refit, ", ".join(map(str, ep_refit)), "checkpoint_cfg.json")
    write(pd.DataFrame([
        {"Run": "Reported cross-validation run", "Selected epochs": NUM["s1_epochs_reported"]["text"],
         "Any-inflammation AUC": f3(NUM["s1_any_auc"]["value"]), "QWK": f3(NUM["s1_qwk"]["value"])},
        {"Run": "Checkpoint-saving refit (used externally)", "Selected epochs": NUM["s1_epochs_refit"]["text"],
         "Any-inflammation AUC": NUM["s1_refit_any_auc"]["text"], "QWK": NUM["s1_refit_qwk"]["text"]},
    ]), "S_study1_refit_reproducibility")
    return man1


def conformal_rows(man, arm, study, prefix):
    rows = []
    folds = man["summary"]["arms"][arm]["folds"]
    for a in sorted(folds[0]["conformal"]):
        covs = [f["conformal"][a]["coverage"] for f in folds]
        szs = [f["conformal"][a]["mean_set_size"] for f in folds]
        rows.append({"Study": study, "Alpha": a, "Target coverage": f"{1-float(a):.2f}",
                     "Empirical coverage, mean (SD)": f"{np.mean(covs):.3f} ({np.std(covs):.3f})",
                     "Mean set size": f"{np.mean(szs):.2f}"})
        key = a.replace(".", "")
        rec(f"{prefix}_conf_cov_{key}", float(np.mean(covs)), f"{np.mean(covs):.3f}",
            "run_manifest.json conformal")
        rec(f"{prefix}_conf_size_{key}", float(np.mean(szs)), f"{np.mean(szs):.2f}",
            "run_manifest.json conformal")
    return rows


def ablation(study, K):
    base = {"s1": "v2_results", "s2": "v3_results"}[study]
    rng = np.random.default_rng(SEED)
    dfull, cf = load_oof(study, "full")
    y = dfull["labels"].astype(int)[cf]
    Pf = dfull["probs"][cf]
    gkey = {"s1": "group", "s2": "image_stem"}[study]      # cluster = source image
    grp = dfull[gkey].astype(str)[cf]
    rows = []
    for arm in ARMS:
        da, ca = load_oof(study, arm)
        assert np.array_equal(da["labels"].astype(int)[ca], y), "arms must share rows"
        Pa = da["probs"][ca]
        pa = Pa.argmax(1)
        aucs = [auc((y == k).astype(int), Pa[:, k]) for k in range(K)
                if len(set((y == k).astype(int).tolist())) == 2]
        q = qwk(y, pa)
        lo, hi = boot(qwk, y, pa, groups=grp)
        rec(f"{study}_abl_{arm}_qwk", q, ci_text(q, lo, hi), f"{base}/oof_{arm}.npz")
        rec(f"{study}_abl_{arm}_qwk_lo", lo, f3(lo), f"{base}/oof_{arm}.npz")
        rec(f"{study}_abl_{arm}_qwk_hi", hi, f3(hi), f"{base}/oof_{arm}.npz")
        rec(f"{study}_abl_{arm}_macro", float(np.mean(aucs)), f3(np.mean(aucs)), f"{base}/oof_{arm}.npz")
        rec(f"{study}_abl_{arm}_qwk_thr", qwk(y, thr_rule(Pa)), f3(qwk(y, thr_rule(Pa))),
            f"{base}/oof_{arm}.npz")
        row = {"Study": {"s1": "Study 1 folder labels", "s2": "Study 2 examiner MGI"}[study],
               "Arm": ARM_NAME[arm], "Macro AUC": f3(np.mean(aucs)), "QWK": ci_text(q, lo, hi),
               "MCC": f3(matthews_corrcoef(y, pa))}
        if arm != "full":
            diffs = []
            for _ in range(PAIRED_N):
                i = cluster_resample(grp, rng)
                if len(set(y[i].tolist())) < 2:
                    continue
                diffs.append(qwk(y[i], Pf[i].argmax(1)) - qwk(y[i], Pa[i].argmax(1)))
            diffs = np.array(diffs)
            dm = float(qwk(y, Pf.argmax(1)) - q)
            dlo, dhi = (float(x) for x in np.percentile(diffs, [2.5, 97.5]))
            txt = f"{dm:+.3f} (95% CI {dlo:+.3f} to {dhi:+.3f})"
            rec(f"{study}_paired_{arm}", dm, txt, "paired bootstrap on oof arrays")
            rec(f"{study}_paired_{arm}_lo", dlo, f"{dlo:+.3f}", "paired bootstrap")
            rec(f"{study}_paired_{arm}_hi", dhi, f"{dhi:+.3f}", "paired bootstrap")
            row["Full minus arm, paired dQWK"] = txt
        else:
            row["Full minus arm, paired dQWK"] = "reference"
        rows.append(row)
    return rows


def external():
    rows = list(csv.DictReader((ROOT / "ext_probe/external_predictions.csv").open(encoding="utf-8")))
    m = json.loads((ROOT / "ext_probe/ext_metrics.json").read_text())
    grade = np.array([int(r["grade"]) for r in rows])
    maxm = np.array([int(r["max_mgi"]) for r in rows])
    meanm = np.array([float(r["mean_mgi"]) for r in rows])
    psev = np.array([float(r["p_severe"]) for r in rows])
    pany = np.array([float(r["p_any_inflammation"]) for r in rows])
    rec("ext_n", len(rows), f"{len(rows):,}", "external_predictions.csv")
    rec("ext_models", m["n_models_ensembled"], str(m["n_models_ensembled"]), "ext_metrics.json")
    mask = np.isin(grade, [1, 2])
    yb = (grade[mask] == 2).astype(int)
    a = auc(yb, psev[mask])
    lo, hi = boot(auc, yb, psev[mask])
    assert abs(a - m["severity_auc_G1_vs_G2"]) < 1e-3, "external AUC disagrees with ext_metrics.json"
    rec("ext_sev_auc", a, ci_text(a, lo, hi), "external_predictions.csv")
    rec("ext_n_G1", int((yb == 0).sum()), str(int((yb == 0).sum())), "external_predictions.csv")
    rec("ext_n_G2", int((yb == 1).sum()), str(int((yb == 1).sum())), "external_predictions.csv")
    rho, p = spearmanr(psev, maxm)
    assert abs(rho - m["spearman_sev_vs_max_mgi"]["rho"]) < 1e-3
    rec("ext_rho_max", float(rho), f3(rho), "external_predictions.csv")
    rec("ext_rho_max_p", float(p), f"{p:.2f}", "external_predictions.csv")
    rho2, p2 = spearmanr(psev, meanm)
    rec("ext_rho_mean", float(rho2), f3(rho2), "external_predictions.csv")
    rec("ext_rho_mean_p", float(p2), f"{p2:.2f}", "external_predictions.csv")
    det = float((pany > 0.5).mean())
    rec("ext_detect", 100 * det, f"{100*det:.1f}%", "external_predictions.csv")
    out_rows = []
    for k in sorted(set(maxm.tolist())):
        sel = psev[maxm == k]
        lo_, hi_ = boot(lambda z: z.mean(), sel)
        rec(f"ext_psev_mgi{k}", float(sel.mean()), f"{sel.mean():.3f}", "external_predictions.csv")
        out_rows.append({"Worst tooth MGI in image": k, "Images": int((maxm == k).sum()),
                         "Mean predicted P(severe)": ci_text(float(sel.mean()), lo_, hi_)})
    write(pd.DataFrame(out_rows), "S_external_psevere_by_mgi")
    write(pd.DataFrame([
        {"Measure": "Images evaluated", "Value": NUM["ext_n"]["text"]},
        {"Measure": "Severity AUC, MGI 1-2 vs MGI 3-4 (n %s vs %s)" % (NUM["ext_n_G1"]["text"], NUM["ext_n_G2"]["text"]),
         "Value": NUM["ext_sev_auc"]["text"]},
        {"Measure": "Spearman rho, P(severe) vs worst-tooth MGI",
         "Value": f"{NUM['ext_rho_max']['text']} (p = {NUM['ext_rho_max_p']['text']})"},
        {"Measure": "Spearman rho, P(severe) vs mean MGI",
         "Value": f"{NUM['ext_rho_mean']['text']} (p = {NUM['ext_rho_mean_p']['text']})"},
        {"Measure": "Images called inflamed at P > 0.5 (all truly inflamed)", "Value": NUM["ext_detect"]["text"]},
    ]), "T5_external_validation")


def study2():
    src_label = "v3_results/oof_*.npz"
    d, c = load_oof("s2", "full")
    y = d["labels"].astype(int)[c]
    P = d["probs"][c]
    fold = d["fold"].astype(int)[c]
    grp = d["image_stem"].astype(str)[c]
    pred = perf_block(y, P, 5, MGI_NAME, "s2", src_label, groups=grp)
    rows = [{"Grade": MGI_NAME[k], "One-vs-rest AUC": NUM[f"s2_auc_{k}"]["text"]} for k in range(5)]
    write(pd.DataFrame(rows + [
        {"Grade": "Macro AUC", "One-vs-rest AUC": NUM["s2_macro_auc"]["text"]},
        {"Grade": "QWK", "One-vs-rest AUC": NUM["s2_qwk"]["text"]},
        {"Grade": "MCC", "One-vs-rest AUC": NUM["s2_mcc"]["text"]},
        {"Grade": "Exact accuracy", "One-vs-rest AUC": NUM["s2_acc"]["text"]},
        {"Grade": "Within one grade", "One-vs-rest AUC": NUM["s2_within1"]["text"]},
        {"Grade": "Ordinal MAE", "One-vs-rest AUC": NUM["s2_mae"]["text"]},
    ]).rename(columns={"Grade": "Measure", "One-vs-rest AUC": "Value"}), "T6_study2_performance")

    pr, rc, f1, sup = precision_recall_fscore_support(y, pred, labels=list(range(5)), zero_division=0)
    rows = []
    for k in range(5):
        lo, hi = boot(lambda a, b, kk=k: (b[a == kk] == kk).mean() if (a == kk).any() else np.nan,
                      y, pred, groups=grp)
        rec(f"s2_recall_{k}", float(rc[k]), ci_text(rc[k], lo, hi), src_label)
        rec(f"s2_precision_{k}", float(pr[k]), f3(pr[k]), src_label)
        rows.append({"Grade": MGI_NAME[k], "Teeth": int(sup[k]), "Precision": f3(pr[k]),
                     "Recall": NUM[f"s2_recall_{k}"]["text"], "F1": f3(f1[k])})
    write(pd.DataFrame(rows), "T7_study2_per_grade")

    exp_grade = (P * np.arange(5)).sum(1)
    for k in range(5):
        rec(f"s2_expgrade_{k}", float(exp_grade[y == k].mean()), f"{exp_grade[y == k].mean():.2f}",
            src_label)
    cm = confusion_matrix(y, pred, labels=list(range(5)))
    write(pd.DataFrame(cm, columns=[f"Predicted {MGI_NAME[k]}" for k in range(5)])
          .assign(**{"True grade": [MGI_NAME[k] for k in range(5)]})
          [["True grade"] + [f"Predicted {MGI_NAME[k]}" for k in range(5)]], "S_study2_confusion")
    fq = [qwk(y[fold == k], pred[fold == k]) for k in sorted(set(fold.tolist()))]
    rec("s2_fold_qwk_min", float(min(fq)), f3(min(fq)), src_label)
    rec("s2_fold_qwk_max", float(max(fq)), f3(max(fq)), src_label)
    write(pd.DataFrame([{"Fold": k, "Teeth": int((fold == k).sum()), "QWK": f3(v)}
                        for k, v in zip(sorted(set(fold.tolist())), fq)]), "S_study2_fold_qwk")

    conf = P.max(1)
    correct = (pred == y).astype(float)
    bins = np.linspace(0, 1, 11)
    ece = 0.0
    for b in range(10):
        m = (conf > bins[b]) & (conf <= bins[b + 1])
        if m.any():
            ece += m.mean() * abs(correct[m].mean() - conf[m].mean())
    rec("s2_ece", float(ece), f3(ece), src_label)
    order = np.argsort(-conf)
    half = order[: len(order) // 2]
    rec("s2_mae_top50", float(np.abs(y[half] - pred[half]).mean()),
        f3(np.abs(y[half] - pred[half]).mean()), src_label)
    rec("s2_within1_top50", float((np.abs(y[half] - pred[half]) <= 1).mean()),
        f"{100*(np.abs(y[half] - pred[half]) <= 1).mean():.1f}%", src_label)


def gradcam():
    v2 = json.loads((ROOT / "ext_probe/vis4.json").read_text())
    v3 = json.loads((ROOT / "ext_probe/v3_vis_summary.json").read_text())
    rows = []
    sinks = []
    for e in v2["cam_localisation"]:
        sinks.append(e["sink_fraction_top_patch"])
        rows.append({"Model": "Study 1 (whole image)", "Example": e["filename"],
                     "True worst MGI": e["max_mgi"],
                     "Attribution inside MGI>=2 teeth": "n/a" if e["cam_inside_inflamed_boxes"] != e["cam_inside_inflamed_boxes"] else f3(e["cam_inside_inflamed_boxes"]),
                     "Attribution outside": f3(e["cam_outside"]),
                     "Top-patch share of raw map": f"{100*e['sink_fraction_top_patch']:.1f}%"})
    rec("cam_v2_sink_max", 100 * max(sinks), f"{100*max(sinks):.1f}%", "vis4.json")
    pairs = [(e["cam_inside_inflamed_boxes"], e["cam_outside"]) for e in v2["cam_localisation"]
             if e["cam_inside_inflamed_boxes"] == e["cam_inside_inflamed_boxes"]]
    rec("cam_v2_max_absdiff", max(abs(a - b) for a, b in pairs),
        f3(max(abs(a - b) for a, b in pairs)), "vis4.json")
    s3 = [e["sink_fraction_top_patch"] for e in v3["examples"]]
    for e in v3["examples"]:
        rows.append({"Model": "Study 2 (tooth crop)", "Example": e["tooth_id"],
                     "True worst MGI": e["true_mgi"], "Attribution inside MGI>=2 teeth": "n/a",
                     "Attribution outside": "n/a",
                     "Top-patch share of raw map": f"{100*e['sink_fraction_top_patch']:.1f}%"})
    rec("cam_v3_sink_min", 100 * min(s3), f"{100*min(s3):.0f}%", "v3_vis_summary.json")
    rec("cam_v3_sink_max", 100 * max(s3), f"{100*max(s3):.0f}%", "v3_vis_summary.json")
    write(pd.DataFrame(rows), "S_gradcam_quantification")


def hyperparameters():
    cfg = json.loads((ROOT / "manuscript_data/checkpoint_cfg.json").read_text())
    c1 = next(iter(cfg["study1_v2_ckpt"]["full"].values()))["cfg"]
    c2 = next(iter(cfg["study2_v3"]["full"].values()))["cfg"]
    s2_epochs = {arm: [v["best_epoch"] for v in folds.values()]
                 for arm, folds in cfg["study2_v3"].items()}
    for arm, eps in s2_epochs.items():
        rec(f"s2_epochs_{arm}", eps, ", ".join(map(str, eps)), "checkpoint_cfg.json")

    v2 = "gingtransnet_v2.py"
    v3 = "gingtransnet_v3.py"
    H = {
        "image_size": src_regex(v2, r"IMAGE_SIZE\s*=\s*(\d+)", "image_size"),
        "patch": src_regex(v2, r"PATCH_SIZE\s*=\s*(\d+)", "patch"),
        "crop_margin": src_regex(v3, r"CROP_MARGIN\s*=\s*([\d.]+)", "crop_margin"),
        "heads": src_regex(v2, r"nhead=(\d+)", "heads"),
        "ff_mult": src_regex(v2, r"dim_feedforward=D \* (\d+)", "ff"),
        "dropout": src_regex(v2, r"dropout=([\d.]+), batch_first", "dropout"),
        "cycles": src_regex(v2, r"for _ in range\((\d+)\):\s*\n\s*blocks\.extend", "cycles"),
        "d_state": src_regex(v2, r"def __init__\(self, d, d_state=(\d+)\)", "d_state"),
        "moco_m": src_regex(v2, r'cfg\.get\("moco_m", ([\d.]+)\)', "moco_m"),
        "tau": src_regex(v2, r"def moco_contrastive_loss\(q, k_plus, queue, tau=([\d.]+)\)", "tau"),
        "queue": src_regex(v2, r'cfg\.get\("moco_queue_size", (\d+)\)', "queue"),
        "proj": src_regex(v2, r"self\.img_proj = nn\.Linear\(D, (\d+)\)", "proj"),
        "wd": src_regex(v2, r'"weight_decay": ([\d.]+)\}', "wd"),
        "eta_min": src_regex(v2, r"eta_min=([\de.-]+)", "eta_min"),
        "clip": src_regex(v2, r"clip_grad_norm_\(model\.parameters\(\), ([\d.]+)\)", "clip"),
        "delta_init": src_regex(v2, r"torch\.full\(\(max\(K - 2, 1\),\), ([\d.]+)\)", "delta"),
        "soft_alpha": src_regex(v2, r"def soft_label_risk_loss\(risk_pred, y_hard, teacher_prob, alpha=([\d.]+)\)", "alpha"),
        "teacher": src_regex(v2, r"\(lbl >= 1\)\.float\(\) \* ([\d.]+)\)", "teacher"),
        "gpu1": src_regex(v2, r'gpu="([A-Z0-9-]+)", timeout=60 \* 60 \* 10', "gpu1"),
        "gpu2": src_regex(v3, r'gpu="([A-Z0-9-]+)", timeout=60 \* 60 \* 8', "gpu2"),
        "dup_corr": src_regex(v3, r"C\[a\] >= ([\d.]+)\)", "dup_corr"),
        "rrc_scale": src_regex(v2, r"RandomResizedCrop\(IMAGE_SIZE, IMAGE_SIZE, scale=\(([\d., ]+)\)", "rrc"),
        "ssr": src_regex(v3, r"ShiftScaleRotate\(([\d., ]+), p=", "ssr"),
    }
    for k, v in H.items():
        rec(f"hp_{k}", v, v, "training source code")
    for k, v in c1.items():
        rec(f"hp_s1_{k}", v, str(v), "checkpoint cfg (Study 1)")
    for k, v in c2.items():
        rec(f"hp_s2_{k}", v, str(v), "checkpoint cfg (Study 2)")

    rows = [
        ("Input", f"{H['image_size']}x{H['image_size']} RGB, patch {H['patch']}x{H['patch']}; "
                  f"tooth crop = box x {H['crop_margin']} (Study 2)", "same"),
        ("Spectral descriptor", "32-d per patch: hue cos/sin moments over 8 arcs + 8-bin S and V histograms", "same"),
        ("Trunk", f"{H['cycles']} cycles of axial attention, diagonal state-space block "
                  f"(state {H['d_state']}), Transformer layer ({H['heads']} heads, feed-forward "
                  f"{H['ff_mult']}x{c1['d_model']}, dropout {H['dropout']})", "same"),
        ("Embedding width", str(c1["d_model"]), str(c2["d_model"])),
        ("Ordinal head", "CORAL, K-1 decreasing thresholds, gap initialised softplus(%s)" % H["delta_init"],
         f"CORAL, K = {c2['K']}"),
        ("Contrastive branch", f"momentum {H['moco_m']}, queue {H['queue']}, projection {H['proj']}, "
                               f"temperature {H['tau']}, loss weight {c1['moco_w']}", "same"),
        ("Risk head", f"soft-label BCE (alpha {H['soft_alpha']}, teacher {H['teacher']}), weight {c1['risk_w']}", "same"),
        ("Optimiser", f"AdamW, lr {c1['lr']}, weight decay {H['wd']} (none on bias/norm/thresholds)",
         f"AdamW, lr {c2['lr']}"),
        ("Schedule", f"cosine annealing to {H['eta_min']}, bfloat16 autocast, gradient clip {H['clip']}", "same"),
        ("Batch size", str(c1["batch_size"]), str(c2["batch_size"])),
        ("Maximum epochs", str(c1["epochs"]), str(c2["epochs"])),
        ("Validation interval / patience", f"every {c1['eval_every']} epochs / {c1['patience']} rounds",
         f"every {c2['eval_every']} epochs / {c2['patience']} rounds"),
        ("Checkpoint selection", f"lowest inner-validation {c1['select_on']}", f"lowest inner-validation {c2['select_on']}"),
        ("Augmentation", f"random resized crop scale ({H['rrc_scale']}), brightness/contrast 0.2, "
                         "hue/sat/value 10/20/10, horizontal flip", f"shift/scale/rotate ({H['ssr']}), "
                         "brightness/contrast 0.2, hue/sat/value 10/20/10, horizontal flip"),
        ("Cross-validation", "stratified group 5-fold; inner 5-fold group split into fit/validation/calibration", "same"),
        ("Grouping unit", "source image (Roboflow augmentation copies merged)",
         f"source image; images correlating >= {H['dup_corr']} merged"),
        ("Seed / hardware", f"{c1['seed']} / {H['gpu1']}", f"{c2['seed']} / {H['gpu2']}"),
    ]
    write(pd.DataFrame(rows, columns=["Setting", "Study 1 (folder labels)", "Study 2 (examiner MGI)"]),
          "T2_training_configuration")


def main():
    rec("boot_n", BOOT_N, f"{BOOT_N:,}", "build_manuscript_data.py BOOT_N")
    rec("paired_n", PAIRED_N, f"{PAIRED_N:,}", "build_manuscript_data.py PAIRED_N")
    corpora()
    gating_and_leakage()
    man1 = study1()
    external()
    study2()
    man2 = json.loads((ROOT / "v3_results/run_manifest.json").read_text(encoding="utf-8"))
    write(pd.DataFrame(conformal_rows(man1, "full", "Study 1", "s1")
                       + conformal_rows(man2, "full", "Study 2", "s2")), "S_conformal")
    write(pd.DataFrame(ablation("s1", 3) + ablation("s2", 5)), "T8_ablation_both_regimes")
    write(pd.DataFrame([{"Study": s, "Arm": ARM_NAME[a],
                         "QWK argmax (primary)": f3(NUM[f"{st}_abl_{a}_qwk"]["value"]),
                         "QWK CORAL threshold rule": NUM[f"{st}_abl_{a}_qwk_thr"]["text"]}
                        for st, s in (("s1", "Study 1"), ("s2", "Study 2")) for a in ARMS]),
          "S_decision_rule_sensitivity")
    gradcam()
    hyperparameters()
    (OUT / "numbers.json").write_text(json.dumps(NUM, indent=1, default=str), encoding="utf-8")
    print(f"\n{len(NUM)} numbers -> manuscript_data/numbers.json")


if __name__ == "__main__":
    main()
