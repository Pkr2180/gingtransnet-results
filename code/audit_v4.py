"""Check the v4 passages of the built manuscript against v4_results/metrics.json.
Every number that apply_v4_to_manuscript.py claims must be recomputable from the saved
out-of-fold files; this script (1) recomputes QWK per arm/seed straight from the npz files
and compares with metrics.json, (2) checks the numbers appear in the .docx text."""
import json
import re
import sys
from pathlib import Path

import numpy as np
from docx import Document
from sklearn.metrics import cohen_kappa_score

ROOT = Path(__file__).parent
M = json.loads((ROOT / "v4_results" / "metrics.json").read_text(encoding="utf-8"))
doc = Document(ROOT / "manuscript_bmc" / "GingTransNet_BMC_Oral_Health_Manuscript.docx")
text = "\n".join([p.text for p in doc.paragraphs] + [c.text for t in doc.tables for r in t.rows for c in r.cells])
fails = []


def check(name, ok):
    print(("[PASS] " if ok else "[FAIL] ") + name)
    if not ok:
        fails.append(name)


for a in ("gt_full", "dino_ordinal", "dino_softmax", "convnext"):
    q = []
    for s in range(42, 47):
        f = ROOT / ("v3_results/oof_full.npz" if (a == "gt_full" and s == 42) else f"v4_results/oof/oof_{a}_s{s}.npz")
        d = np.load(f)
        q.append(cohen_kappa_score(d["labels"], d["probs"].argmax(1), weights="quadratic"))
    check(f"{a}: recomputed mean QWK {np.mean(q):.3f} equals metrics.json {M['summary'][a]['qwk'][0]:.3f}",
          abs(np.mean(q) - M["summary"][a]["qwk"][0]) < 1e-9)
    check(f"{a}: mean QWK {np.mean(q):.3f} printed in manuscript", f"{np.mean(q):.3f}" in text)
check("baseline table caption present", "Tooth-level MGI grading by the hybrid transformer and baselines" in text)
check("section 'Baseline models and repeated seeds' present", "Baseline models and repeated seeds" in text)
check("section 'Comparison with baseline models' present", "Comparison with baseline models" in text)
check("no 'Additional file 1' claim for baseline results",
      not re.search(r"ConvNeXt-Tiny \(Additional file 1\)", text))
check("seed-42 note present", "seed-42" in text)
print("\nResult\n------\n" + ("all checks passed" if not fails else f"{len(fails)} failed: {fails}"))
sys.exit(1 if fails else 0)
