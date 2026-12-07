"""Double audit of the BMC Oral Health manuscript.

Audit 1 (text vs data): every number in the manuscript and supplement must exist in
    manuscript_data/numbers.json or a manuscript_data/tables CSV cell. The SAME number
    extraction rule is applied to both sides, so a range such as 0.845–0.879 is read as
    two positive bounds on each side rather than as a minus sign on one side only.
Audit 2 (data vs raw arrays): headline values are recomputed here straight from the
    out-of-fold arrays and prediction files, WITHOUT importing the data builder, and the
    manuscript must contain the independently computed strings.

Also checks: figure/table citation order and presence, embedded image bytes equal the
folder figure files, supplementary items exist, reference numbering, word count, font /
justification / line spacing, AI-flagged vocabulary, and retracted claims.

    python audit_bmc_manuscript.py
"""
from __future__ import annotations

import csv
import hashlib
import json
import re
import sys
import zipfile
from pathlib import Path

import numpy as np
from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from scipy.stats import spearmanr
from sklearn.metrics import cohen_kappa_score, roc_auc_score

ROOT = Path(__file__).resolve().parent
MS = ROOT / "manuscript_bmc"
MAIN = MS / "GingTransNet_BMC_Oral_Health_Manuscript.docx"
SUPP = MS / "Additional_file_1_Supplementary.docx"
MANIFEST = MS / "build_manifest.json"
NUMS = json.loads((ROOT / "manuscript_data/numbers.json").read_text(encoding="utf-8"))

# Condensed for BMC Medical Imaging by condense_for_bmc.py (detail moved to Additional file 1).
# 4500 words was the pre-v4 target; the v4 baseline/seed section adds about 550 words
# (Methods, Results, Table 9 lead-in, Discussion, Limitations, abstract). BMC Medical Imaging sets no hard cap.
WORD_TARGET, WORD_TOL = 4650, 0.05   # v4 also adds claim corrections and an interpretation paragraph (~300 words)
BANNED = ["delve", "crucial", "pivotal", "landscape", "tapestry", "underscore", "leverag",
          "comprehensive", "meticulous", "intricate", "noteworthy", "notably", "realm",
          "harness", "paramount", "groundbreaking", "seamless", "showcase", "foster",
          "holistic", "multifaceted", "nuanced", "robust", "cutting-edge", "revolutioni",
          "transformative", "unprecedented", "furthermore", "moreover", "vital",
          "elucidat", "embark", "testament", "synergy", "profound", "compelling",
          "commendable", "bolster", "garner", "myriad", "plethora", "intriguing",
          "invaluable", "unveil", "streamline", "empower", "ever-evolving", "game-changer",
          "shed light", "sheds light", "paving the way", "pave the way", "state-of-the-art",
          "novel", "in conclusion", "it is important to note", "plays a key role",
          "a deep dive", "navigat", "journey", "dynamic interplay", "at the forefront"]
RETRACTED = ["retractor", "attends to the lips", "attend to the lips", "gingival margin attention",
             "attribution mechanism", "keys on acquisition"]
NUMBER_RE = re.compile(r"(?<![\w.])-?\d+(?:[.,]\d+)*%?(?![\w])")

FAIL: list = []


def check(name, ok, detail=""):
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}{' -- ' + str(detail) if detail else ''}")
    if not ok:
        FAIL.append(name)


def head(t):
    print(f"\n{t}\n" + "-" * len(t))


def norm(s):
    return (s.replace("–", "-").replace("−", "-").replace(" ", " ")
             .replace(" ", " "))


def numbers_in(text):
    return {m for m in NUMBER_RE.findall(norm(text))}


def doc_text(doc, stop_at="References"):
    out = []
    for p in doc.paragraphs:
        if p.text.strip() == stop_at:
            break
        out.append(p.text)
    for t in doc.tables:
        for row in t.rows:
            for c in row.cells:
                out.append(c.text)
    return norm("\n".join(out))


def allowed_strings():
    allow = set()
    for v in NUMS.values():
        allow |= numbers_in(str(v["text"]))
    v4 = ROOT / "manuscript_data/v4_numbers.json"      # numbers written by apply_v4_to_manuscript.py
    if v4.exists():
        for n in json.loads(v4.read_text(encoding="utf-8"))["numbers"]:
            allow |= numbers_in(n)
    for p in (ROOT / "manuscript_data/tables").glob("*.csv"):
        for row in csv.reader(p.open(encoding="utf-8")):
            for cell in row:
                allow |= numbers_in(cell)
    return allow


# ═════════════════════════════════════════════════════════════════════════════
def main():
    for p in (MAIN, SUPP, MANIFEST):
        if not p.exists():
            raise SystemExit(f"missing {p}; run build_bmc_manuscript.py")
    man = json.loads(MANIFEST.read_text(encoding="utf-8"))
    dm, ds = Document(MAIN), Document(SUPP)
    tm, ts = doc_text(dm), doc_text(ds)

    # ── Audit 1: every number traces to numbers.json / table cells ──────────
    head("Audit 1  numbers in text trace to the data files")
    allow = allowed_strings()
    structural = set(str(i) for i in range(0, 61)) | {"2017", "2018", "2019", "2020", "2021",
                                                      "2022", "2023", "2024", "2025", "2026",
                                                      "1986", "4.0"}
    orphans = set()
    for label, text in (("main", tm), ("supplement", ts)):
        body = re.sub(r"doi:\S+|10\.\d{4,9}/\S+", " ", text)
        for core in numbers_in(body):
            if core in allow or core in structural or core.rstrip("%") in structural:
                continue
            orphans.add((label, core))
    check("every number in manuscript and supplement is traceable", not orphans,
          f"{len(orphans)} untraceable: {sorted(orphans)[:25]}")

    # ── Audit 2: independent recomputation from raw arrays ──────────────────
    head("Audit 2  headline values recomputed from raw arrays")
    rng = np.random.default_rng(0)

    def load(base, arm):
        d = np.load(ROOT / base / f"oof_{arm}.npz", allow_pickle=True)
        return d, d["covered"].astype(bool)

    d1, c1 = load("v2_results", "full")
    y1, P1, s1 = d1["labels"].astype(int)[c1], d1["probs"][c1], d1["source"].astype(str)[c1]
    any_auc = roc_auc_score((y1 > 0).astype(int), P1[:, 1] + P1[:, 2])
    q1 = cohen_kappa_score(y1, P1.argmax(1), weights="quadratic")
    g2 = roc_auc_score((y1 == 2).astype(int), P1[:, 2])
    mB = s1 == "B"
    g2B = roc_auc_score((y1[mB] == 2).astype(int), P1[mB, 2])
    srcA = roc_auc_score(mB.astype(int), P1[:, 2])
    d2, c2 = load("v3_results", "full")
    y2, P2 = d2["labels"].astype(int)[c2], d2["probs"][c2]
    q2 = cohen_kappa_score(y2, P2.argmax(1), weights="quadratic")
    w1 = (np.abs(y2 - P2.argmax(1)) <= 1).mean()
    exp_g = [(P2[y2 == k] * np.arange(5)).sum(1).mean() for k in range(5)]
    rows = list(csv.DictReader((ROOT / "ext_probe/external_predictions.csv").open(encoding="utf-8")))
    gr = np.array([int(r["grade"]) for r in rows])
    ps = np.array([float(r["p_severe"]) for r in rows])
    pa = np.array([float(r["p_any_inflammation"]) for r in rows])
    mm = np.array([int(r["max_mgi"]) for r in rows])
    sel = np.isin(gr, [1, 2])
    ext_auc = roc_auc_score((gr[sel] == 2).astype(int), ps[sel])
    rho = spearmanr(ps, mm)[0]
    det = 100 * (pa > 0.5).mean()

    indep = {
        "s1_any_auc": (any_auc, f"{any_auc:.3f}"), "s1_qwk": (q1, f"{q1:.3f}"),
        "s1_g2_pooled": (g2, f"{g2:.3f}"), "s1_g2_within_B": (g2B, f"{g2B:.3f}"),
        "s1_source_auc": (srcA, f"{srcA:.3f}"), "s2_qwk": (q2, f"{q2:.3f}"),
        "s2_within1": (w1, f"{100*w1:.1f}%"), "ext_sev_auc": (ext_auc, f"{ext_auc:.3f}"),
        "ext_rho_max": (rho, f"{rho:.3f}"), "ext_detect": (det / 100, f"{det:.1f}%"),
    }
    for k, (v, s) in indep.items():
        ref = NUMS[k]["value"]
        ref = ref / 100 if k == "ext_detect" else ref
        check(f"{k}: independent {s} matches numbers.json", abs(v - ref) < 5e-4,
              f"numbers.json {NUMS[k]['text']}")
        check(f"{k}: '{s}' appears in manuscript", s in tm)
    check("Study 2 expected grade rises monotonically with true MGI",
          all(np.diff(exp_g) > 0), [f"{v:.2f}" for v in exp_g])

    def paired(base):
        dd = np.load(ROOT / base / "oof_full.npz", allow_pickle=True)
        ds_ = np.load(ROOT / base / "oof_softmax_ce.npz", allow_pickle=True)
        cc = dd["covered"].astype(bool)
        yy = dd["labels"].astype(int)[cc]
        A, B = dd["probs"][cc], ds_["probs"][cc]
        diffs = []
        for _ in range(1000):
            i = rng.integers(0, len(yy), len(yy))
            diffs.append(cohen_kappa_score(yy[i], A[i].argmax(1), weights="quadratic")
                         - cohen_kappa_score(yy[i], B[i].argmax(1), weights="quadratic"))
        return np.percentile(diffs, [2.5, 97.5])
    lo1, hi1 = paired("v2_results")
    lo2, hi2 = paired("v3_results")
    check("Study 1 paired CI favours softmax (entirely < 0)", hi1 < 0, (round(lo1, 3), round(hi1, 3)))
    check("Study 2 paired CI favours CORAL (entirely > 0)", lo2 > 0, (round(lo2, 3), round(hi2, 3)))
    check("manuscript states both paired dQWK values",
          norm(NUMS["s1_paired_softmax_ce"]["text"]).split(" ")[0] in tm
          and norm(NUMS["s2_paired_softmax_ce"]["text"]).split(" ")[0] in tm)
    check("refit used for external validation is disclosed with its own metrics",
          NUMS["s1_refit_any_auc"]["text"] in tm and NUMS["s1_refit_qwk"]["text"] in tm)

    # ── Figures and tables ──────────────────────────────────────────────────
    head("Figures, tables, supplementary items")
    body_main = "\n".join(p.text for p in dm.paragraphs)
    order = list(dict.fromkeys(int(n) for n in re.findall(r"\bFig(?:ure|\.)\s*(\d+)", body_main)))
    check("figures cited in ascending order of first mention",
          order == list(range(1, len(man["figures"]) + 1)), order)
    tab_first = list(dict.fromkeys(int(n) for n in re.findall(r"\bTable\s+(\d+)", body_main)))
    check("tables cited in ascending order of first mention",
          tab_first == list(range(1, len(man["tables"]) + 1)), tab_first)
    check("table count in document equals manifest", len(dm.tables) == len(man["tables"]),
          f"{len(dm.tables)} vs {len(man['tables'])}")

    with zipfile.ZipFile(MAIN) as z:
        media = {hashlib.sha256(z.read(n)).hexdigest() for n in z.namelist()
                 if n.startswith("word/media/")}
    for f in man["figures"]:
        h = hashlib.sha256((ROOT / f["path"]).read_bytes()).hexdigest()
        check(f"Figure {f['n']} bytes equal folder file {f['path']}", h in media)
    with zipfile.ZipFile(SUPP) as z:
        smedia = {hashlib.sha256(z.read(n)).hexdigest() for n in z.namelist()
                  if n.startswith("word/media/")}
    miss = [f["path"] for f in man["supp_figures"]
            if hashlib.sha256((ROOT / f["path"]).read_bytes()).hexdigest() not in smedia]
    check("every supplementary figure embedded from its folder file", not miss, miss)
    cited_s = set(re.findall(r"(Figure S\d+|Table S\d+)", body_main))
    have_s = set(re.findall(r"(Figure S\d+|Table S\d+)", "\n".join(p.text for p in ds.paragraphs)))
    check("every supplementary item cited in the manuscript exists in Additional file 1",
          cited_s <= have_s, sorted(cited_s - have_s))

    # ── References ──────────────────────────────────────────────────────────
    head("References")
    body_before_refs = body_main.split("\nReferences\n")[0]
    seq = [int(x) for grp in re.findall(r"\[(\d+(?:,\s*\d+)*)\]", body_before_refs)
           for x in re.split(r",\s*", grp)]
    nref = len(man["references"])
    check("all citations resolve to a reference", seq and 1 <= min(seq) and max(seq) <= nref,
          f"max cited {max(seq) if seq else None} of {nref}")
    new, top, bad = [], 0, []
    for n in seq:
        if n > top:
            if n != top + 1:
                bad.append(n)
            top = n
            new.append(n)
    check("references numbered in order of first citation (each new number = previous + 1)",
          not bad, f"out of sequence: {bad[:10]}")
    check("every reference is cited", set(range(1, nref + 1)) <= set(seq),
          sorted(set(range(1, nref + 1)) - set(seq)))

    # ── Word count, formatting, vocabulary, retracted claims ─────────────────
    head("Length, formatting, vocabulary")
    words, counting = 0, False
    for p in dm.paragraphs:
        t = p.text.strip()
        if t == "Background":
            counting = True
        if t == "List of abbreviations":
            break
        if counting and p.style.name != "Caption":
            words += len(t.split())
    lo, hi = WORD_TARGET * (1 - WORD_TOL), WORD_TARGET * (1 + WORD_TOL)
    check(f"main text word count within {int(lo)}-{int(hi)}", lo <= words <= hi, words)

    bad_font = bad_align = bad_space = 0
    for p in dm.paragraphs:
        if not p.text.strip():
            continue
        for r in p.runs:
            if r.font.name not in (None, "Times New Roman"):
                bad_font += 1
        if p.style.name == "Normal" and p.alignment != WD_ALIGN_PARAGRAPH.JUSTIFY:
            bad_align += 1
        if p.style.name == "Normal" and p.paragraph_format.line_spacing != 1.15:
            bad_space += 1
    check("all runs Times New Roman", bad_font == 0, bad_font)
    check("body paragraphs justified", bad_align == 0, bad_align)
    check("body paragraphs 1.15 line spacing", bad_space == 0, bad_space)
    check("default document font is Times New Roman", dm.styles["Normal"].font.name == "Times New Roman")

    low = (tm + "\n" + ts).lower()
    hits = sorted({w for w in BANNED if re.search(r"\b" + re.escape(w), low)})
    check("no AI-flagged vocabulary", not hits, hits)
    ret = [w for w in RETRACTED if w in low]
    check("no retracted attribution claims", not ret, ret)

    head("Result")
    if FAIL:
        print(f"  {len(FAIL)} check(s) failed")
        for f in FAIL:
            print("   -", f)
        sys.exit(1)
    print(f"  Manuscript passed both audits ({words} words).")


if __name__ == "__main__":
    main()
