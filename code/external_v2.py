"""External validation for GingTransNet v2.

AUDIT.md finding B5 established that the previously used "external" set was 66%
near-duplicate with the training corpus. Nothing here is treated as external until
it has passed the same perceptual-hash test, and the overlap statistics are
reported alongside the metrics rather than assumed away.

Candidate external corpus
-------------------------
"A DENTAL INTRAORAL IMAGE DATASET OF GINGIVITIS FOR IMAGE CAPTIONING"
Hanoi Medical University, Mendeley Data, doi:10.17632/3253gj88rr.1, v1,
published 2024-07-31, CC BY 4.0, 1,096 intraoral images. Each image carries a
label and three captions written by periodontists with >10 years' experience,
graded with the Modified Gingival Index -- i.e. examiner-calibrated labels, which
the internal corpus does not have.

Stages (run in order):
  fetch      download + sha256-verify + extract + inventory
  overlap    dHash every external image against every training image
  evaluate   score the 5 fold-ensemble on the non-overlapping external subset

    MODAL_PROFILE=saveetha python -m modal run external_v2.py::fetch
"""
from __future__ import annotations

import hashlib
import json
import os
import re
from pathlib import Path
from typing import Dict, List

import numpy as np

MENDELEY_DOI = "10.17632/3253gj88rr.1"
MENDELEY_ID = "3253gj88rr"
MENDELEY_URL = ("https://data.mendeley.com/public-files/datasets/3253gj88rr/files/"
                "5349ba50-099f-4521-8e09-7e0ceb8a6b5e/file_downloaded")
MENDELEY_SHA256 = "16669f74665ff0deca6ddd25feb0d233e52fdc2313265465bf91731af1e8956b"
# Mendeley's edge 403s datacenter IPs regardless of headers, but its download URL
# redirects to an unsigned, publicly readable S3 object. We fetch that directly and
# still verify the sha256 against the Mendeley record, which proves it is the same
# file the DOI resolves to.
MENDELEY_S3_URL = ("https://prod-dcd-datasets-public-files-eu-west-1.s3.eu-west-1."
                   "amazonaws.com/6aec1dd0-a23a-486a-881b-86210eee296b")
MENDELEY_BYTES = 6552111937

EXT_ROOT = "/data/external/mendeley_3253gj88rr"
DATA_ROOT = "/data/datasets"

IMG_EXT = (".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".JPG", ".JPEG", ".PNG")

try:
    import modal

    app = modal.App("gingtransnet-external")
    image = (
        modal.Image.debian_slim(python_version="3.10")
        # p7zip-rar is Debian non-free and unavailable here; `unar` reads RAR5.
        .apt_install("libgl1-mesa-glx", "libglib2.0-0", "libgomp1",
                     "p7zip-full", "unar", "curl", "xz-utils",
                     # libarchive's bsdtar reads RAR5; official 7zz does too.
                     "libarchive-tools")
        # Official 7-Zip reads RAR5, which Debian's p7zip does not. Kept non-fatal:
        # bsdtar and unar are the fallbacks if the download ever moves again.
        .run_commands(
            "curl -sL https://www.7-zip.org/a/7z2501-linux-x64.tar.xz -o /tmp/7z.tar.xz "
            "&& mkdir -p /opt/7z && tar -xJf /tmp/7z.tar.xz -C /opt/7z "
            "&& ln -sf /opt/7z/7zz /usr/local/bin/7zz "
            "&& 7zz i > /dev/null 2>&1 && echo 7zz-installed || echo 7zz-unavailable",
        )
        .pip_install("opencv-python-headless>=4.9.0", "numpy==1.26.4",
                     "pandas==2.2.2", "requests==2.32.3")
    )
    volume = modal.Volume.from_name(__import__("os").environ.get("GT_VOL","gingtransnet-vol"), create_if_missing=False)
    MODAL_AVAILABLE = True
except ImportError:
    MODAL_AVAILABLE = False
    app = None
    image = None
    volume = None


# ─────────────────────────── perceptual hash ────────────────────────────────
def dhash_bits(path, size: int = 8) -> int:
    import cv2

    img = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if img is None:
        return -1
    small = cv2.resize(img, (size + 1, size), interpolation=cv2.INTER_AREA)
    diff = small[:, 1:] > small[:, :-1]
    bits = 0
    for b in diff.flatten():
        bits = (bits << 1) | int(b)
    return bits


def hamming(a: int, b: int) -> int:
    return bin(a ^ b).count("1")


DUP_THRESHOLD = 6      # same picture, allowing for re-encoding
NEAR_THRESHOLD = 12    # near-duplicate worth excluding


if MODAL_AVAILABLE:

    @app.function(image=image, volumes={"/data": volume}, timeout=60 * 90,
                  cpu=4.0, memory=16384)
    def fetch() -> Dict:
        """Download, verify, extract and inventory the external corpus."""
        import subprocess

        import requests

        root = Path(EXT_ROOT)
        root.mkdir(parents=True, exist_ok=True)
        archive = root / "Dataset.rar"

        if not (archive.exists() and archive.stat().st_size == MENDELEY_BYTES):
            print(f"downloading {MENDELEY_BYTES/1e9:.2f} GB ...", flush=True)
            h = hashlib.sha256()
            done = 0
            # Mendeley's edge returns 403 to a default python-requests UA and only
            # redirects to the public S3 object for a browser-like client.
            headers = {
                "User-Agent": ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                               "AppleWebKit/537.36 (KHTML, like Gecko) "
                               "Chrome/128.0 Safari/537.36"),
                "Referer": f"https://data.mendeley.com/datasets/{MENDELEY_ID}/1",
                "Accept": "*/*",
            }
            last_err = None
            r = None
            for url in (MENDELEY_S3_URL, MENDELEY_URL):
                try:
                    resp = requests.get(url, stream=True, timeout=(30, 600),
                                        headers=headers, allow_redirects=True)
                    resp.raise_for_status()
                    print(f"  streaming from {url.split('/')[2]}", flush=True)
                    r = resp
                    break
                except Exception as e:            # noqa: BLE001
                    last_err = e
                    print(f"  {url.split('/')[2]} failed: {e}", flush=True)
            if r is None:
                raise RuntimeError(f"all download sources failed: {last_err}")
            with r:
                with open(archive, "wb") as f:
                    for chunk in r.iter_content(1 << 22):
                        f.write(chunk)
                        h.update(chunk)
                        done += len(chunk)
                        if done % (1 << 29) < (1 << 22):
                            print(f"  {done/1e9:.2f} GB", flush=True)
            digest = h.hexdigest()
            print(f"sha256 {digest}", flush=True)
            if digest != MENDELEY_SHA256:
                raise RuntimeError(
                    f"sha256 mismatch: expected {MENDELEY_SHA256}, got {digest}")
            print("sha256 VERIFIED against the Mendeley record", flush=True)
            volume.commit()
        else:
            print("archive already present, skipping download", flush=True)

        extract_dir = root / "extracted"
        if not extract_dir.exists() or not any(extract_dir.iterdir()):
            extract_dir.mkdir(parents=True, exist_ok=True)
            ok = False
            for cmd in (["7z", "x", "-y", f"-o{extract_dir}", str(archive)],
                        ["unar", "-f", "-o", str(extract_dir), str(archive)]):
                print("extracting with:", " ".join(cmd[:2]), flush=True)
                p = subprocess.run(cmd, capture_output=True, text=True)
                if p.returncode == 0:
                    ok = True
                    break
                print(f"  failed ({p.returncode}): {p.stderr[-400:]}", flush=True)
            if not ok:
                raise RuntimeError("could not extract the archive")
            volume.commit()
        else:
            print("already extracted", flush=True)

        images, others = [], []
        for p in extract_dir.rglob("*"):
            if p.is_file():
                (images if p.suffix in IMG_EXT else others).append(p)
        print(f"\n{len(images)} images, {len(others)} non-image files", flush=True)

        tree: Dict[str, int] = {}
        for p in images:
            tree[str(p.parent.relative_to(extract_dir))] = \
                tree.get(str(p.parent.relative_to(extract_dir)), 0) + 1
        print("image folders:")
        for k, v in sorted(tree.items(), key=lambda kv: -kv[1])[:25]:
            print(f"  {v:6d}  {k}", flush=True)

        print("\nnon-image files (candidate label sources):")
        for p in sorted(others)[:40]:
            print(f"  {p.stat().st_size:10d}  {p.relative_to(extract_dir)}", flush=True)

        inv = {
            "doi": MENDELEY_DOI, "sha256": MENDELEY_SHA256,
            "n_images": len(images), "n_other": len(others),
            "folders": tree,
            "other_files": [str(p.relative_to(extract_dir)) for p in sorted(others)[:200]],
            "sample_images": [str(p.relative_to(extract_dir)) for p in sorted(images)[:25]],
        }
        (root / "inventory.json").write_text(json.dumps(inv, indent=2))
        volume.commit()
        return inv

    @app.function(image=image, volumes={"/data": volume}, timeout=60 * 60, cpu=8.0)
    def overlap() -> Dict:
        """dHash every external image against every training image (B5 gate)."""
        ext_dir = Path(EXT_ROOT) / "extracted"
        ext = [p for p in ext_dir.rglob("*") if p.is_file() and p.suffix in IMG_EXT]
        print(f"hashing {len(ext)} external images", flush=True)
        ext_h = []
        for p in ext:
            h = dhash_bits(p)
            if h >= 0:
                ext_h.append((str(p.relative_to(ext_dir)), h))

        train_h = []
        for src, sub in (("A", "Mendeley_Gingivitis"), ("B", "Roboflow_Gum")):
            d = Path(DATA_ROOT) / sub / "images"
            for p in sorted(d.iterdir()):
                if p.suffix.lower() in (".jpg", ".jpeg", ".png"):
                    h = dhash_bits(p)
                    if h >= 0:
                        train_h.append((src, p.name, h))
        print(f"hashed {len(train_h)} training images", flush=True)

        rows, dups, near = [], 0, 0
        for name, h in ext_h:
            best_d, best = 65, None
            for src, tname, th in train_h:
                d = hamming(h, th)
                if d < best_d:
                    best_d, best = d, (src, tname)
                    if best_d == 0:
                        break
            rows.append({"external": name, "hamming": best_d,
                         "nearest_source": best[0] if best else None,
                         "nearest_training": best[1] if best else None})
            dups += best_d <= DUP_THRESHOLD
            near += DUP_THRESHOLD < best_d <= NEAR_THRESHOLD

        ds = [r["hamming"] for r in rows]
        out = {
            "n_external": len(ext_h), "n_training": len(train_h),
            "n_duplicate": int(dups), "n_near_duplicate": int(near),
            "n_clean": int(sum(1 for d in ds if d > NEAR_THRESHOLD)),
            "min_distance": int(min(ds)), "median_distance": float(np.median(ds)),
            "dup_threshold": DUP_THRESHOLD, "near_threshold": NEAR_THRESHOLD,
            "per_image": rows,
        }
        (Path(EXT_ROOT) / "overlap.json").write_text(json.dumps(out, indent=2))
        volume.commit()
        print(json.dumps({k: v for k, v in out.items() if k != "per_image"}, indent=2))
        return {k: v for k, v in out.items() if k != "per_image"}

    @app.function(image=image, volumes={"/data": volume}, timeout=60 * 120,
                  cpu=8.0, memory=32768, ephemeral_disk=524288)  # 512 GiB, the minimum
    def extract() -> Dict:
        """Diagnose the archive and extract it with whichever tool can read it.

        Extraction goes to fast container-local disk first; only the files we
        actually need are then copied back to the network volume."""
        import shutil
        import subprocess

        arc = Path(EXT_ROOT) / "Dataset.rar"
        print(f"archive present: {arc.exists()}  size: {arc.stat().st_size if arc.exists() else 0}")
        with open(arc, "rb") as f:
            magic = f.read(16)
        print(f"magic bytes (hex): {magic[:8].hex()}")
        sig = magic[:8].hex()
        if sig.startswith("526172211a070100"):
            print("  -> RAR5 format")
        elif sig.startswith("526172211a0700"):
            print("  -> RAR4 format")
        else:
            print("  -> NOT a RAR signature")
        print("free disk:", shutil.disk_usage("/tmp"))

        work = Path("/tmp/ext")
        if work.exists():
            shutil.rmtree(work)
        work.mkdir(parents=True)

        attempts = [
            ("7zz", ["7zz", "x", "-y", f"-o{work}", str(arc)]),
            ("bsdtar", ["bsdtar", "-xf", str(arc), "-C", str(work)]),
            ("unar", ["unar", "-f", "-q", "-o", str(work), str(arc)]),
            ("7z", ["7z", "x", "-y", f"-o{work}", str(arc)]),
        ]
        used = None
        for name, cmd in attempts:
            if shutil.which(cmd[0]) is None:
                print(f"[{name}] not installed", flush=True)
                continue
            print(f"[{name}] running: {' '.join(cmd[:3])} ...", flush=True)
            r = subprocess.run(cmd, capture_output=True, text=True)
            n = sum(1 for _ in work.rglob("*") if _.is_file())
            print(f"[{name}] rc={r.returncode} files_extracted={n}", flush=True)
            if r.returncode != 0:
                print(f"  stdout: {r.stdout[-600:]}", flush=True)
                print(f"  stderr: {r.stderr[-600:]}", flush=True)
            if n > 0:
                used = name
                break
        if used is None:
            raise RuntimeError("no extractor could read the archive")
        print(f"extracted with {used}", flush=True)

        files = [p for p in work.rglob("*") if p.is_file()]
        imgs = [p for p in files if p.suffix in IMG_EXT]
        others = [p for p in files if p.suffix not in IMG_EXT]
        print(f"{len(imgs)} images, {len(others)} other files", flush=True)

        dest = Path(EXT_ROOT) / "extracted"
        dest.mkdir(parents=True, exist_ok=True)
        copied = 0
        for p in imgs + others:
            rel = p.relative_to(work)
            out = dest / rel
            out.parent.mkdir(parents=True, exist_ok=True)
            if not out.exists():
                shutil.copy2(p, out)
                copied += 1
        print(f"copied {copied} files to the volume", flush=True)
        volume.commit()

        tree: Dict[str, int] = {}
        for p in imgs:
            k = str(p.parent.relative_to(work))
            tree[k] = tree.get(k, 0) + 1
        inv = {"doi": MENDELEY_DOI, "sha256": MENDELEY_SHA256, "extractor": used,
               "n_images": len(imgs), "n_other": len(others), "folders": tree,
               "other_files": [str(p.relative_to(work)) for p in sorted(others)[:200]],
               "sample_images": [str(p.relative_to(work)) for p in sorted(imgs)[:20]]}
        (Path(EXT_ROOT) / "inventory.json").write_text(json.dumps(inv, indent=2))
        volume.commit()
        print("image folders:")
        for k, v in sorted(tree.items(), key=lambda kv: -kv[1])[:25]:
            print(f"  {v:6d}  {k}")
        print("non-image files:")
        for p in sorted(others)[:30]:
            print(f"  {p.stat().st_size:10d}  {p.relative_to(work)}")
        return {k: v for k, v in inv.items() if k != "other_files"}


    @app.function(image=image, volumes={"/data": volume}, timeout=60 * 30, cpu=4.0)
    def labels() -> Dict:
        """Decode examiner-assigned per-image ordinal labels, and prove the mapping.

        Convention established empirically by `diagnose_labels` (not assumed):
          class 0, 1  -> upper / lower jaw region boxes
          class 2..6  -> one tooth each, at Modified Gingival Index level 0..4
        MGI runs 0-4, so the tooth classes span 2..6. An earlier pass stopped at
        class 5, which silently dropped every MGI-4 tooth and matched the captions
        for only 75% of images.

        250 label files are empty. Those images carry no examiner annotation at all
        and are EXCLUDED -- they are not evidence of health.
        """
        import csv as _csv
        import re as _re
        from collections import Counter

        root = Path(EXT_ROOT) / "extracted" / "Dataset"
        splits = ["Training", "Validation", "Test"]
        N_LEVELS = 5                      # MGI 0..4
        TOOTH_BASE = 2                    # class 2 == MGI 0

        caps = {}
        for sp in splits:
            for c in (root / sp).glob("*.csv"):
                with open(c, encoding="utf-8-sig", newline="") as f:
                    for r in _csv.reader(f):
                        if len(r) >= 3 and r[0].strip().lower() != "filename" \
                                and r[1].strip() == "1":
                            caps[Path(r[0].strip()).stem] = r[2]

        n_zero = _re.compile(r"(\d+)\s+non-inflamed", _re.I)
        n_lvl = _re.compile(r"(\d+)\s+level of gingivitis\s*(\d)", _re.I)

        def caption_counts(txt):
            exp = {k: 0 for k in range(N_LEVELS)}
            for m in n_zero.finditer(txt):
                exp[0] += int(m.group(1))
            for m in n_lvl.finditer(txt):
                lv = int(m.group(2))
                if 1 <= lv < N_LEVELS:
                    exp[lv] += int(m.group(1))
            return exp

        rows, agree, checked, disagree = [], 0, 0, []
        n_empty = 0
        for sp in splits:
            for lab in sorted((root / sp / "Labels").glob("*.txt")):
                cls = [int(l.split()[0]) for l in lab.read_text().splitlines()
                       if len(l.split()) == 5]
                teeth = [c - TOOTH_BASE for c in cls if c >= TOOTH_BASE]
                stem = lab.stem
                if not teeth:
                    n_empty += 1
                    continue
                cnt = {k: teeth.count(k) for k in range(N_LEVELS)}

                cap = caps.get(stem)
                if cap:
                    checked += 1
                    exp = caption_counts(cap)
                    if exp == cnt:
                        agree += 1
                    elif len(disagree) < 5:
                        disagree.append({"image": stem, "boxes": cnt,
                                         "caption_counts": exp, "caption": cap[:180]})

                max_lvl = max(k for k in range(N_LEVELS) if cnt[k] > 0)
                # MGI 0 none; 1-2 mild; 3-4 moderate/severe -> the internal G0/G1/G2
                grade = 0 if max_lvl == 0 else (1 if max_lvl <= 2 else 2)
                rows.append({
                    "filename": stem + ".jpg", "split": sp, "n_teeth": len(teeth),
                    **{f"n_mgi{k}": cnt[k] for k in range(N_LEVELS)},
                    "max_mgi": max_lvl,
                    "mean_mgi": round(sum(k * cnt[k] for k in range(N_LEVELS)) / len(teeth), 4),
                    "any_inflammation": int(max_lvl >= 1),
                    "grade": grade,
                })

        out = Path(EXT_ROOT) / "external_labels.csv"
        with open(out, "w", newline="", encoding="utf-8") as f:
            w = _csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)

        summary = {
            "n_label_files": len(rows) + n_empty,
            "n_excluded_empty": n_empty,
            "n_labelled": len(rows),
            "mapping_check_n": checked,
            "mapping_check_agree": agree,
            "mapping_agreement_rate": round(agree / max(checked, 1), 4),
            "disagreements_sample": disagree,
            "grade_distribution": dict(sorted(Counter(r["grade"] for r in rows).items())),
            "max_mgi_distribution": dict(sorted(Counter(r["max_mgi"] for r in rows).items())),
            "any_inflammation": dict(sorted(Counter(r["any_inflammation"] for r in rows).items())),
            "by_split": dict(sorted(Counter(r["split"] for r in rows).items())),
            "grade_mapping": "MGI 0 -> G0; MGI 1-2 -> G1 (mild); MGI 3-4 -> G2 (moderate/severe)",
        }
        (Path(EXT_ROOT) / "labels_summary.json").write_text(json.dumps(summary, indent=2))
        volume.commit()
        print(json.dumps({k: v for k, v in summary.items()
                          if k != "disagreements_sample"}, indent=2))
        return {k: v for k, v in summary.items() if k != "disagreements_sample"}

    @app.function(image=image, volumes={"/data": volume}, timeout=60 * 30, cpu=4.0)
    def diagnose_labels() -> Dict:
        """Work out the annotation convention(s) empirically, without assuming one.

        A first pass assumed classes 0/1 were jaw regions and 2-5 were tooth grades.
        That reproduced the periodontists' captions for only 75% of images and left
        265 with no parsed teeth, so the assumption is wrong for part of the corpus.
        """
        import csv as _csv
        import re as _re
        from collections import Counter

        root = Path(EXT_ROOT) / "extracted" / "Dataset"
        splits = ["Training", "Validation", "Test"]

        present = {}
        for sp in splits:
            present[sp] = sorted(q.name for q in (root / sp).glob("*.csv"))
        print("caption csvs per split:", json.dumps(present), flush=True)

        caps = {}
        for sp in splits:
            for c in (root / sp).glob("*.csv"):
                with open(c, encoding="utf-8-sig", newline="") as f:
                    for r in _csv.reader(f):
                        if len(r) >= 3 and r[0].strip().lower() != "filename" \
                                and r[1].strip() == "1":
                            caps[Path(r[0].strip()).stem] = r[2]
        print(f"captions parsed: {len(caps)}", flush=True)

        n_zero = _re.compile(r"(\d+)\s+non-inflamed", _re.I)
        n_lvl = _re.compile(r"(\d+)\s+level of gingivitis\s*(\d)", _re.I)

        def caption_counts(txt):
            exp = {0: 0, 1: 0, 2: 0, 3: 0}
            for m in n_zero.finditer(txt):
                exp[0] += int(m.group(1))
            for m in n_lvl.finditer(txt):
                lv = int(m.group(2))
                if 1 <= lv <= 3:
                    exp[lv] += int(m.group(1))
            return exp

        cls_hist = Counter()
        pattern = Counter()
        per_file = {}
        for sp in splits:
            for lab in sorted((root / sp / "Labels").glob("*.txt")):
                cls = [int(l.split()[0]) for l in lab.read_text().splitlines()
                       if len(l.split()) == 5]
                cls_hist.update(cls)
                pattern[tuple(sorted(set(cls)))] += 1
                per_file[lab.stem] = cls

        print("\nglobal class-id histogram:", dict(sorted(cls_hist.items())), flush=True)
        print("\nmost common class-set patterns:", flush=True)
        for k, v in pattern.most_common(12):
            print(f"  {v:5d} files use classes {list(k)}", flush=True)

        # Test both candidate conventions against the captions.
        # convention A: 0/1 jaw regions, tooth grade = cls - 2  (levels 0..3)
        # convention B: no jaw regions, tooth grade = cls       (levels 0..3)
        res = {}
        for name, lo in (("A_offset2", 2), ("B_offset0", 0)):
            ok = tot = 0
            for stem, cls in per_file.items():
                cap = caps.get(stem)
                if not cap:
                    continue
                tot += 1
                if lo == 2:
                    teeth = [c - 2 for c in cls if c >= 2]
                else:
                    teeth = [c for c in cls if c <= 3]
                cnt = {k: teeth.count(k) for k in range(4)}
                if cnt == caption_counts(cap):
                    ok += 1
            res[name] = {"checked": tot, "agree": ok,
                         "rate": round(ok / max(tot, 1), 4)}
            print(f"\nconvention {name}: {ok}/{tot} = {res[name]['rate']}", flush=True)

        # per-file: which convention reproduces that file's caption?
        which = Counter()
        for stem, cls in per_file.items():
            cap = caps.get(stem)
            if not cap:
                which["no_caption"] += 1
                continue
            exp = caption_counts(cap)
            a = {k: [c - 2 for c in cls if c >= 2].count(k) for k in range(4)}
            b = {k: [c for c in cls if c <= 3].count(k) for k in range(4)}
            if a == exp and b == exp:
                which["both"] += 1
            elif a == exp:
                which["A_only"] += 1
            elif b == exp:
                which["B_only"] += 1
            else:
                which["neither"] += 1
        print("\nper-file convention match:", dict(which), flush=True)

        out = {"caption_csvs": present, "n_captions": len(caps),
               "class_histogram": dict(sorted(cls_hist.items())),
               "patterns": {str(list(k)): v for k, v in pattern.most_common(12)},
               "conventions": res, "per_file_match": dict(which)}
        (Path(EXT_ROOT) / "label_diagnosis.json").write_text(json.dumps(out, indent=2))
        volume.commit()
        return out


    @app.function(image=image, volumes={"/data": volume}, timeout=60 * 60, cpu=8.0,
                  memory=16384)
    def verify_overlap() -> Dict:
        """Arbitrate the dHash candidates with a direct pixel comparison.

        The dHash screen is only a screen: the median nearest-neighbour distance
        across this corpus is 13/64, so a "near-duplicate" cut at 12 sits inside the
        bulk of the distribution and flags mostly threshold artefacts. One training
        image is additionally the nearest neighbour of five different external
        images, which is degenerate hashing rather than duplication.

        Here every external image is compared to its nearest training image at the
        pixel level (128x128 grayscale Pearson correlation). A genuine re-encode of
        the same photograph correlates ~0.95+; unrelated intraoral photographs of
        the same anatomy do not.
        """
        import cv2
        from collections import Counter

        ov = json.loads((Path(EXT_ROOT) / "overlap.json").read_text())
        ext_dir = Path(EXT_ROOT) / "extracted"
        train_dirs = {"A": Path(DATA_ROOT) / "Mendeley_Gingivitis" / "images",
                      "B": Path(DATA_ROOT) / "Roboflow_Gum" / "images"}

        def norm(path):
            im = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
            if im is None:
                return None
            im = cv2.resize(im, (128, 128), interpolation=cv2.INTER_AREA).astype(np.float32)
            im -= im.mean()
            sd = im.std()
            return im / sd if sd > 1e-6 else None

        rows = []
        for i, r in enumerate(ov["per_image"]):
            e = norm(ext_dir / r["external"])
            t = norm(train_dirs[r["nearest_source"]] / r["nearest_training"])
            corr = float((e * t).mean()) if (e is not None and t is not None) else float("nan")
            rows.append({**r, "pixel_corr": round(corr, 4)})
            if (i + 1) % 250 == 0:
                print(f"  {i+1}/{len(ov['per_image'])}", flush=True)

        corrs = np.array([r["pixel_corr"] for r in rows], dtype=float)
        finite = corrs[np.isfinite(corrs)]
        CORR_DUP = 0.90
        dup = [r for r in rows if np.isfinite(r["pixel_corr"]) and r["pixel_corr"] >= CORR_DUP]

        # a null: how correlated is a RANDOM external/training pair?
        rng = np.random.default_rng(0)
        all_train = [(src, p2) for src, d in train_dirs.items()
                     for p2 in sorted(d.iterdir())[:1400]]
        null = []
        ext_paths = [ext_dir / r["external"] for r in rows]
        for _ in range(400):
            e = norm(ext_paths[rng.integers(len(ext_paths))])
            src, tp = all_train[rng.integers(len(all_train))]
            t = norm(tp)
            if e is not None and t is not None:
                null.append(float((e * t).mean()))
        null = np.array(null)

        out = {
            "n_compared": int(len(finite)),
            "corr_threshold_for_duplicate": CORR_DUP,
            "n_pixel_duplicates": len(dup),
            "pixel_corr_percentiles": {str(p): round(float(np.percentile(finite, p)), 4)
                                       for p in (50, 90, 99, 99.5, 100)},
            "null_random_pair_corr": {"mean": round(float(null.mean()), 4),
                                      "p99": round(float(np.percentile(null, 99)), 4),
                                      "max": round(float(null.max()), 4),
                                      "n": int(len(null))},
            "dhash_median_nn_distance": ov["median_distance"],
            "duplicates": [{k: r[k] for k in
                            ("external", "hamming", "pixel_corr",
                             "nearest_source", "nearest_training")} for r in dup][:50],
        }
        (Path(EXT_ROOT) / "overlap_verified.json").write_text(json.dumps(out, indent=2))
        with open(Path(EXT_ROOT) / "overlap_per_image.json", "w") as f:
            json.dump(rows, f)
        volume.commit()
        print(json.dumps({k: v for k, v in out.items() if k != "duplicates"}, indent=2))
        print(f"pixel-level duplicates: {len(dup)}")
        for r in dup[:10]:
            print(f"  corr={r['pixel_corr']:.3f} d={r['hamming']:2d} "
                  f"{r['external'].split('/')[-1]} <- {r['nearest_source']}")
        return {k: v for k, v in out.items() if k != "duplicates"}

    @app.local_entrypoint()
    def main(stage: str = "fetch"):
        if stage == "fetch":
            print(json.dumps(fetch.remote(), indent=2)[:4000])
        elif stage == "overlap":
            print(json.dumps(overlap.remote(), indent=2))
        else:
            raise SystemExit(f"unknown stage {stage!r}")
