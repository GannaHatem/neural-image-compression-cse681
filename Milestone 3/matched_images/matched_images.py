#!/usr/bin/env python3
"""Image matched-rate comparison, PROTOCOL.md Section 4 + amendment A7.

For each image and neural configuration (width, bits), the baseline PSNR is
interpolated linearly against log10(rate) between that image's measured
baseline points, evaluated at the neural file's actual rate. No extrapolation:
a neural rate outside the measured baseline range is "unsupported" (counted
and reported, never dropped silently). delta = neural PSNR - baseline PSNR.

Two columns (A7):
  primary   : neural raw_bytes (compact 82-byte header) vs no-SEI HEVC and JPEG
  secondary : neural inr_bytes (M2 JSON-header file)    vs SEI HEVC and JPEG

Use --axis linear to match M2's rate axis (sanity check against M2 Table 4).
"""
import argparse
import csv
import math
from collections import defaultdict
from pathlib import Path

import numpy as np

PIX = 512 * 768  # every Kodak image has 393,216 pixels


def stem(name):
    return Path(name).stem


def pick(row, names, what, path):
    for n in names:
        if n in row:
            return n
    raise SystemExit(f"{path}: no {what} column among {names}; header is {list(row)}")


def load_baseline(path):
    rows = list(csv.DictReader(open(path)))
    c_img = pick(rows[0], ["image"], "image", path)
    c_b = pick(rows[0], ["file_bytes", "bytes", "size_bytes"], "bytes", path)
    c_p = pick(rows[0], ["psnr_db", "psnr"], "psnr", path)
    d = defaultdict(list)
    for r in rows:
        d[stem(r[c_img])].append((8 * float(r[c_b]) / PIX, float(r[c_p])))
    for k in d:
        d[k].sort()
    return d, len(rows)


def match(points, rate, axis):
    xs = np.array([p[0] for p in points])
    ys = np.array([p[1] for p in points])
    if rate < xs[0] or rate > xs[-1]:
        return None
    if axis == "log":
        return float(np.interp(math.log10(rate), np.log10(xs), ys))
    return float(np.interp(rate, xs, ys))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--neural", nargs="+", required=True, help="results.csv files (hdr82)")
    ap.add_argument("--hevc-sei", required=True)
    ap.add_argument("--hevc-nosei", required=True)
    ap.add_argument("--jpeg", required=True)
    ap.add_argument("--out", default="matched_images")
    ap.add_argument("--axis", choices=["log", "linear"], default="log")
    a = ap.parse_args()

    neural = []
    for p in a.neural:
        neural += list(csv.DictReader(open(p)))
    failed = [r for r in neural if r["lossless"] != "True"]
    print(f"neural rows: {len(neural)}; lossless-check failures: {len(failed)} "
          "(failures stay in the table)")

    jpeg, nj = load_baseline(a.jpeg)
    hs, nhs = load_baseline(a.hevc_sei)
    hn, nhn = load_baseline(a.hevc_nosei)
    print(f"baseline rows: JPEG {nj}, HEVC(SEI) {nhs}, HEVC(no SEI) {nhn}")

    columns = [("primary", "raw_bytes", {"JPEG": jpeg, "HEVC": hn}),
               ("secondary", "inr_bytes", {"JPEG": jpeg, "HEVC": hs})]
    configs = sorted({(int(r["width"]), int(r["bits"])) for r in neural})

    per_image, summary = [], []
    for cname, bcol, bases in columns:
        for bname, base in bases.items():
            for w, b in configs:
                rows = [r for r in neural if int(r["width"]) == w and int(r["bits"]) == b]
                deltas, rates, psnrs = [], [], []
                for r in rows:
                    img = stem(r["image"])
                    rate = 8 * float(r[bcol]) / PIX
                    psnr = float(r["psnr_db"])
                    rates.append(rate)
                    psnrs.append(psnr)
                    m = match(base[img], rate, a.axis)
                    d = None if m is None else psnr - m
                    if d is not None:
                        deltas.append(d)
                    per_image.append({"column": cname, "baseline": bname, "image": img,
                                      "width": w, "bits": b, "neural_bpp": rate,
                                      "neural_psnr": psnr,
                                      "baseline_psnr_at_rate": "unsupported" if m is None else m,
                                      "delta_db": "unsupported" if d is None else d,
                                      "lossless": r["lossless"]})
                summary.append({"column": cname, "baseline": bname, "width": w, "bits": b,
                                "images": len(rows), "supported": len(deltas),
                                "mean_delta_db": float(np.mean(deltas)) if deltas else "",
                                "mean_neural_bpp": float(np.mean(rates)),
                                "mean_neural_psnr": float(np.mean(psnrs))})

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    for name, data in (("matched_images_per_image.csv", per_image),
                       ("matched_images_summary.csv", summary)):
        with open(out / name, "w", newline="") as f:
            wtr = csv.DictWriter(f, fieldnames=list(data[0]))
            wtr.writeheader()
            wtr.writerows(data)

    for cname, _, _ in columns:
        print(f"\n[{cname}] axis={a.axis}   delta = neural - baseline (dB), supported/images")
        print("width bits |  JPEG n   delta |  HEVC n   delta")
        for w, b in configs:
            cells = []
            for bname in ("JPEG", "HEVC"):
                s = next(x for x in summary if x["column"] == cname and x["baseline"] == bname
                         and x["width"] == w and x["bits"] == b)
                d = "   --  " if s["mean_delta_db"] == "" else f"{s['mean_delta_db']:+7.2f}"
                cells.append(f"{s['supported']:>2}/{s['images']:<2} {d}")
            print(f"{w:>5} {b:>4} | {cells[0]} | {cells[1]}")
    print(f"\nwrote {out / 'matched_images_summary.csv'} and {out / 'matched_images_per_image.csv'}")


if __name__ == "__main__":
    main()
