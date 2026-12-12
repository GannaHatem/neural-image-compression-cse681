#!/usr/bin/env python3
"""Timing table, PROTOCOL.md Section 7.

Training (fit), quantize+pack, entropy coding and decoding are separate rows.
Every row states its hardware. Every cell is median (min-max) over the listed
n, because the timings are noisy (about 20-30 percent in the clean video
session, more in the image refits) and no finer claim is made.

Image refits:  quantize+pack = encode_seconds - training_seconds (the image
               CSV's encode_seconds includes the fit).
Video fits:    encode_seconds is quantize+pack only (separate from training).
"""
import argparse
import csv
import glob
from pathlib import Path

import numpy as np


def read(p):
    return list(csv.DictReader(open(p)))


def stats(v):
    v = np.array(v, dtype=float)
    return {"n": len(v), "median": float(np.median(v)), "min": float(v.min()),
            "max": float(v.max()), "mean": float(v.mean()),
            "sd": float(v.std(ddof=1)) if len(v) > 1 else float("nan")}


def g(x):
    return f"{x:.3g}"


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--image-dirs", nargs="+", required=True,
                    help="folders containing kodim*/width*.csv (image refits)")
    ap.add_argument("--image-entropy", nargs="+", required=True, help="image_entropy results.csv files")
    ap.add_argument("--video-timing", nargs="+", required=True, help="video_timing_*/results.csv")
    ap.add_argument("--video-entropy", required=True, help="entropy_final/results.csv")
    ap.add_argument("--x265", required=True, help="m3_video_baseline_v2/x265_results.csv")
    ap.add_argument("--jpeg-m2", help="M2 jpeg_all.csv (encode time)")
    ap.add_argument("--hevc-m2", help="M2 hevc_all.csv (encode and decode time)")
    ap.add_argument("--hw-i7", default="Core i7-1165G7 (4C/8T), 16 GB; Python 3.11.9, PyTorch 2.7.1, NumPy 2.4.4")
    ap.add_argument("--hw-ryzen", default="Ryzen 5 7520U, 8 GB; as recorded in the M2 report")
    ap.add_argument("--out", default="timing_table")
    a = ap.parse_args()

    rows = []

    def add(item, hw, stage, vals):
        s = stats(vals)
        rows.append({"item": item, "hardware": hw, "stage": stage, **s})

    # --- image refits (Fourier MLP), same laptop as the video fits, different session
    img = []
    for d in a.image_dirs:
        for p in sorted(glob.glob(str(Path(d) / "kodim*" / "width*.csv"))):
            img += read(p)
    for w in sorted({int(r["width"]) for r in img}):
        rw = [r for r in img if int(r["width"]) == w]
        per_image = {}
        for r in rw:
            per_image.setdefault(r["image"], float(r["training_seconds"]))
        item = f"Fourier MLP w{w}, image refit"
        add(item, a.hw_i7, "fit (training), per image", list(per_image.values()))
        add(item, a.hw_i7, "quantize + pack",
            [float(r["encode_seconds"]) - float(r["training_seconds"]) for r in rw])
        add(item, a.hw_i7, "decode (full image)", [float(r["decode_seconds"]) for r in rw])

    ie = []
    for p in a.image_entropy:
        ie += read(p)
    for w in sorted({int(r["width"]) for r in ie}):
        rw = [r for r in ie if int(r["width"]) == w]
        item = f"Fourier MLP w{w}, image entropy coding"
        add(item, a.hw_i7, "entropy encode", [float(r["encode_seconds"]) for r in rw])
        add(item, a.hw_i7, "entropy decode", [float(r["decode_seconds"]) for r in rw])

    # --- video (SIREN), clean session
    vt = []
    for p in a.video_timing:
        vt += read(p)
    ve = read(a.video_entropy)
    for w in sorted({int(r["width"]) for r in vt}):
        rw = [r for r in vt if int(r["width"]) == w]
        per_seed = {}
        for r in rw:
            per_seed.setdefault(r["seed"], (float(r["training_seconds"]), float(r["training_cpu_seconds"])))
        item = f"SIREN w{w}, video"
        add(item, a.hw_i7, "fit wall-clock, per seed", [v[0] for v in per_seed.values()])
        add(item, a.hw_i7, "fit CPU-seconds (all threads), per seed", [v[1] for v in per_seed.values()])
        add(item, a.hw_i7, "quantize + pack", [float(r["encode_seconds"]) for r in rw])
        add(item, a.hw_i7, "decode (30 frames)", [float(r["decode_seconds"]) for r in rw])
        re_ = [r for r in ve if int(r["width"]) == w]
        add(item, a.hw_i7, "entropy encode", [float(r["encode_seconds"]) for r in re_])
        add(item, a.hw_i7, "entropy decode", [float(r["decode_seconds"]) for r in re_])

    xr = read(a.x265)
    add("x265 medium, video patch", a.hw_i7, "encode (ffmpeg process, 16 CRFs)", [float(r["encode_s"]) for r in xr])
    add("x265 medium, video patch", a.hw_i7, "decode (ffmpeg process, 16 CRFs)", [float(r["decode_s"]) for r in xr])

    if a.jpeg_m2:
        add("JPEG, Kodak (M2 run)", a.hw_ryzen, "encode (in memory)",
            [float(r["encode_seconds"]) for r in read(a.jpeg_m2)])
    if a.hevc_m2:
        hr = read(a.hevc_m2)
        add("HEVC-intra, Kodak (M2 run)", a.hw_ryzen, "encode (ffmpeg process)", [float(r["encode_seconds"]) for r in hr])
        add("HEVC-intra, Kodak (M2 run)", a.hw_ryzen, "decode (ffmpeg process)", [float(r["decode_seconds"]) for r in hr])

    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(str(out) + ".csv", "w", newline="") as f:
        w_ = csv.DictWriter(f, fieldnames=list(rows[0]))
        w_.writeheader()
        w_.writerows(rows)

    lines = ["\\begin{tabular}{@{}llrl@{}}", "\\toprule",
             "\\textbf{Item} & \\textbf{Stage} & \\textbf{n} & \\textbf{median (min--max), s} \\\\"]
    last_hw = None
    for r in rows:
        if r["hardware"] != last_hw:
            lines += ["\\midrule", f"\\multicolumn{{4}}{{@{{}}l}}{{\\textit{{{r['hardware']}}}}} \\\\"]
            last_hw = r["hardware"]
        lines.append(f"{r['item']} & {r['stage']} & {r['n']} & "
                     f"{g(r['median'])} ({g(r['min'])}--{g(r['max'])}) \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    Path(str(out) + ".tex").write_text("\n".join(lines) + "\n")

    for r in rows:
        print(f"{r['item']:<42} {r['stage']:<42} n={r['n']:<3} "
              f"median {g(r['median'])} ({g(r['min'])}-{g(r['max'])})")
    print(f"\nwrote {out}.csv and {out}.tex")


if __name__ == "__main__":
    main()
