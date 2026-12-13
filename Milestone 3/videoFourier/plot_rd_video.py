#!/usr/bin/env python3
"""Video rate-distortion plot: one 30-frame 240x180 HoneyBee patch.

x265: the 18-point grids (A8). No-SEI is solid (primary, A6/A9); with-SEI is
dashed. The grey band is the rate range below the lowest measured SEI-included
x265 rate, where the secondary comparison is unsupported.
Neural: SIREN (solid) and, with --fourier (A14), the Fourier-feature MLP (dashed)
on (x, y, t), compact 82-byte files. Each marker is the mean over
seeds 42/43/44; the error bar is +-1 SAMPLE standard deviation (n = 3, PROTOCOL
Section 5; no confidence intervals); faint dots are the individual seeds.
Rates are identical across seeds for a given (width, bits), so only the PSNR
carries an error bar. Curves join sampled settings and are not matched-rate
comparisons; those are in the matched_video tables.
"""
import argparse
import csv
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import FixedFormatter, FixedLocator, NullFormatter

PIX = 30 * 180 * 240


def read(p):
    return list(csv.DictReader(open(p)))


def x265_points(paths):
    pts = {}
    for p in paths:
        for r in read(p):
            pts[int(r["crf"])] = (8 * float(r["bytes"]) / PIX, float(r["psnr_db"]))
    return sorted(((k,) + v for k, v in pts.items()), key=lambda t: t[1])


def neural(rows, bytecol):
    g = defaultdict(list)
    for r in rows:
        g[(int(r["width"]), int(r["bits"]))].append(
            (8 * float(r[bytecol]) / PIX, float(r["psnr_db"])))
    curves = defaultdict(list)
    for (w, b), v in sorted(g.items()):
        v = np.array(v)
        sd = float(np.std(v[:, 1], ddof=1)) if len(v) >= 2 else 0.0
        curves[w].append((b, float(v[:, 0].mean()), float(v[:, 1].mean()), sd, v))
    return curves


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--neural", required=True, help="video_final_results.csv")
    ap.add_argument("--fourier", help="videoFourier/results_final/results.csv (A14)")
    ap.add_argument("--entropy", help="entropy_final/results.csv (needed for --with-ec)")
    ap.add_argument("--sei", required=True)
    ap.add_argument("--sei-extra", required=True)
    ap.add_argument("--nosei", required=True)
    ap.add_argument("--nosei-extra", required=True)
    ap.add_argument("--with-ec", action="store_true",
                    help="also draw entropy-coded neural files (dotted, ablation)")
    ap.add_argument("--out", default="rd_video")
    a = ap.parse_args()

    sei = x265_points([a.sei, a.sei_extra])
    nos = x265_points([a.nosei, a.nosei_extra])
    print(f"x265 points: SEI {len(sei)}, no-SEI {len(nos)}")
    raw = neural(read(a.neural), "file_bytes")
    ec = {}
    if a.with_ec:
        if not a.entropy:
            raise SystemExit("--with-ec needs --entropy")
        ec = neural(read(a.entropy), "ec_bytes")

    fig, ax = plt.subplots(figsize=(6.6, 4.4))
    sei_min = min(p[1] for p in sei)
    ax.axvspan(1e-3, sei_min, color="0.9", zorder=0)
    ax.text(sei_min * 0.93, 22.6, "no x265 (SEI) point\nat lower rates", fontsize=6,
            ha="right", va="bottom", color="0.4")
    ax.plot([p[1] for p in sei], [p[2] for p in sei], "^--", color="salmon", ms=4,
            lw=1.0, label="x265 medium (with SEI)")
    ax.plot([p[1] for p in nos], [p[2] for p in nos], "^-", color="crimson", ms=4,
            lw=1.4, label="x265 medium (no SEI)")
    for crf, x, y in nos:
        ax.annotate(str(crf), (x, y), textcoords="offset points", xytext=(-2, 4),
                    fontsize=5, color="crimson", ha="right", bbox=dict(boxstyle="round,pad=0.1", fc="white", ec="none", alpha=0.8))
    colors = {32: "tab:blue", 64: "tab:orange", 128: "tab:green"}
    for w, c in sorted(raw.items()):
        xs = [t[1] for t in c]
        ys = [t[2] for t in c]
        ax.errorbar(xs, ys, yerr=[t[3] for t in c], fmt="o-", color=colors.get(w), ms=5,
                    lw=1.4, capsize=2, label=f"SIREN w{w} (compact), mean $\\pm$ std, 3 seeds")
        for b, x, y, _, v in c:
            ax.plot(v[:, 0], v[:, 1], ".", color=colors.get(w), alpha=0.35, ms=3)
            ax.annotate(f"{b}b", (x, y), textcoords="offset points", xytext=(5, -9),
                        fontsize=6, color=colors.get(w), bbox=dict(boxstyle="round,pad=0.1", fc="white", ec="none", alpha=0.8))
    four = neural(read(a.fourier), "file_bytes") if a.fourier else {}
    for w, c in sorted(four.items()):
        ax.errorbar([t[1] for t in c], [t[2] for t in c], yerr=[t[3] for t in c], fmt="s--",
                    color=colors.get(w), mfc="white", ms=4, lw=1.1, capsize=2,
                    label=f"Fourier w{w} (compact), mean $\\pm$ std, 3 seeds")
    for w, c in sorted(ec.items()):
        ax.plot([t[1] for t in c], [t[2] for t in c], "o:", color=colors.get(w), ms=3,
                lw=1.0, alpha=0.7, label=f"SIREN w{w} (entropy-coded)")
    ax.set_xscale("log")
    ax.set_xlim(5e-3, 1.2)
    ticks = [0.006, 0.01, 0.02, 0.03, 0.05, 0.1, 0.2, 0.5, 1]
    ax.xaxis.set_major_locator(FixedLocator(ticks))
    ax.xaxis.set_major_formatter(FixedFormatter([f"{t:g}" for t in ticks]))
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.set_xlabel("Bits per pixel (log scale; file bytes, all headers counted)")
    ax.set_ylabel("RGB PSNR over all 30 frames (dB)")
    ax.grid(True, which="both", alpha=0.25)
    ax.legend(fontsize=6, loc="upper left" if four else "lower right")
    fig.tight_layout()
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(str(out) + ".pdf")
    fig.savefig(str(out) + ".png", dpi=200)

    with open(str(out) + "_points.csv", "w", newline="") as f:
        w_ = csv.writer(f)
        w_.writerow(["series", "setting", "bpp", "psnr_db", "std_db_over_seeds"])
        for name, c in (("x265_SEI", sei), ("x265_noSEI", nos)):
            for crf, x, y in c:
                w_.writerow([name, f"crf{crf}", x, y, ""])
        for tag, cs in (("neural_compact", raw), ("fourier_compact", four), ("neural_ec", ec)):
            for wd, c in sorted(cs.items()):
                for b, x, y, s, _ in c:
                    w_.writerow([f"{tag}_w{wd}", f"{b}bit", x, y, s])
    print(f"wrote {out}.pdf, {out}.png, {out}_points.csv")


if __name__ == "__main__":
    main()
