#!/usr/bin/env python3
"""Image rate-distortion plot: mean over the 24 Kodak images (M2 convention).

Each point is (mean of per-image bpp, mean of per-image PSNR). Curves join
sampled settings; they are NOT matched-rate comparisons (those are in the
matched_images tables). Neural curves use the compact 82-byte-header files
(raw_bytes, primary column of A7). HEVC without the SEI is solid (primary);
HEVC with the SEI is drawn lighter and dashed. The points actually plotted are
written to a CSV next to the figure.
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

PIX = 512 * 768


def read(p):
    return list(csv.DictReader(open(p)))


def baseline_curve(path, key):
    g = defaultdict(list)
    for r in read(path):
        g[float(r[key])].append((8 * float(r["file_bytes"]) / PIX, float(r["psnr_db"])))
    out = []
    for k in sorted(g):
        v = np.array(g[k])
        out.append((k, len(v), float(v[:, 0].mean()), float(v[:, 1].mean())))
    return out


def neural_curves(rows, bytecol):
    g = defaultdict(list)
    for r in rows:
        g[(int(r["width"]), int(r["bits"]))].append(
            (8 * float(r[bytecol]) / PIX, float(r["psnr_db"])))
    curves = defaultdict(list)
    for (w, b), v in sorted(g.items()):
        v = np.array(v)
        curves[w].append((b, len(v), float(v[:, 0].mean()), float(v[:, 1].mean())))
    return curves


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--neural", nargs="+", required=True)
    ap.add_argument("--jpeg", required=True, help="JPEG 4:4:4 records")
    ap.add_argument("--jpeg420", required=True, help="JPEG 4:2:0 records (A13)")
    ap.add_argument("--hevc-sei", required=True)
    ap.add_argument("--hevc-nosei", required=True)
    ap.add_argument("--with-ec", action="store_true",
                    help="also draw entropy-coded neural files (dotted, ablation)")
    ap.add_argument("--out", default="rd_images")
    a = ap.parse_args()

    neural = []
    for p in a.neural:
        neural += read(p)
    jpeg = baseline_curve(a.jpeg, "quality")
    j420 = baseline_curve(a.jpeg420, "quality")
    hs = baseline_curve(a.hevc_sei, "crf")
    hn = baseline_curve(a.hevc_nosei, "crf")
    raw = neural_curves(neural, "raw_bytes")
    ec = neural_curves(neural, "ec_bytes") if a.with_ec else {}
    for name, c in (("JPEG", jpeg), ("JPEG 4:2:0", j420), ("HEVC SEI", hs), ("HEVC no-SEI", hn)):
        bad = [x for x in c if x[1] != 24]
        print(f"{name}: {len(c)} settings; settings without 24 images: {len(bad)}")
    for w, c in raw.items():
        print(f"neural w{w}: settings {[(x[0], x[1]) for x in c]}")

    fig, ax = plt.subplots(figsize=(6.6, 4.4))
    ax.plot([x[2] for x in jpeg], [x[3] for x in jpeg], "s-", color="0.35", ms=4,
            lw=1.2, label="JPEG 4:4:4")
    ax.plot([x[2] for x in j420], [x[3] for x in j420], "D--", color="black", ms=3,
            lw=1.0, label="JPEG 4:2:0")
    ax.plot([x[2] for x in hs], [x[3] for x in hs], "^--", color="salmon", ms=4,
            lw=1.0, label="HEVC-intra (with SEI)")
    ax.plot([x[2] for x in hn], [x[3] for x in hn], "^-", color="crimson", ms=4,
            lw=1.4, label="HEVC-intra (no SEI)")
    colors = {32: "tab:blue", 64: "tab:orange", 128: "tab:green"}
    for w, c in sorted(raw.items()):
        ax.plot([x[2] for x in c], [x[3] for x in c], "o-", color=colors.get(w), ms=5,
                lw=1.4, label=f"Neural w{w} (compact)")
        for b, _, xr, yp in c:
            ax.annotate(f"{b}b", (xr, yp), textcoords="offset points", xytext=(4, -9),
                        fontsize=6, color=colors.get(w), bbox=dict(boxstyle="round,pad=0.1", fc="white", ec="none", alpha=0.8))
    for w, c in sorted(ec.items()):
        ax.plot([x[2] for x in c], [x[3] for x in c], "o:", color=colors.get(w), ms=3,
                lw=1.0, alpha=0.7, label=f"Neural w{w} (entropy-coded)")
    ax.set_xscale("log")
    ticks = [0.05, 0.1, 0.2, 0.5, 1, 2, 5]
    ax.xaxis.set_major_locator(FixedLocator(ticks))
    ax.xaxis.set_major_formatter(FixedFormatter([f"{t:g}" for t in ticks]))
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.set_xlabel("Mean bits per pixel (log scale; file bytes, all headers counted)")
    ax.set_ylabel("Mean RGB PSNR (dB)")
    ax.grid(True, which="both", alpha=0.25)
    ax.legend(fontsize=7, loc="lower right")
    fig.tight_layout()
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(str(out) + ".pdf")
    fig.savefig(str(out) + ".png", dpi=200)

    with open(str(out) + "_points.csv", "w", newline="") as f:
        w_ = csv.writer(f)
        w_.writerow(["series", "setting", "n_images", "mean_bpp", "mean_psnr_db"])
        for name, c in (("JPEG", jpeg), ("JPEG_420", j420), ("HEVC_SEI", hs), ("HEVC_noSEI", hn)):
            for k, n, x, y in c:
                w_.writerow([name, k, n, x, y])
        for tag, cs in (("neural_compact", raw), ("neural_ec", ec)):
            for wd, c in sorted(cs.items()):
                for b, n, x, y in c:
                    w_.writerow([f"{tag}_w{wd}", f"{b}bit", n, x, y])
    print(f"wrote {out}.pdf, {out}.png, {out}_points.csv")


if __name__ == "__main__":
    main()
