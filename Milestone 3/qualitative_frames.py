#!/usr/bin/env python3
"""Qualitative frames, PROTOCOL.md Section 8 and amendment A11.

Columns: frames 0, 15, 29 and the worst frame (lowest per-frame RGB PSNR of the
run given by --worst-from). Rows: the original, each neural run, and an x265
stream. Every cell shows that row's PSNR for that frame, so failures are visible.
The x265 stream is decoded to RGB the same way as in videoBaseline.py.
Neural streams are decoded with video_codec.read_bitstream / reconstruct.
"""
import argparse
import csv
import subprocess
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

PIX = 30 * 180 * 240


def psnr(mse):
    return float("inf") if mse == 0 else float(10 * np.log10(255.0 ** 2 / mse))


def per_frame_mse(ref, dec):
    return ((dec.astype(np.float64) - ref.astype(np.float64)) ** 2).reshape(len(ref), -1).mean(1)


def split(spec):
    label, _, path = spec.partition("=")
    if not path:
        raise SystemExit(f"expected LABEL=PATH, got {spec!r}")
    return label, Path(path)


def decode_neural(vc, path):
    model, meta = vc.read_bitstream(path)
    dec = vc.reconstruct(model, int(meta["width_pixels"]), int(meta["height"]), int(meta["frames"]))
    dec = np.asarray(dec)
    if dec.dtype != np.uint8:
        dec = np.clip(np.rint(dec), 0, 255).astype(np.uint8)
    return dec


def decode_x265(ffmpeg, path, shape):
    out = subprocess.run([ffmpeg, "-hide_banner", "-loglevel", "error", "-f", "hevc",
                          "-i", str(path), "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
                         check=True, capture_output=True).stdout
    arr = np.frombuffer(out, dtype=np.uint8)
    if arr.size != int(np.prod(shape)):
        raise SystemExit(f"{path}: decoded size mismatch")
    return arr.reshape(shape)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--ref", required=True, help="frozen ref_rgb.npy")
    ap.add_argument("--codec-dir", required=True, help="folder containing video_codec.py")
    ap.add_argument("--neural", nargs="+", required=True, metavar="LABEL=PATH.vnr")
    ap.add_argument("--x265", nargs="*", default=[], metavar="LABEL=PATH.hevc")
    ap.add_argument("--ffmpeg", default="ffmpeg")
    ap.add_argument("--worst-from", help="neural label that defines the worst frame (default: first)")
    ap.add_argument("--frames", type=int, nargs="+", default=[0, 15, 29])
    ap.add_argument("--out", default="qualitative")
    a = ap.parse_args()

    ref = np.load(a.ref)
    sys.path.insert(0, str(Path(a.codec_dir).resolve()))
    import video_codec as vc  # noqa: E402

    runs = []  # (label, frames, bytes)
    for spec in a.neural:
        label, p = split(spec)
        dec = decode_neural(vc, p)
        if dec.shape != ref.shape:
            raise SystemExit(f"{label}: decoded shape {dec.shape} != reference {ref.shape}")
        runs.append((label, dec, p.stat().st_size))
    for spec in a.x265:
        label, p = split(spec)
        runs.append((label, decode_x265(a.ffmpeg, p, ref.shape), p.stat().st_size))

    stats = {}
    for label, dec, nbytes in runs:
        mse = per_frame_mse(ref, dec)
        stats[label] = {"frame_psnr": [psnr(m) for m in mse], "all_psnr": psnr(mse.mean()),
                        "bpp": 8 * nbytes / PIX}
        print(f"{label}: {stats[label]['bpp']:.6f} bpp, {stats[label]['all_psnr']:.6f} dB "
              "(all frames; compare with the results CSV)")

    wl = a.worst_from or runs[0][0]
    worst = int(np.argmin(stats[wl]["frame_psnr"]))
    cols = list(a.frames) + [worst]
    print(f"worst frame of {wl}: {worst} ({stats[wl]['frame_psnr'][worst]:.2f} dB)")

    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(str(out) + "_frame_psnr.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["run", "bpp", "psnr_all_frames_db"] + [f"frame{t}" for t in range(len(ref))])
        for label, _, _ in runs:
            s = stats[label]
            w.writerow([label, s["bpp"], s["all_psnr"]] + s["frame_psnr"])

    rows = [("original", ref, None)] + [(l, d, stats[l]) for l, d, _ in runs]
    fig, axes = plt.subplots(len(rows), len(cols), figsize=(2.3 * len(cols), 1.85 * len(rows) + 0.4))
    for i, (label, frames, s) in enumerate(rows):
        for j, t in enumerate(cols):
            ax = axes[i][j]
            ax.imshow(frames[t], interpolation="nearest")
            ax.set_xticks([])
            ax.set_yticks([])
            if i == 0:
                ax.set_title(f"worst frame ({t})" if j == len(cols) - 1 else f"frame {t}", fontsize=8)
            if s is not None:
                ax.text(0.02, 0.03, f"{s['frame_psnr'][t]:.2f} dB", transform=ax.transAxes, fontsize=6,
                        color="black", va="bottom",
                        bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.85))
        name = label if s is None else f"{label}\n{s['bpp']:.4f} bpp\n{s['all_psnr']:.2f} dB (all)"
        axes[i][0].set_ylabel(name, fontsize=6.5, rotation=0, ha="right", va="center", labelpad=6)
    fig.tight_layout()
    fig.savefig(str(out) + ".pdf")
    fig.savefig(str(out) + ".png", dpi=200)
    print(f"wrote {out}.pdf, {out}.png, {out}_frame_psnr.csv")


if __name__ == "__main__":
    main()
