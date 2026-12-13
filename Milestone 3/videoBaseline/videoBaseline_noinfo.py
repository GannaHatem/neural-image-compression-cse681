#!/usr/bin/env python3
"""
M3 video baseline: UVG HoneyBee patch + x265 (medium, no B-frames) at several CRFs.

Pipeline (documented protocol)
  1. Read the first N frames of the raw 1080p 8-bit YUV 4:2:0 file, crop a
     W x H window (default 240 wide x 180 high), and convert to 8-bit RGB
     (BT.709, limited -> full range) with ffmpeg. This RGB patch is the single
     reference used by BOTH the baseline and the neural codec (ref_rgb.npy).
  2. Encode the RGB patch with libx265: preset medium, yuv444p (as in M2),
     bframes=0, one IDR + P frames (keyint=30, scenecut=0), pools=4,
     frame-threads=1, at each CRF.
  3. Decode the raw HEVC stream back to RGB with ffmpeg (same swscale defaults
     in both directions, as in the M2 image baseline).
  4. Rate : bpp = 8 * raw_hevc_stream_bytes / (T * H * W), headers included.
     PSNR : 10 log10(255^2 / MSE), MSE averaged over all frames, pixels and RGB
            channels (same definition as M2). Mean per-frame PSNR is also logged.
  5. Encode time = wall clock of the ffmpeg encode process (includes process
     overhead, as in M2).

Usage
  python m3_video_baseline.py \
      --yuv HoneyBee_1920x1080_120fps_420_8bit_YUV.yuv --out m3_video_baseline
"""
import argparse
import csv
import json
import subprocess
import time
from pathlib import Path

import numpy as np

SRC_W, SRC_H = 1920, 1080
FFMPEG = "ffmpeg"  # overridden by --ffmpeg


def run(cmd, **kw):
    return subprocess.run(cmd, check=True, capture_output=True, **kw)


def ffmpeg_version():
    out = run([FFMPEG, "-version"]).stdout.decode()
    return out.splitlines()[0]


def extract_reference(yuv, out_dir, x, y, w, h, frames):
    """Crop + convert the first `frames` frames to RGB; return uint8 (T,H,W,3)."""
    if x % 2 or y % 2 or w % 2 or h % 2:
        raise ValueError("crop offsets and size must be even for 4:2:0 chroma")
    if x + w > SRC_W or y + h > SRC_H:
        raise ValueError("crop window outside the 1920x1080 frame")
    ref_rgb = out_dir / "ref.rgb"
    vf = (f"crop={w}:{h}:{x}:{y},"
          "scale=in_range=tv:in_color_matrix=bt709:out_range=pc,format=rgb24")
    run([FFMPEG, "-y", "-hide_banner", "-loglevel", "error",
         "-f", "rawvideo", "-pix_fmt", "yuv420p",
         "-video_size", f"{SRC_W}x{SRC_H}", "-i", str(yuv),
         "-vf", vf, "-frames:v", str(frames),
         "-f", "rawvideo", "-pix_fmt", "rgb24", str(ref_rgb)])
    arr = np.fromfile(ref_rgb, dtype=np.uint8)
    if arr.size != frames * h * w * 3:
        raise RuntimeError(f"expected {frames} frames, got {arr.size / (h * w * 3):.2f}"
                           " (is the file shorter than 30 frames or the wrong size?)")
    return arr.reshape(frames, h, w, 3)


def encode(ref_rgb_path, hevc_path, crf, w, h, fps):
    params = ("bframes=0:keyint=30:min-keyint=30:scenecut=0:"
              "pools=4:frame-threads=1:no-info=1:log-level=error")
    cmd = [FFMPEG, "-y", "-hide_banner", "-loglevel", "error",
           "-f", "rawvideo", "-pix_fmt", "rgb24",
           "-video_size", f"{w}x{h}", "-framerate", str(fps),
           "-i", str(ref_rgb_path),
           "-c:v", "libx265", "-preset", "medium", "-pix_fmt", "yuv444p",
           "-crf", str(crf), "-x265-params", params,
           "-f", "hevc", str(hevc_path)]
    t0 = time.perf_counter()
    run(cmd)
    return time.perf_counter() - t0


def decode(hevc_path, w, h, frames):
    out = run([FFMPEG, "-hide_banner", "-loglevel", "error",
               "-f", "hevc", "-i", str(hevc_path),
               "-f", "rawvideo", "-pix_fmt", "rgb24", "-"]).stdout
    arr = np.frombuffer(out, dtype=np.uint8)
    if arr.size != frames * h * w * 3:
        raise RuntimeError("decoded frame count mismatch")
    return arr.reshape(frames, h, w, 3)


def psnr_from_mse(mse):
    return float("inf") if mse == 0 else 10 * np.log10(255.0 ** 2 / mse)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--yuv", required=True, help="raw 1920x1080 yuv420p 8-bit file")
    ap.add_argument("--out", default="m3_video_baseline")
    ap.add_argument("--ffmpeg", default="ffmpeg",
                    help="path to ffmpeg.exe if it is not on PATH")
    ap.add_argument("--frames", type=int, default=30)
    ap.add_argument("--width", type=int, default=240)
    ap.add_argument("--height", type=int, default=180)
    ap.add_argument("--crop-x", type=int, default=840, help="left offset (even)")
    ap.add_argument("--crop-y", type=int, default=450, help="top offset (even)")
    ap.add_argument("--fps", type=int, default=120)
    ap.add_argument("--crfs", type=int, nargs="+",
                    default=[10, 20, 25, 30, 35, 40, 45, 51])
    a = ap.parse_args()
    global FFMPEG
    FFMPEG = a.ffmpeg
    try:
        ffmpeg_version()
    except FileNotFoundError:
        raise SystemExit("ffmpeg not found. Install it or pass --ffmpeg C:\\path\\to\\ffmpeg.exe")

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    T, H, W = a.frames, a.height, a.width

    ref = extract_reference(Path(a.yuv), out, a.crop_x, a.crop_y, W, H, T)
    np.save(out / "ref_rgb.npy", ref)
    meta = {"source": Path(a.yuv).name, "frames": T, "height": H, "width": W,
            "crop_x": a.crop_x, "crop_y": a.crop_y, "fps": a.fps,
            "ffmpeg": ffmpeg_version(),
            "x265": "preset=medium pix_fmt=yuv444p bframes=0 keyint=30 "
                    "min-keyint=30 scenecut=0 pools=4 frame-threads=1"}
    (out / "protocol.json").write_text(json.dumps(meta, indent=2))
    print(json.dumps(meta, indent=2))

    rows = []
    for crf in a.crfs:
        hevc = out / f"crf{crf}.hevc"
        enc_s = encode(out / "ref.rgb", hevc, crf, W, H, a.fps)
        t0 = time.perf_counter()
        dec = decode(hevc, W, H, T)
        dec_s = time.perf_counter() - t0
        err = (dec.astype(np.float64) - ref.astype(np.float64)) ** 2
        mse = err.mean()
        per_frame = [psnr_from_mse(err[t].mean()) for t in range(T)]
        nbytes = hevc.stat().st_size
        row = {"codec": "x265", "crf": crf, "bytes": nbytes,
               "bpp": 8 * nbytes / (T * H * W),
               "psnr_db": psnr_from_mse(mse),
               "psnr_mean_frame_db": float(np.mean(per_frame)),
               "encode_s": enc_s, "decode_s": dec_s}
        rows.append(row)
        print(f"CRF {crf:2d}: {row['bpp']:.4f} bpp  {row['psnr_db']:.2f} dB  "
              f"enc {enc_s:.2f}s  ({nbytes} bytes)")

    with open(out / "x265_results.csv", "w", newline="") as f:
        wtr = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        wtr.writeheader()
        wtr.writerows(rows)
    print(f"wrote {out / 'x265_results.csv'}")


if __name__ == "__main__":
    main()
