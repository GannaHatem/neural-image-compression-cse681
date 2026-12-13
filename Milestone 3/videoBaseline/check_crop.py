#!/usr/bin/env python3
"""Visual sanity check for the HoneyBee crop. Writes PNGs and prints motion stats.
Usage: python check_crop.py --yuv HoneyBee.yuv --ref video_baseline_results/ref_rgb.npy
"""
import argparse
import subprocess

import numpy as np
from PIL import Image, ImageDraw

ap = argparse.ArgumentParser()
ap.add_argument("--yuv", required=True)
ap.add_argument("--ref", default="video_baseline_results/ref_rgb.npy")
ap.add_argument("--ffmpeg", default="ffmpeg")
ap.add_argument("--crop-x", type=int, default=840)
ap.add_argument("--crop-y", type=int, default=450)
ap.add_argument("--frame", type=int, default=0, help="which frame of the patch to draw the crop box on")
a = ap.parse_args()

ref = np.load(a.ref)                      # (T, H, W, 3)
T, H, W, _ = ref.shape

# 1) full first frame with the crop window drawn on it
raw = subprocess.run([a.ffmpeg, "-hide_banner", "-loglevel", "error",
                      "-f", "rawvideo", "-pix_fmt", "yuv420p", "-video_size", "1920x1080",
                      "-i", a.yuv, "-frames:v", "1", "-vf",
                      f"select=eq(n\\,{a.frame}),scale=in_range=tv:in_color_matrix=bt709:out_range=pc,format=rgb24",
                      "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
                     check=True, capture_output=True).stdout
full = Image.fromarray(np.frombuffer(raw, np.uint8).reshape(1080, 1920, 3))
ImageDraw.Draw(full).rectangle([a.crop_x, a.crop_y, a.crop_x + W, a.crop_y + H],
                               outline=(255, 0, 0), width=4)
full.resize((960, 540)).save(f"check_full_frame{a.frame}.png")

# 2) strip of frames across the patch, enlarged 2x
idx = [0, T // 3, 2 * T // 3, T - 1]
strip = np.concatenate([ref[i] for i in idx], axis=1)
Image.fromarray(strip).resize((strip.shape[1] * 2, strip.shape[0] * 2),
                              Image.NEAREST).save("check_patch_strip.png")

# 3) how much does the patch change over time, and how much detail does it have
f = ref.astype(np.float32)
diff = np.abs(np.diff(f, axis=0)).mean()
gx = np.abs(np.diff(f[0], axis=1)).mean()
print(f"mean |frame t+1 - frame t| : {diff:.2f}   (0 = static; >3 = clear motion)")
print(f"mean horizontal gradient   : {gx:.2f}   (<1 = very flat; >5 = detailed)")
print(f"pixel std of frame 0       : {f[0].std():.1f}")
print(f"wrote check_full_frame{a.frame}.png and check_patch_strip.png")