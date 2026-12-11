#!/usr/bin/env python3
"""Content-only crop scan of a raw 1080p yuv420p file (no codec results used).

For the first N frames it builds two maps on the luma plane:
  detail : mean over frames of |dx| + |dy|   (spatial texture)
  motion : mean over frames 1..N-1 of |Y_t - Y_(t-1)|   (temporal change)
and ranks every WxH window (even offsets, default stride 20) by its mean of
each map. It also reports where a chosen window (default 580,450) falls.
"""
import argparse

import numpy as np

SRC_W, SRC_H = 1920, 1080


def window_means(m, w, h, stride):
    ii = np.zeros((m.shape[0] + 1, m.shape[1] + 1), dtype=np.float64)
    ii[1:, 1:] = m.cumsum(0).cumsum(1)
    out = []
    for y in range(0, SRC_H - h + 1, stride):
        for x in range(0, SRC_W - w + 1, stride):
            s = ii[y + h, x + w] - ii[y, x + w] - ii[y + h, x] + ii[y, x]
            out.append((s / (w * h), x, y))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--yuv", required=True)
    ap.add_argument("--frames", type=int, default=30)
    ap.add_argument("--width", type=int, default=240)
    ap.add_argument("--height", type=int, default=180)
    ap.add_argument("--stride", type=int, default=20)
    ap.add_argument("--x", type=int, default=580)
    ap.add_argument("--y", type=int, default=450)
    a = ap.parse_args()

    fsz = SRC_W * SRC_H * 3 // 2
    detail = np.zeros((SRC_H, SRC_W), dtype=np.float64)
    motion = np.zeros((SRC_H, SRC_W), dtype=np.float64)
    prev = None
    for t in range(a.frames):
        y = np.fromfile(a.yuv, dtype=np.uint8, count=SRC_W * SRC_H,
                        offset=t * fsz).astype(np.float32).reshape(SRC_H, SRC_W)
        g = np.zeros_like(y)
        g[:, :-1] += np.abs(np.diff(y, axis=1))
        g[:-1, :] += np.abs(np.diff(y, axis=0))
        detail += g
        if prev is not None:
            motion += np.abs(y - prev)
        prev = y
    detail /= a.frames
    motion /= max(a.frames - 1, 1)

    for name, m in (("detail (mean |dx|+|dy|)", detail), ("motion (mean |dY| per frame)", motion)):
        res = window_means(m, a.width, a.height, a.stride)
        vals = np.array([r[0] for r in res])
        mine = float(m[a.y:a.y + a.height, a.x:a.x + a.width].mean())
        pct = 100.0 * float((vals < mine).mean())
        print(f"\n{name}: {len(res)} windows, median {np.median(vals):.2f}, "
              f"min {vals.min():.2f}, max {vals.max():.2f}")
        print(f"  window ({a.x},{a.y}): {mine:.2f}  -> higher than {pct:.0f}% of all windows")
        for v, x, y in sorted(res, reverse=True)[:5]:
            print(f"  top: x={x:4d} y={y:4d}  {v:.2f}")
        for v, x, y in sorted(res)[:3]:
            print(f"  low: x={x:4d} y={y:4d}  {v:.2f}")


if __name__ == "__main__":
    main()
