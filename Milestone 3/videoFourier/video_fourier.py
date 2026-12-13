#!/usr/bin/env python3
"""PROTOCOL.md amendment A14: Fourier-feature ReLU MLP on (x, y, t) for the HoneyBee patch.

The network is the M2 image network (m2_codec.FourierMLP) with a third input.
Training loop, weight packing and PSNR come from the SIREN video codec
(videoCodec/video_codec.py), so only the model differs in the pipeline.

Each row of results.csv is a full round trip: quantize -> write file -> read
the file into a fresh model -> decode all frames -> RGB PSNR.

File (VNF2): the same 82-byte header layout as VNR2, then packed tensors.
  4 bytes magic, then arch id, bits, width, frames, height, width in pixels,
  number of frequencies; then (min, max) float32 for each of the 8 tensors.
"""
import argparse
import csv
import hashlib
import json
import platform
import struct
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "videoCodec"))
sys.path.insert(0, str(HERE.parent.parent / "Milestone 2"))
import video_codec as vc            # noqa: E402
from m2_codec import FourierMLP     # noqa: E402

MAGIC = b"VNF2"
ARCH_FOURIER3 = 2
FREQS = 8
REFERENCE_SHA256 = "8be785ecda1ebd40c5f61eeb888e96e2a4e727f66967000cc3bc957e35eafb6b"


class VideoFourier(FourierMLP):
    """M2 model; only the first layer changes, from 32 to 48 input features."""

    def __init__(self, width):
        super().__init__(width, FREQS)
        self.net[0] = nn.Linear(3 * 2 * FREQS, width)


def coordinates(indices, width, height, frames):
    """(x, y, t) in [0, 1], the M2 convention."""
    t = torch.div(indices, width * height, rounding_mode="floor")
    within = indices.remainder(width * height)
    x = within.remainder(width)
    y = torch.div(within, width, rounding_mode="floor")
    return torch.stack((x.float() / max(width - 1, 1),
                        y.float() / max(height - 1, 1),
                        t.float() / max(frames - 1, 1)), dim=1)


@torch.inference_mode()
def reconstruct(model, width, height, frames):
    total = width * height * frames
    out = np.empty((total, 3), dtype=np.uint8)
    for start in range(0, total, 8192):
        end = min(start + 8192, total)
        rgb = model(coordinates(torch.arange(start, end), width, height, frames)).numpy()
        out[start:end] = np.clip(np.rint(rgb * 255), 0, 255).astype(np.uint8)
    return out.reshape(frames, height, width, 3)


def write_bitstream(model, path, frames, height, width, bits):
    hidden = model.net[0].out_features
    blob = MAGIC + vc.COMPACT_FIXED.pack(ARCH_FOURIER3, bits, hidden, frames, height, width, float(FREQS))
    payload = b""
    for _, parameter in model.named_parameters():
        lo, hi, data = vc.pack_tensor(parameter.detach().numpy(), bits)
        blob += struct.pack("<ff", lo, hi)
        payload += data
    path.write_bytes(blob + payload)


def read_bitstream(path):
    raw = path.read_bytes()
    if raw[:4] != MAGIC:
        raise ValueError("Not a VNF2 bitstream")
    arch, bits, hidden, frames, height, width, freqs = vc.COMPACT_FIXED.unpack_from(raw, 4)
    if arch != ARCH_FOURIER3 or freqs != FREQS or not 1 <= bits <= 16:
        raise ValueError("Unsupported VNF2 header")
    model = VideoFourier(hidden)
    parameters = list(model.parameters())
    fixed_end = 4 + vc.COMPACT_FIXED.size
    header_bytes = fixed_end + 8 * len(parameters)
    pos = header_bytes
    with torch.no_grad():
        for i, parameter in enumerate(parameters):
            lo, hi = struct.unpack_from("<ff", raw, fixed_end + 8 * i)
            count = parameter.numel()
            size = (count * bits + 7) // 8
            values = vc.unpack_tensor(raw[pos:pos + size], count, bits, lo, hi)
            parameter.copy_(torch.from_numpy(values.reshape(parameter.shape).astype(np.float32)))
            pos += size
    if pos != len(raw):
        raise ValueError("Unexpected payload length")
    meta = {"width": hidden, "bits": bits, "frames": frames, "height": height,
            "width_pixels": width, "header_bytes": header_bytes}
    return model.eval(), meta


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--reference", type=Path, default=vc.DEFAULT_REFERENCE)
    ap.add_argument("--out", type=Path, default=HERE / "results_final")
    ap.add_argument("--widths", type=int, nargs="+", default=[32, 64, 128])
    ap.add_argument("--bits", type=int, nargs="+", default=[6, 8, 10, 12])
    ap.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    ap.add_argument("--steps", type=int, default=5000)
    ap.add_argument("--batch", type=int, default=2048)
    ap.add_argument("--learning-rate", type=float, default=1e-3)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--allow-other-reference", action="store_true",
                    help="testing only: skip the check of the reference pixels")
    a = ap.parse_args()

    reference = vc.load_reference(a.reference)
    digest = hashlib.sha256(reference.tobytes()).hexdigest()
    if digest != REFERENCE_SHA256 and not a.allow_other_reference:
        raise SystemExit(f"STOP: reference pixels differ from the frozen reference ({digest})")
    if a.out.exists():
        raise SystemExit(f"{a.out} already exists; nothing is overwritten.")
    a.out.mkdir(parents=True)
    torch.set_num_threads(a.threads)

    frames, height, width, _ = reference.shape
    pixels = torch.from_numpy(reference.copy()).float().reshape(-1, 3) / 255.0
    config = {"model": "Fourier MLP (x,y,t), frequencies 2^k*pi k=0..7, 3 ReLU layers, sigmoid",
              "coordinates": "[0,1]", "reference_sha256": digest, "widths": a.widths,
              "bits": a.bits, "seeds": a.seeds, "steps": a.steps, "batch_size": a.batch,
              "learning_rate": a.learning_rate, "threads": a.threads, "torch": torch.__version__,
              "numpy": np.__version__, "python": platform.python_version(),
              "platform": platform.platform()}
    (a.out / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")

    with (a.out / "results.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=vc.CSV_FIELDS)
        writer.writeheader()
        for seed in a.seeds:
            for w in a.widths:
                torch.manual_seed(seed)
                model = VideoFourier(w)
                params = sum(p.numel() for p in model.parameters())
                optimizer = torch.optim.Adam(model.parameters(), lr=a.learning_rate)
                start, cpu_start = time.perf_counter(), time.process_time()
                for step in range(1, a.steps + 1):
                    idx = torch.randint(0, pixels.shape[0], (a.batch,))
                    loss = (model(coordinates(idx, width, height, frames)) - pixels[idx]).square().mean()
                    optimizer.zero_grad(set_to_none=True)
                    loss.backward()
                    optimizer.step()
                    if step % 500 == 0 or step == a.steps:
                        print(f"seed={seed} width={w} step={step}/{a.steps} "
                              f"batch_mse={loss.item():.6f} elapsed={time.perf_counter() - start:.1f}s",
                              flush=True)
                train_s, train_cpu = time.perf_counter() - start, time.process_time() - cpu_start

                for bits in a.bits:
                    path = a.out / f"w{w}_b{bits}_lr{a.learning_rate:g}_s{seed}.vnf"
                    t0 = time.perf_counter()
                    write_bitstream(model, path, frames, height, width, bits)
                    enc_s = time.perf_counter() - t0
                    t0 = time.perf_counter()
                    decoder, meta = read_bitstream(path)
                    decoded = reconstruct(decoder, meta["width_pixels"], meta["height"], meta["frames"])
                    dec_s = time.perf_counter() - t0
                    volume, mean_frame = vc.psnr(reference, decoded)
                    size = path.stat().st_size
                    writer.writerow({
                        "width": w, "bits": bits, "steps": a.steps, "seed": seed,
                        "learning_rate": f"{a.learning_rate:g}", "header_format": "compact",
                        "params": params, "training_seconds": f"{train_s:.6f}",
                        "training_cpu_seconds": f"{train_cpu:.6f}", "encode_seconds": f"{enc_s:.6f}",
                        "decode_seconds": f"{dec_s:.6f}", "file_bytes": size,
                        "header_bytes": meta["header_bytes"],
                        "bpp": f"{8 * size / (frames * height * width):.9f}",
                        "psnr_db": f"{volume:.6f}", "psnr_mean_frame_db": f"{mean_frame:.6f}"})
                    f.flush()
                    print(f"  w{w} {bits}-bit seed {seed}: {size} bytes, {volume:.2f} dB", flush=True)
    print(f"done: {a.out / 'results.csv'}")


if __name__ == "__main__":
    main()
