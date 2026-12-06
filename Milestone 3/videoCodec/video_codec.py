#!/usr/bin/env python3
"""Fit, encode, and independently decode a quantized SIREN for the HoneyBee patch.

Quick round-trip smoke test:
  python video_codec.py --widths 8 --bits 8 --steps 2 --batch 32 --threads 1 --out smoke
  python video_codec.py --decode smoke/w8_b8_lr0.0002_s42.vnr --decoded-out smoke/decoded.npy

Full CPU sweep (defaults: bits 6 8 10 12, learning rate 2e-4, seed 42):
  python video_codec.py --widths 32 64 128 --steps 5000 --seeds 42 43 44 \
      --threads 4 --out video_codec_results

Learning-rate check on this patch (the 2e-4 default comes from the M2 image study):
  python video_codec.py --widths 64 --bits 8 --learning-rates 2e-4 5e-4 1e-3 \
      --out video_lr_check

Bitstream formats
  VNR2 (default, --header compact): 82-byte fixed header, then packed tensors.
        Tensor shapes and payload sizes are derived from the stored width, so
        no names, shapes, seed, steps or fps are stored.
  VNR1 (--header json): the original JSON header (about 1 KB). Still decodable.
"""
import argparse
import csv
import json
import math
import os
import platform
import struct
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn


HERE = Path(__file__).resolve().parent
DEFAULT_REFERENCE = (
    HERE.parent / "videoBaseline" / "video_baseline_results" / "ref_rgb.npy"
)
MAGIC_JSON = b"VNR1"
MAGIC_COMPACT = b"VNR2"
ARCH_SIREN3 = 1
# arch id, bits, hidden width, frames, height, width in pixels, w0
COMPACT_FIXED = struct.Struct("<BBHHHHf")
COORDINATE_CONVENTION = "x,y,t normalized to [-1,1]"
W0 = 30.0
CSV_FIELDS = [
    "width", "bits", "steps", "seed", "learning_rate", "header_format", "params",
    "training_seconds", "training_cpu_seconds", "encode_seconds", "decode_seconds",
    "file_bytes", "header_bytes", "bpp", "psnr_db", "psnr_mean_frame_db",
]


class VideoSiren(nn.Module):
    def __init__(self, width: int, w0: float = W0):
        super().__init__()
        self.w0 = w0
        self.l1 = nn.Linear(3, width)
        self.l2 = nn.Linear(width, width)
        self.l3 = nn.Linear(width, width)
        self.out = nn.Linear(width, 3)
        with torch.no_grad():
            self.l1.weight.uniform_(-1.0 / 3, 1.0 / 3)
            for layer in (self.l2, self.l3, self.out):
                bound = math.sqrt(6.0 / layer.in_features) / w0
                layer.weight.uniform_(-bound, bound)

    def forward(self, coords: torch.Tensor) -> torch.Tensor:
        x = torch.sin(self.w0 * self.l1(coords))
        x = torch.sin(self.w0 * self.l2(x))
        x = torch.sin(self.w0 * self.l3(x))
        return self.out(x) + 0.5


def tensor_layout(width: int) -> list[tuple[str, tuple[int, ...]]]:
    """Parameter names and shapes, in storage order, for a given hidden width."""
    return [
        ("l1.weight", (width, 3)), ("l1.bias", (width,)),
        ("l2.weight", (width, width)), ("l2.bias", (width,)),
        ("l3.weight", (width, width)), ("l3.bias", (width,)),
        ("out.weight", (3, width)), ("out.bias", (3,)),
    ]


def coordinates(indices: torch.Tensor, width: int, height: int, frames: int) -> torch.Tensor:
    frame_size = width * height
    t = torch.div(indices, frame_size, rounding_mode="floor")
    within_frame = indices.remainder(frame_size)
    x = within_frame.remainder(width)
    y = torch.div(within_frame, width, rounding_mode="floor")
    return torch.stack(
        (
            x.float() / max(width - 1, 1) * 2 - 1,
            y.float() / max(height - 1, 1) * 2 - 1,
            t.float() / max(frames - 1, 1) * 2 - 1,
        ),
        dim=1,
    )


def reconstruct(model: VideoSiren, width: int, height: int, frames: int) -> np.ndarray:
    total = width * height * frames
    out = np.empty((total, 3), dtype=np.uint8)
    device = next(model.parameters()).device
    with torch.inference_mode():
        for start in range(0, total, 8192):
            end = min(start + 8192, total)
            idx = torch.arange(start, end, device=device)
            rgb = model(coordinates(idx, width, height, frames))
            out[start:end] = np.clip(
                np.rint(rgb.cpu().numpy() * 255), 0, 255
            ).astype(np.uint8)
    return out.reshape(frames, height, width, 3)


def psnr(reference: np.ndarray, decoded: np.ndarray) -> tuple[float, float]:
    """Return (volume PSNR, mean of per-frame PSNR), both on uint8 RGB."""
    error = (decoded.astype(np.float64) - reference.astype(np.float64)) ** 2
    mse = float(error.mean())
    volume_psnr = float("inf") if mse == 0 else 10 * math.log10(255**2 / mse)
    frame_mse = error.mean(axis=(1, 2, 3))
    frame_psnr = np.where(frame_mse == 0, np.inf, 10 * np.log10(255**2 / frame_mse))
    return volume_psnr, float(frame_psnr.mean())


def pack_tensor(values: np.ndarray, bits: int) -> tuple[float, float, bytes]:
    values = np.asarray(values, dtype=np.float32)
    lo, hi = float(values.min()), float(values.max())
    if hi == lo:
        q = np.zeros(values.size, dtype=np.uint16)
    else:
        levels = (1 << bits) - 1
        q = np.rint(
            (values.astype(np.float64).ravel() - lo) / (hi - lo) * levels
        ).astype(np.uint16)
    bit_values = (
        (q[:, None] >> np.arange(bits - 1, -1, -1)) & 1
    ).astype(np.uint8)
    return lo, hi, np.packbits(bit_values.ravel()).tobytes()


def unpack_tensor(data: bytes, count: int, bits: int, lo: float, hi: float) -> np.ndarray:
    expected_bytes = (count * bits + 7) // 8
    if len(data) != expected_bytes:
        raise ValueError("Invalid tensor payload length")
    binary = np.unpackbits(np.frombuffer(data, dtype=np.uint8))[: count * bits]
    binary = binary.reshape(count, bits)
    shifts = np.arange(bits - 1, -1, -1, dtype=np.uint32)
    q = (binary.astype(np.uint32) << shifts).sum(axis=1)
    return lo + q.astype(np.float64) / ((1 << bits) - 1) * (hi - lo)


def write_bitstream(
    model: VideoSiren,
    path: Path,
    frames: int,
    height: int,
    width: int,
    fps: int,
    bits: int,
    seed: int,
    steps: int,
    header_format: str = "compact",
) -> None:
    packed = []
    for name, parameter in model.named_parameters():
        lo, hi, data = pack_tensor(parameter.detach().cpu().numpy(), bits)
        packed.append((name, list(parameter.shape), lo, hi, data))
    hidden = model.l1.out_features
    if [p[0] for p in packed] != [n for n, _ in tensor_layout(hidden)]:
        raise RuntimeError("Parameter order does not match tensor_layout")

    if header_format == "json":
        header = {
            "version": 1,
            "architecture": "siren-3-hidden-layers",
            "width": hidden,
            "w0": model.w0,
            "frames": frames,
            "height": height,
            "width_pixels": width,
            "fps": fps,
            "bits": bits,
            "seed": seed,
            "steps": steps,
            "coordinate_convention": COORDINATE_CONVENTION,
            "tensors": [
                {"name": n, "shape": s, "lo": lo, "hi": hi, "bytes": len(d)}
                for n, s, lo, hi, d in packed
            ],
        }
        header_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
        blob = MAGIC_JSON + struct.pack("<I", len(header_bytes)) + header_bytes
    elif header_format == "compact":
        if max(hidden, frames, height, width) > 0xFFFF:
            raise ValueError("Dimensions exceed the 16-bit fields of the compact header")
        blob = MAGIC_COMPACT + COMPACT_FIXED.pack(
            ARCH_SIREN3, bits, hidden, frames, height, width, model.w0
        )
        for _, _, lo, hi, _ in packed:
            blob += struct.pack("<ff", lo, hi)  # float32 endpoints are exact here
    else:
        raise ValueError(f"Unknown header format: {header_format}")
    path.write_bytes(blob + b"".join(p[4] for p in packed))


def _fill_model(model: VideoSiren, tensors: list, raw: bytes, pos: int, bits: int) -> None:
    """tensors: (name, shape, lo, hi, payload_bytes) in storage order."""
    parameters = dict(model.named_parameters())
    seen = set()
    with torch.no_grad():
        for name, shape, lo, hi, size in tensors:
            if name not in parameters or name in seen:
                raise ValueError(f"Unexpected or duplicate tensor: {name}")
            parameter = parameters[name]
            shape = tuple(int(d) for d in shape)
            if shape != tuple(parameter.shape):
                raise ValueError(f"Tensor shape mismatch for {name}")
            if size < 0 or pos + size > len(raw):
                raise ValueError(f"Truncated tensor payload for {name}")
            count = int(np.prod(shape))
            values = unpack_tensor(raw[pos : pos + size], count, bits, lo, hi)
            parameter.copy_(torch.from_numpy(values.reshape(shape).astype(np.float32)))
            pos += size
            seen.add(name)
    if seen != set(parameters) or pos != len(raw):
        raise ValueError("Bitstream tensor list or payload length is invalid")


def _read_compact(raw: bytes) -> tuple[VideoSiren, dict]:
    fixed_end = 4 + COMPACT_FIXED.size
    if len(raw) < fixed_end:
        raise ValueError("Truncated bitstream header")
    arch, bits, hidden, frames, height, width_px, w0 = COMPACT_FIXED.unpack_from(raw, 4)
    if arch != ARCH_SIREN3:
        raise ValueError("Unsupported architecture id")
    if not 1 <= bits <= 16:
        raise ValueError("Unsupported weight precision")
    if min(hidden, frames, height, width_px) < 1:
        raise ValueError("Invalid dimensions in header")
    layout = tensor_layout(hidden)
    payload_start = fixed_end + 8 * len(layout)
    if payload_start > len(raw):
        raise ValueError("Truncated bitstream header")
    tensors = []
    for i, (name, shape) in enumerate(layout):
        lo, hi = struct.unpack_from("<ff", raw, fixed_end + 8 * i)
        tensors.append((name, shape, lo, hi, (int(np.prod(shape)) * bits + 7) // 8))
    model = VideoSiren(hidden, w0)
    _fill_model(model, tensors, raw, payload_start, bits)
    meta = {
        "format": "compact", "width": hidden, "w0": w0, "frames": frames,
        "height": height, "width_pixels": width_px, "bits": bits,
        "header_bytes": payload_start,
    }
    return model.eval(), meta


def _read_json(raw: bytes) -> tuple[VideoSiren, dict]:
    if len(raw) < 8:
        raise ValueError("Truncated bitstream header")
    header_size = struct.unpack("<I", raw[4:8])[0]
    payload_start = 8 + header_size
    if payload_start > len(raw):
        raise ValueError("Truncated bitstream header")
    meta = json.loads(raw[8:payload_start])
    if (
        meta.get("version") != 1
        or meta.get("architecture") != "siren-3-hidden-layers"
        or meta.get("coordinate_convention") != COORDINATE_CONVENTION
    ):
        raise ValueError("Unsupported bitstream metadata")
    bits = int(meta["bits"])
    if not 1 <= bits <= 16:
        raise ValueError("Unsupported weight precision")
    model = VideoSiren(int(meta["width"]), float(meta["w0"]))
    tensors = [
        (t["name"], t["shape"], float(t["lo"]), float(t["hi"]), int(t["bytes"]))
        for t in meta["tensors"]
    ]
    _fill_model(model, tensors, raw, payload_start, bits)
    meta["format"] = "json"
    meta["header_bytes"] = payload_start
    return model.eval(), meta


def read_bitstream(path: Path) -> tuple[VideoSiren, dict]:
    raw = path.read_bytes()
    magic = raw[:4]
    if magic == MAGIC_COMPACT:
        return _read_compact(raw)
    if magic == MAGIC_JSON:
        return _read_json(raw)
    raise ValueError("Not a VNR1/VNR2 video bitstream")


def load_reference(path: Path) -> np.ndarray:
    reference = np.load(path)
    if reference.dtype != np.uint8 or reference.ndim != 4 or reference.shape[-1] != 3:
        raise ValueError("Reference must be uint8 RGB with shape (T,H,W,3)")
    return reference


def read_protocol(reference_path: Path) -> dict:
    protocol = reference_path.parent / "protocol.json"
    if protocol.exists():
        return json.loads(protocol.read_text(encoding="utf-8"))
    return {"fps": 120}


def train(args: argparse.Namespace) -> None:
    reference = load_reference(args.reference)
    frames, height, width, _ = reference.shape
    pixels = torch.from_numpy(reference.copy()).float().reshape(-1, 3) / 255.0
    args.out.mkdir(parents=True, exist_ok=True)
    protocol = read_protocol(args.reference)
    fps = int(protocol["fps"])
    config = {
        "reference": str(args.reference.resolve()),
        "reference_shape": list(reference.shape),
        "architecture": "SIREN, 3 hidden layers, sine activation, linear RGB output",
        "w0": W0,
        "coordinate_convention": COORDINATE_CONVENTION,
        "optimizer": "Adam",
        "learning_rates": args.learning_rates,
        "steps": args.steps,
        "batch_size": args.batch,
        "seeds": args.seeds,
        "widths": args.widths,
        "bits": args.bits,
        "header_format": args.header,
        "torch": torch.__version__,
        "threads": args.threads,
        "device": "cpu",
        "cpu_count": os.cpu_count(),
        "platform": platform.platform(),
        "python": platform.python_version(),
        "psnr": "RGB uint8; psnr_db = volume MSE over all frames, pixels and channels; "
                "psnr_mean_frame_db = mean of per-frame PSNR",
        "bpp": "8 * file_bytes (header included) / (frames * height * width)",
        "reference_protocol": protocol,
    }
    (args.out / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")

    with (args.out / "results.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=CSV_FIELDS)
        writer.writeheader()
        file.flush()
        for lr in args.learning_rates:
            for seed in args.seeds:
                for width_sweep in args.widths:
                    torch.manual_seed(seed)
                    model = VideoSiren(width_sweep)
                    params = sum(p.numel() for p in model.parameters())
                    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
                    start = time.perf_counter()
                    cpu_start = time.process_time()
                    for step in range(1, args.steps + 1):
                        indices = torch.randint(0, pixels.shape[0], (args.batch,))
                        predicted = model(coordinates(indices, width, height, frames))
                        loss = (predicted - pixels[indices]).square().mean()
                        optimizer.zero_grad(set_to_none=True)
                        loss.backward()
                        optimizer.step()
                        if step == 1 or step % args.log_every == 0 or step == args.steps:
                            print(
                                f"lr={lr:g} seed={seed} width={width_sweep} "
                                f"step={step}/{args.steps} batch_mse={loss.item():.6f} "
                                f"elapsed={time.perf_counter() - start:.1f}s",
                                flush=True,
                            )
                    training_seconds = time.perf_counter() - start
                    training_cpu_seconds = time.process_time() - cpu_start

                    for bits in args.bits:
                        bitstream = args.out / f"w{width_sweep}_b{bits}_lr{lr:g}_s{seed}.vnr"
                        encode_start = time.perf_counter()
                        write_bitstream(
                            model, bitstream, frames, height, width, fps, bits, seed,
                            args.steps, args.header,
                        )
                        encode_seconds = time.perf_counter() - encode_start

                        decode_start = time.perf_counter()
                        decoded_model, meta = read_bitstream(bitstream)
                        decoded = reconstruct(
                            decoded_model, int(meta["width_pixels"]), int(meta["height"]),
                            int(meta["frames"]),
                        )
                        decode_seconds = time.perf_counter() - decode_start
                        volume_psnr, mean_frame_psnr = psnr(reference, decoded)
                        file_bytes = bitstream.stat().st_size
                        row = {
                            "width": width_sweep,
                            "bits": bits,
                            "steps": args.steps,
                            "seed": seed,
                            "learning_rate": f"{lr:g}",
                            "header_format": meta["format"],
                            "params": params,
                            "training_seconds": f"{training_seconds:.6f}",
                            "training_cpu_seconds": f"{training_cpu_seconds:.6f}",
                            "encode_seconds": f"{encode_seconds:.6f}",
                            "decode_seconds": f"{decode_seconds:.6f}",
                            "file_bytes": file_bytes,
                            "header_bytes": meta["header_bytes"],
                            "bpp": f"{8 * file_bytes / (frames * height * width):.9f}",
                            "psnr_db": f"{volume_psnr:.6f}",
                            "psnr_mean_frame_db": f"{mean_frame_psnr:.6f}",
                        }
                        writer.writerow(row)
                        file.flush()
                        print(row, flush=True)


def decode_file(bitstream: Path, output: Path) -> None:
    model, meta = read_bitstream(bitstream)
    decoded = reconstruct(
        model, int(meta["width_pixels"]), int(meta["height"]), int(meta["frames"])
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    np.save(output, decoded)
    print(
        f"decoded {decoded.shape} RGB frames to {output} "
        f"(format {meta['format']}, header {meta['header_bytes']} bytes)"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--reference", type=Path, default=DEFAULT_REFERENCE)
    parser.add_argument("--out", type=Path, default=HERE / "video_codec_results")
    parser.add_argument("--widths", type=int, nargs="+", default=[32, 64, 128])
    parser.add_argument("--bits", type=int, nargs="+", default=[6, 8, 10, 12])
    parser.add_argument("--steps", type=int, default=5000)
    parser.add_argument("--batch", type=int, default=2048)
    parser.add_argument("--learning-rates", "--learning-rate", dest="learning_rates",
                        type=float, nargs="+", default=[1e-3]) #ran with 2e-4 and 5e-4 first but they weren't the best for the video
    parser.add_argument("--seeds", "--seed", dest="seeds", type=int, nargs="+", default=[42])
    parser.add_argument("--header", choices=["compact", "json"], default="compact")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--log-every", type=int, default=500)
    parser.add_argument("--decode", type=Path, help="decode one .vnr file without the source video")
    parser.add_argument("--decoded-out", type=Path, default=Path("decoded_video.npy"))
    args = parser.parse_args()

    if args.decode:
        decode_file(args.decode, args.decoded_out)
        return
    if (
        not args.widths
        or any(width < 1 for width in args.widths)
        or not args.bits
        or any(bits < 1 or bits > 16 for bits in args.bits)
        or not args.learning_rates
        or any(lr <= 0 for lr in args.learning_rates)
        or not args.seeds
        or args.steps < 1
        or args.batch < 1
        or args.threads < 1
        or args.log_every < 1
    ):
        parser.error("widths, bits, learning rates, seeds, steps, batch, threads and log interval must be valid and positive")
    torch.set_num_threads(args.threads)
    train(args)


if __name__ == "__main__":
    main()