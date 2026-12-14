## Milestone 1

CSE681: Advanced Digital Image and Video Processing

# Neural Image and Video Compression

CSE681: Advanced Digital Image and Video Processing, Project 3

A small network is overfitted to one image or one short video, and its weights
are stored as the compressed file. We compare this with JPEG and HEVC.

| Milestone | Scope | Location |
|---|---|---|
| [1](#milestone-1-proof-of-concept) | Proof of concept on small images | repository root |
| [2](#milestone-2-image-codec) | Image codec on 24 Kodak images | [Milestone 2](Milestone%202/) |
| [3](#milestone-3-video-and-final-evaluation) | Video, entropy coding, final evaluation | [Milestone 3](Milestone%203/) |

### Team
- Ganna Hatem Deghady — 2500014
- Gannah Mohamed Ghamery — 2501779
- Nour Ayman — 2501913

## Setup

```powershell
python -m pip install -r requirements.txt
```

FFmpeg with `libx265` must also be installed. The Kodak images are available
from the [Kodak image suite](http://r0k.us/graphics/kodak/). Use new output
folders for reruns, so that committed results are not overwritten.

The root `requirements.txt` matches Milestone 3. `Milestone 2/requirements.txt` records the original Milestone 2 sweep.

---

## Milestone 1: proof of concept

A Fourier-feature MLP (10,627 parameters) fitted to `kodim01` resized to
128 × 128.

| Steps | PSNR | Training time |
|---:|---:|---:|
| 3,000 | 30.65 dB | 30.65 s |
| 5,000 | 31.73 dB | 56.70 s |

The 5.19 bpp rate at this stage is an estimate from 8 bits per weight, not a
real bitstream. JPEG and HEVC-intra baselines were run on five images resized to
128 × 128. The JPEG figures from `run_m1.py` use the original resolution, so do
not compare them with those baselines.

```powershell
python run_m1.py --image "<Kodak>\kodim01.png" --steps 5000 --out results_new
python jpeg_baseline_m1.py --dataset "<Kodak>" --output jpeg_baseline_results_new
python hevc_baseline_m1.py --dataset "<Kodak>" --output hevc_baseline_results_new
```

Results: `results_3000/`, `results_5000/`, `jpeg_baseline_results/`,
`hevc_baseline_results/`.

---

## Milestone 2: image codec

Weights are quantized, written to a real file and decoded from that file alone,
on all 24 Kodak images at original resolution.

| Width | bpp (8-bit) | Mean PSNR |
|---:|---:|---:|
| 32 | 0.084 | 22.73 dB |
| 64 | 0.234 | 24.13 dB |
| 128 | 0.784 | 25.63 dB |

HEVC-intra performed better. This milestone also studied training budget, seed
stability and a SIREN alternative on three images.

Run from inside `Milestone 2`:

```powershell
python m2_codec.py --dataset "<Kodak>" --widths 32 64 128 --bits 6 8 10 --steps 5000 --out results_new
python hevc_m2.py --dataset "<Kodak>" --out results_hevc_new
python m2_time_seed.py --dataset "<Kodak>" --images 1 13 23 --seeds 42 43 44 --width 64 --bits 8 --steps 20000 --out time_seed/new_run
python M2_SIREN.py --dataset "<Kodak>" --images 1 13 23 --seeds 42 43 44 --widths 71 --lrs 0.0002 --steps 20000 --out SIREN/new_run --fourier-csv time_seed/new_run/time_seed_raw.csv --m2-csv neural_all.csv
```

[Progress report](Milestone%202/M2_Progress_Report.pdf) ·
[Details](Milestone%202/README.md)

---

## Milestone 3: video and final evaluation

Adds video coding (SIREN and Fourier-feature networks on one 30-frame,
240 × 180 UVG HoneyBee patch), lossless entropy coding of the weights, and
matched-rate comparisons under a written [protocol](Milestone%203/PROTOCOL.md).

- **Images:** the neural codec is 3.3–10.6 dB below HEVC-intra in every tested
  setting. It beats JPEG 4:4:4 in one setting, but not JPEG 4:2:0.
- **Video:** SIREN width 32 with 8-bit weights is 0.95 ± 0.20 dB above x265 at
  the same rate. The moving bee is largely lost visually, so this is a PSNR
  advantage, not a visual one. Wider models are below x265.
- **Entropy coding:** mean file sizes fall by 8–31%, with no loss.

![Video rate-distortion](Milestone%203/figures/rd_video.png)

Run order: video baselines, image refits, video models, entropy coding, matched
tables, plots. See the [Milestone 3 README](Milestone%203/README.md) for data
setup and all commands. UVG is licensed CC BY-NC 4.0.
