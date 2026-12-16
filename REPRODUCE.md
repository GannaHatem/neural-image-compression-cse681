# Reproducing the results

This file tells you how to check that the code in this repository reproduces the
results in the Milestone 3 report. Start with the short check (about an hour). The
full run is long and is described by the per-milestone READMEs.

All commands are PowerShell, run from the repository root.

## 1. Requirements

- Python 3.11.9
- FFmpeg 9.1 with `libx265` on `PATH` (the video baselines need it)
- The pinned packages:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r "Milestone 3\requirements.txt"
```

The root `requirements.txt` only sets minimum versions; use the Milestone 3 file.

## 2. Data

Neither dataset is stored in git.

| Data | Where to get it | Put it here |
|---|---|---|
| Kodak images (24 PNG files) | https://r0k.us/graphics/kodak/ | `Milestone 3\kodak_dataset\kodim01.png` to `kodim24.png` |
| UVG HoneyBee, raw 1920x1080 8-bit 4:2:0 YUV | https://ultravideo.fi/dataset.html (CC BY-NC 4.0) | `Milestone 3\HoneyBee.yuv` |

The first video patch's reference pixels are tracked in git
(`Milestone 3\videoBaseline\video_baseline_results\ref_rgb.npy`), so the neural
check in section 3 does not need `HoneyBee.yuv`.

## 3. Short check

Write every output to a new folder. Never write into a folder named
`results_final` or `video_baseline_results`.

### 3a. One neural video fit (no extra downloads)

First patch (crop 580, 450), SIREN width 32, 8-bit weights, seed 42:

```powershell
python "Milestone 3\videoCodec\video_codec.py" --reference "Milestone 3\videoBaseline\video_baseline_results\ref_rgb.npy" --widths 32 --bits 8 --learning-rates 0.001 --seeds 42 --steps 5000 --batch 2048 --threads 4 --header compact --out "reruns\check\w32"
```

Open `reruns\check\w32\results.csv`. Expected, as committed in
`Milestone 3\videoCodec\results_final\video_final_results.csv`:

| Column | Expected |
|---|---|
| `file_bytes` | 2421 |
| `bpp` | 0.014944 |
| `psnr_db` | 27.969 |

The file size must match exactly. PSNR is exact on the original machine and
should be within about 0.1 dB on another one (random number generation and
floating-point details can differ). The fit takes about 15 seconds on a laptop CPU.

### 3b. Two x265 baseline points (needs HoneyBee.yuv)

```powershell
python "Milestone 3\videoBaseline\videoBaseline_noinfo.py" --yuv "Milestone 3\HoneyBee.yuv" --out "reruns\check\x265" --crop-x 580 --crop-y 450 --frames 30 --width 240 --height 180 --fps 120 --crfs 35 37
```

Open `reruns\check\x265\x265_results.csv`. Expected (no SEI message):

| CRF | bpp | PSNR (dB) |
|---|---|---|
| 35 | 0.0169 | 27.66 |
| 37 | 0.0131 | 26.62 |

x265 is deterministic, so bytes and PSNR should match exactly if FFmpeg 9.1 with
x265 4.3 is used. Another x265 version may change the bytes slightly.

### 3c. One image fit

```powershell
python "Milestone 2\m2_codec.py" --dataset "Milestone 3\kodak_dataset" --images 1 --widths 32 --bits 6 8 10 --steps 5000 --batch 2048 --threads 4 --out "reruns\check\image"
```

Compare the `kodim01` rows with the committed results in
`Milestone 2\results_m3_images_w32_w128`. Rates must match exactly; PSNR should
agree to within about 0.1 dB.

## 4. Full run

Run the commands in this order. Every command, with its exact arguments, is in
`Milestone 3\README.md`; use a new output folder under `reruns\`.

1. Video baselines, first patch: `videoBaseline\videoBaseline.py` and
   `videoBaseline_noinfo.py` (16 CRF values, then CRF 37 and 38).
2. Image refits and HEVC-intra: `Milestone 2\m2_codec.py`, `hevc_m2.py`,
   `hevc_m2_noinfo.py`.
3. SIREN video fits, widths 32/64/128 (`videoCodec\video_codec.py`), then merge
   the two result files into one CSV.
4. Fourier video fits (`videoFourier\video_fourier.py`).
5. Entropy coding for images (`image_entropy\image_entropy_ablation.py`) and
   video (`videoCodec\entropy_coding.py`).
6. Extra JPEG grids (`JPEG_Finer\jpeg_coverage.py`).
7. Matched-rate tables (`matched_images\matched_images.py`,
   `matched_video\matched_video.py`, `videoFourier\match_fourier.py`).
8. Plots and tables (`plot_rd_images.py`, `plot_rd_video.py`, `timing_table.py`,
   `qualitative_frames.py`, `combined_table.py`).
9. Second video patch at crop (1240, 320): the section "Second patch" of
   `Milestone 3\README.md`, under rule A15 in `PROTOCOL.md`.
10. Milestone 2 follow-up studies cited in the report (optional, long): Milestone 2\m2_time_seed.py, then Milestone 2\M2_SIREN.py with --lrs 0.0002, using the following commands.
   ```powershell
   python -B "Milestone 2\m2_time_seed.py" --dataset "Milestone 3\kodak_dataset" --images 1 13 23 --seeds 42 43 44 --width 64 --bits 8 --steps 20000 --out "reruns\m2_time_seed"
   python -B "Milestone 2\M2_SIREN.py" --dataset "Milestone 3\kodak_dataset" --images 1 13 23 --seeds 42 43 44 --widths 71 --lrs 0.0002 --steps 20000 --out "reruns\m2_siren" --fourier-csv "reruns\m2_time_seed\time_seed_raw.csv" --m2-csv "Milestone 2\neural_all.csv"
   ```
11. Milestone 1 proof of concept (optional):
    ```powershell
    python run_m1.py --image "Milestone 3\kodak_dataset\kodim01.png" --steps 5000 --out "reruns\m1".
    ```
    Expected: 31.73 dB after 5,000 steps on the original machine, with an estimated rate of 5.19 bpp. Note: The PSNR may differ slightly on another machine, and       the training time will too (56.70 s originally).

Expected outputs are the committed files: the result CSVs next to each script,
and the figures in `Milestone 3\figures\`.

## 5. Things that can differ

- **Timings** depend on the machine and on background load (about 20% to 30%
  here). Compare sizes and PSNR, not seconds.
- **Seeds:** video fits use seeds 42, 43 and 44, the image fits seed 42.
- **Crop position:** `videoBaseline.py` and `videoBaseline_noinfo.py` default to
  `x=840`. Always pass `--crop-x` and `--crop-y`.
- **x265 messages:** default x265 output contains a 2.3 kB informational SEI
  message. `videoBaseline_noinfo.py` removes it, and the report's primary
  comparisons use the no-SEI version.
- **Frozen results:** the committed result folders are the numbers in the report.
  Do not overwrite them.
