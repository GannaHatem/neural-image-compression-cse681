# M3 Evaluation Protocol

Written on 2026-12-07, before any of the new M3 runs listed below.
Committed to the repository so the commit date documents that these rules were fixed first.

## Scope and honesty note

The following already existed when this file was written and are frozen as they are: the final video sweep (`results_final`: `video_timing_w32_w64`, `video_timing_w128`, `entropy_final`, `video_final_results.csv`), the tuning runs, the budget runs, and the archive. The author had seen these results. The rules below therefore govern only the **new** runs: the extra x265 CRF points, the Kodak entropy-coding ablation, and the final figures and tables. New runs go into new folders and never overwrite `results_final`.

## 1. Data and references

- Images: Kodak, all 24 images, original resolution, original 8-bit RGB as reference (as in M2).
- Video: UVG HoneyBee, first 30 frames, 240x180 crop at (580, 450), reference stored in `ref_rgb.npy` and treated as immutable.
- Every codec reconstructs exactly the same reference data.

## 2. Metrics (same as the M2 report unless stated)

- **PSNR:** 10 log10(255^2 / MSE) in RGB, with MSE averaged over all pixels and all three channels.
  - Images: PSNR per image; tables report the arithmetic mean over images.
  - Video: PSNR of the MSE over all 30 frames, all pixels and all channels. Mean per-frame PSNR may be reported as a secondary column only.
- **Rate (bpp):** 8 x file bytes / (H x W) for images; 8 x file bytes / (30 x H x W) for video. File bytes include every header and all metadata needed for standalone decoding. For x265, the raw HEVC stream including parameter-set headers.
- **x265 PSNR:** decoded frames converted to RGB and compared against `ref_rgb.npy`. This is verified by reading the script before any new CRF is run.
- **SSIM and compression ratio are not used.**

## 3. Configurations

- **Video neural codec:** SIREN on (x, y, t), widths 32/64/128, weight bits 6/8/10/12, seeds 42/43/44, 5,000 steps, learning rate per width as already chosen (1e-3 for w32 and w64, 1e-4 for w128). No change is made after seeing results.
- **x265:** every CRF on the existing grid plus 32, 33, 37, 38. All points are reported. None are dropped. The new points are a coverage extension of the CRF grid, not tuning.
- **Images (regenerated, because the M2 packed files were lost):** Fourier-feature MLP exactly as in M2 (5,000 Adam steps, lr 1e-3, batch 2048, seed 42, 6/8/10-bit weights), all 24 images, width 64 first; widths 32 and 128 only if time allows. These are new fits. They are reported as new fits and not as the M2 files, and small differences from the M2 table are expected.
  - Fourier features use frequencies \(2^k\cdot\pi\), \(k=0,\ldots,7\), as implemented in [m2_codec.py](../../Milestone%202/m2_codec.py).

## 4. Matching to the baseline

- x265 PSNR is interpolated linearly against log10(rate) between measured x265 points only.
- No extrapolation. A neural point whose PSNR is not bracketed by two measured x265 points is reported as "unsupported", not omitted.
- The number of supported points is stated for every comparison.

## 5. Aggregation

- Neural video results: mean and sample standard deviation over seeds 42, 43, 44 (n = 3). Standard deviations only; no confidence intervals or significance claims.
- Frames are not treated as independent runs; no error bars are built from frames.
- x265: the measured value per CRF.
- Images: mean over the 24 images; per-image results are kept in the CSV.

## 6. Entropy-coding ablation

- The raw and the entropy-coded file are both written from the same quantized integer symbols of the same fit.
- Baseline size is the raw file with the compact header, never the JSON-header file, so header savings are not credited to entropy coding.
- Lossless check: decoded symbols are identical to the packed symbols. Any file that fails stays in the table and is marked as failed.
- Reported: percent saved = (raw bytes - entropy bytes) / raw bytes, per image, as mean and range, together with the number of images whose file got larger.

## 7. Timing

- Training time is reported separately from quantization, entropy-coding and decoding time.
- The clean-session timings (13.5 / 18.2 / 31.6 s for widths 32 / 64 / 128) are used for video. Timing noise on this laptop is about 20 to 30 percent, so no speed claim finer than that is made.
- Image fits and video fits ran on different machines or sessions; hardware is stated per table row and timings are not compared across them.

## 8. Qualitative frames

- Frames 0, 15 and 29, seed 42, plus the lowest-PSNR frame of that run. Chosen now, before looking at any reconstruction.

## 9. Changes and skipped work

- If a rule must change, it is changed in a new commit with the reason, and the original rule is also reported.
- Any planned experiment that is not done is listed under "Not done" in the report.
