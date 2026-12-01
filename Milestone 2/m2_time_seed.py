"""M2 follow-up experiments for the Fourier-MLP codec (reuses m2_codec.py).

1. RD vs. overfitting time: PSNR (after real 8-bit quantization + decode from the
   .inr bytes) at several training budgets, with wall-clock *training* time.
2. Seed stability: the same fit repeated with several seeds.

Why one long run is enough: m2_codec.py trains with constant-LR Adam and draws
batches from the global torch RNG. The model at step k of a long run is therefore
identical to a k-step run with the same seed, provided the RNG stream is not
disturbed. We save/restore the RNG state around every evaluation (building the
decoder model would otherwise consume RNG draws) and exclude evaluation time from
the reported training seconds.

Place this file next to m2_codec.py. Example (3 images x 3 seeds, ~20-25 min on CPU):

  python m2_time_seed.py --dataset "G:\\...\\Data Set" --images 1 13 23 \\
      --seeds 42 43 44 --width 64 --bits 8 --steps 20000 --out results_time_seed \\
      --reference-csv neural_all.csv

Regenerate tables/figure from an existing CSV without training:
  python m2_time_seed.py --plot-only --out results_time_seed
"""
import argparse, csv, tempfile, time
from pathlib import Path
import numpy as np
from matplotlib.lines import Line2D

DEFAULT_CHECKPOINTS = [500, 1000, 2000, 3000, 5000, 7500, 10000, 15000, 20000]
FIELDS = ['image', 'seed', 'width', 'bits', 'step', 'train_seconds', 'bpp', 'psnr_db']


def load_rows(path):
    rows = []
    with path.open() as f:
        for r in csv.DictReader(f):
            rows.append(dict(image=r['image'], seed=int(r['seed']), width=int(r['width']),
                             bits=int(r['bits']), step=int(r['step']),
                             train_seconds=float(r['train_seconds']),
                             bpp=float(r['bpp']), psnr_db=float(r['psnr_db'])))
    return rows


def save_rows(path, rows):
    tmp = path.with_suffix('.tmp')
    with tmp.open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(rows)
    tmp.replace(path)


def train(args):
    import torch
    from PIL import Image
    from m2_codec import FourierMLP, coords, reconstruct, psnr, encode, load_codec

    torch.set_num_threads(args.threads)
    args.out.mkdir(parents=True, exist_ok=True)
    csv_path = args.out / 'time_seed_raw.csv'
    rows = load_rows(csv_path) if csv_path.exists() else []
    done = {(r['image'], r['seed'], r['width'], r['bits']) for r in rows}
    checkpoints = sorted({c for c in DEFAULT_CHECKPOINTS if c <= args.steps} | {args.steps})

    def quantized_eval(model, reference, w, h, tmpdir):
        # Real round trip: pack weights -> .inr bytes -> fresh decoder -> RGB PSNR.
        path = Path(tmpdir) / 'probe.inr'
        encode(model, path, w, h, args.width, args.bits)
        decoder, meta = load_codec(path)
        decoded = reconstruct(decoder, meta['w'], meta['h'])
        return psnr(reference, decoded), 8 * path.stat().st_size / (w * h)

    with tempfile.TemporaryDirectory() as tmpdir:
        for number in args.images:
            name = f'kodim{number:02d}'
            with Image.open(args.dataset / (name + '.png')) as im:
                reference = np.array(im.convert('RGB'))
            h, w = reference.shape[:2]
            pixels = torch.from_numpy(reference.copy()).float().reshape(-1, 3) / 255
            for seed in args.seeds:
                key = (name, seed, args.width, args.bits)
                if key in done:
                    print(f'Skipping completed {key}', flush=True)
                    continue
                torch.manual_seed(seed)
                model = FourierMLP(args.width)
                opt = torch.optim.Adam(model.parameters(), lr=1e-3)
                train_s, t0 = 0.0, time.perf_counter()
                for step in range(1, args.steps + 1):
                    idx = torch.randint(0, w * h, (args.batch,))
                    loss = ((model(coords(idx, w, h)) - pixels[idx]) ** 2).mean()
                    opt.zero_grad(); loss.backward(); opt.step()
                    if step in checkpoints:
                        train_s += time.perf_counter() - t0
                        state = torch.get_rng_state()          # keep the RNG stream intact
                        p, bpp = quantized_eval(model, reference, w, h, tmpdir)
                        torch.set_rng_state(state)
                        rows.append(dict(image=name, seed=seed, width=args.width, bits=args.bits,
                                         step=step, train_seconds=train_s, bpp=bpp, psnr_db=p))
                        print(f'{name} seed={seed} step={step} {train_s:.1f}s '
                              f'{p:.2f} dB {bpp:.4f} bpp', flush=True)
                        t0 = time.perf_counter()               # evaluation time is excluded
                save_rows(csv_path, rows)                      # resume-safe after every fit
    return rows


def summarize(rows, out, ref_csv=None, budget=5000):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    images = sorted({r['image'] for r in rows})
    by = {}
    for r in rows:
        by.setdefault((r['image'], r['step']), []).append(r)
    steps = sorted({r['step'] for r in rows})
    width, bits = rows[0]['width'], rows[0]['bits']

    # --- time-curve summary (mean over seeds) ---
    with (out / 'time_curve_summary.csv').open('w', newline='') as f:
        wr = csv.writer(f)
        wr.writerow(['image', 'step', 'n_seeds', 'mean_train_seconds', 'mean_psnr_db',
                     'min_psnr_db', 'max_psnr_db', 'bpp'])
        for im in images:
            for s in steps:
                g = by.get((im, s), [])
                if g:
                    p = [x['psnr_db'] for x in g]
                    wr.writerow([im, s, len(g), f"{np.mean([x['train_seconds'] for x in g]):.2f}",
                                 f'{np.mean(p):.3f}', f'{min(p):.3f}', f'{max(p):.3f}',
                                 f"{g[0]['bpp']:.4f}"])

    # --- seed-stability table at the M2 budget ---
    budget_steps = budget if budget in steps else steps[-1]
    lines = [r'\begin{table}[ht]', r'\centering',
             rf'\caption{{Seed stability: width {width}, {bits}-bit weights, {budget_steps} steps. '
             r'PSNR after real quantization and decoding; sample std over seeds.}',
             r'\begin{tabular}{lrrrr}\toprule',
             r'Image & Seeds & Mean PSNR (dB) & Std (dB) & Min--max (dB)\\\midrule']
    stab = [['image', 'n_seeds', 'mean_psnr_db', 'std_psnr_db', 'min_psnr_db', 'max_psnr_db']]
    for im in images:
        g = by.get((im, budget_steps), [])
        if not g:
            continue
        p = np.array([x['psnr_db'] for x in g])
        sd = p.std(ddof=1) if len(p) > 1 else float('nan')
        stab.append([im, len(p), f'{p.mean():.3f}', f'{sd:.3f}', f'{p.min():.3f}', f'{p.max():.3f}'])
        lines.append(f'{im} & {len(p)} & {p.mean():.2f} & {sd:.2f} & {p.min():.2f}--{p.max():.2f}\\\\')
    lines += [r'\bottomrule', r'\end{tabular}', r'\end{table}']
    with (out / 'seed_stability.csv').open('w', newline='') as f:
        csv.writer(f).writerows(stab)
    (out / 'seed_table.tex').write_text('\n'.join(lines) + '\n')

    # --- sanity check against the M2 run (seed 42, same budget) ---
    if ref_csv:
        ref = {(r['image'], int(float(r['width'])), int(float(r['bits']))): float(r['psnr_db'])
               for r in csv.DictReader(open(ref_csv))}
        print(f'\nCheck vs {ref_csv} (seed 42, step {budget_steps}):')
        for im in images:
            mine = [x for x in by.get((im, budget_steps), []) if x['seed'] == 42]
            old = ref.get((im, width, bits))
            if mine and old is not None:
                print(f"  {im}: new {mine[0]['psnr_db']:.3f} dB vs M2 {old:.3f} dB "
                      f"(diff {mine[0]['psnr_db'] - old:+.3f})")

    # --- figure: PSNR vs training time ---
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    for i, im in enumerate(images):
        xs, ym, lo, hi = [], [], [], []
        for s in steps:
            g = by.get((im, s), [])
            if g:
                p = [x['psnr_db'] for x in g]
                xs.append(np.mean([x['train_seconds'] for x in g]))
                ym.append(np.mean(p)); lo.append(min(p)); hi.append(max(p))
        c = f'C{i}'
        ax.plot(xs, ym, '-o', ms=3, color=c, label=im)
        ax.fill_between(xs, lo, hi, color=c, alpha=0.2, linewidth=0)
        if budget_steps in steps:
            k = steps.index(budget_steps)
            if k < len(xs):
                ax.plot(xs[k], ym[k], '*', ms=11, color=c, mec='k')
    ax.set_xlabel('training time (s)') #ax.set_xlabel('training time (s, CPU; evaluation excluded)')
    ax.set_ylabel('PSNR (dB)') #ax.set_ylabel(f'PSNR (dB), {bits}-bit weights, decoded from .inr'), bits=8
    ax.set_title('PSNR vs. training time') #ax.set_title(f'Width {width}: PSNR vs. training time (star = {budget_steps} steps; band = seed min--max)') width = 64, star = 5000
    ax.grid(alpha=0.3); ax.legend()
    ax.grid(alpha=0.3)
    handles, labels = ax.get_legend_handles_labels()
    handles.append(Line2D([], [], marker='*', ls='', ms=11, mfc='white', mec='k'))
    labels.append(f'{budget_steps} steps (M2 budget)')
    ax.legend(handles, labels, loc='upper center', bbox_to_anchor=(0.5, -0.16),
              ncol=len(handles), frameon=False, fontsize=8)
    fig.tight_layout()
    # fig.savefig(out / 'psnr_vs_time.png', dpi=200)
    # fig.savefig(out / 'psnr_vs_time.pdf')
    fig.savefig(out / 'psnr_vs_time.png', dpi=200, bbox_inches='tight')
    fig.savefig(out / 'psnr_vs_time.pdf', bbox_inches='tight')
    print(f'\nWrote time_curve_summary.csv, seed_stability.csv, seed_table.tex, '
          f'psnr_vs_time.png/.pdf to {out}')


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--dataset', type=Path)
    p.add_argument('--out', type=Path, default=Path('results_time_seed'))
    p.add_argument('--images', nargs='+', type=int, default=[1, 13, 23])
    p.add_argument('--seeds', nargs='+', type=int, default=[42, 43, 44])
    p.add_argument('--width', type=int, default=64)
    p.add_argument('--bits', type=int, default=8)
    p.add_argument('--steps', type=int, default=20000)
    p.add_argument('--batch', type=int, default=2048)
    p.add_argument('--threads', type=int, default=4)
    p.add_argument('--reference-csv', type=Path, help='M2 neural_all.csv for the seed-42 sanity check')
    p.add_argument('--plot-only', action='store_true')
    a = p.parse_args()
    if a.plot_only:
        rows = load_rows(a.out / 'time_seed_raw.csv')
    else:
        if a.dataset is None:
            p.error('--dataset required for training')
        rows = train(a)
    summarize(rows, a.out, a.reference_csv)


if __name__ == '__main__':
    main()