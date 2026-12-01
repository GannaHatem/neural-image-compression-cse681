"""SIREN (COIN-style) variant of the M2 codec, compared with the Fourier-MLP results.

Self-contained: it does NOT import or modify m2_codec.py and writes only to --out.

Model: 3 hidden sine layers of width W (same depth as the Fourier-MLP), linear RGB
output + 0.5, coordinates in [-1, 1], SIREN initialisation (omega_0 = 30).
Parameters = 2W^2 + 8W + 3:  W=64 -> 8,707 (COIN-like);  W=71 -> 10,653, which matches
the Fourier-MLP width 64 (10,627 parameters) almost exactly. W=71 is therefore the
rate-matched comparison.

Training protocol mirrors m2_time_seed.py: Adam, batch 2048 random pixels per step,
constant LR, PSNR measured after a REAL round trip (pack weights -> bytes -> fresh
decoder), training seconds exclude evaluation, and the torch RNG state is saved and
restored around every evaluation.

Step 1 - tune the learning rate on an image that is NOT in the evaluation set
(about 4-5 minutes):
  python -B m2_siren.py --dataset "<kodak folder>" --images 5 --seeds 42 --widths 71 \
      --lrs 0.001 0.0005 0.0002 --steps 10000 --out siren_tuning

Step 2 - main run with the chosen LR (about 20-25 minutes for one width):
  python -B m2_siren.py --dataset "<kodak folder>" --images 1 13 23 --seeds 42 43 44 \
      --widths 71 --lrs <chosen> --steps 20000 --out siren_results \
      --fourier-csv "<...>/results_time_seed/time_seed_raw.csv" \
      --m2-csv "<repo>/Milestone 2/neural_all.csv"

Regenerate tables/figure without training:
  python -B m2_siren.py --plot-only --out siren_results --fourier-csv <...>/time_seed_raw.csv
"""
import argparse, csv, json, math, struct, tempfile, time
from pathlib import Path
import numpy as np

try:
    import torch
    from torch import nn
    _Base = nn.Module
except ImportError:          # allows --plot-only on a machine without torch
    torch = None
    _Base = object

DEFAULT_CHECKPOINTS = [500, 1000, 2000, 3000, 5000, 7500, 10000, 15000, 20000]
FIELDS = ['image', 'width', 'lr', 'seed', 'bits', 'step', 'train_seconds',
          'bpp', 'psnr_db', 'psnr_float_db']
FINAL_FIELDS = ['image', 'width', 'lr', 'seed', 'bits', 'step', 'bpp', 'psnr_db']


def n_params(width):
    return 2 * width ** 2 + 8 * width + 3


# ---------------------------------------------------------------- model
class Siren(_Base):
    def __init__(self, width=71, w0=30.0):
        super().__init__()
        self.w0 = w0
        self.l1 = nn.Linear(2, width)
        self.l2 = nn.Linear(width, width)
        self.l3 = nn.Linear(width, width)
        self.out = nn.Linear(width, 3)
        with torch.no_grad():
            self.l1.weight.uniform_(-1.0 / 2, 1.0 / 2)
            bound = math.sqrt(6.0 / width) / w0
            for layer in (self.l2, self.l3, self.out):
                layer.weight.uniform_(-bound, bound)

    def forward(self, xy):
        x = torch.sin(self.w0 * self.l1(xy))
        x = torch.sin(self.w0 * self.l2(x))
        x = torch.sin(self.w0 * self.l3(x))
        return self.out(x) + 0.5


def coords(idx, w, h):
    return torch.stack([(idx % w).float() / max(w - 1, 1) * 2 - 1,
                        (idx // w).float() / max(h - 1, 1) * 2 - 1], 1)


def reconstruct(model, w, h):
    out = np.empty((w * h, 3), dtype=np.uint8)
    with torch.inference_mode():
        for s in range(0, w * h, 4096):
            e = min(s + 4096, w * h)
            rgb = model(coords(torch.arange(s, e), w, h)).numpy()
            out[s:e] = np.clip(np.rint(rgb * 255), 0, 255).astype(np.uint8)
    return out.reshape(h, w, 3)


def psnr(a, b):
    mse = np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2)
    return float('inf') if mse == 0 else 10 * math.log10(255 ** 2 / mse)


# ------------------------------------------------- bitstream (real bytes)
def pack_array(a, bits):
    """Per-tensor uniform min-max quantisation, bit-packed (same scheme as m2_codec.py)."""
    a = a.astype(np.float32)
    lo, hi = float(a.min()), float(a.max())
    if hi == lo:
        q = np.zeros(a.size, dtype=np.uint16)
    else:
        q = np.rint((a.astype(np.float64).ravel() - lo) / (hi - lo) * ((1 << bits) - 1)).astype(np.uint16)
    binary = ((q[:, None] >> np.arange(bits - 1, -1, -1)) & 1).astype(np.uint8)
    return lo, hi, np.packbits(binary.ravel()).tobytes()


def unpack_array(buf, count, bits, lo, hi):
    packed = np.frombuffer(buf, dtype=np.uint8)
    binary = np.unpackbits(packed)[:count * bits].reshape(count, bits)
    q = (binary.astype(np.uint32) * (1 << np.arange(bits - 1, -1, -1))).sum(1)
    return lo + q.astype(np.float64) / ((1 << bits) - 1) * (hi - lo)


def encode(model, path, w, h, width, bits, w0):
    header = {'version': 1, 'arch': 'siren', 'width': width, 'w0': w0,
              'w': w, 'h': h, 'bits': bits, 'tensors': []}
    payload = bytearray()
    for name, p in model.named_parameters():
        a = p.detach().numpy()
        lo, hi, packed = pack_array(a, bits)
        header['tensors'].append({'name': name, 'shape': list(a.shape), 'lo': lo,
                                  'hi': hi, 'bytes': len(packed)})
        payload.extend(packed)
    raw = json.dumps(header, separators=(',', ':')).encode()
    path.write_bytes(b'SIR1' + struct.pack('<I', len(raw)) + raw + payload)


def load_codec(path):
    raw = path.read_bytes()
    if raw[:4] != b'SIR1':
        raise ValueError('Not a SIREN stream')
    n = struct.unpack('<I', raw[4:8])[0]
    meta = json.loads(raw[8:8 + n])
    pos = 8 + n
    model = Siren(meta['width'], meta['w0'])
    params = dict(model.named_parameters())
    with torch.no_grad():
        for t in meta['tensors']:
            count = int(np.prod(t['shape']))
            a = unpack_array(raw[pos:pos + t['bytes']], count, meta['bits'], t['lo'], t['hi'])
            pos += t['bytes']
            params[t['name']].copy_(torch.from_numpy(a.reshape(t['shape']).astype(np.float32)))
    if pos != len(raw):
        raise ValueError('Unexpected payload length')
    return model.eval(), meta


# ---------------------------------------------------------------- csv io
def load_rows(path):
    rows = []
    with Path(path).open() as f:
        for r in csv.DictReader(f):
            rows.append(dict(image=r['image'], width=int(r['width']), lr=float(r['lr']),
                             seed=int(r['seed']), bits=int(r['bits']), step=int(r['step']),
                             train_seconds=float(r['train_seconds']), bpp=float(r['bpp']),
                             psnr_db=float(r['psnr_db']), psnr_float_db=float(r['psnr_float_db'])))
    return rows


def save_csv(path, rows, fields):
    tmp = path.with_suffix('.tmp')
    with tmp.open('w', newline='') as f:
        wr = csv.DictWriter(f, fieldnames=fields)
        wr.writeheader()
        wr.writerows(rows)
    tmp.replace(path)


def load_fourier(path):
    """Rows from m2_time_seed.py (Fourier-MLP, width 64, 8-bit)."""
    rows = []
    with Path(path).open() as f:
        for r in csv.DictReader(f):
            rows.append(dict(image=r['image'], seed=int(r['seed']), width=int(r['width']),
                             bits=int(r['bits']), step=int(r['step']),
                             train_seconds=float(r['train_seconds']),
                             bpp=float(r['bpp']), psnr_db=float(r['psnr_db'])))
    return rows


# -------------------------------------------------------------- training
def train(a):
    from PIL import Image
    torch.set_num_threads(a.threads)
    a.out.mkdir(parents=True, exist_ok=True)
    raw_path, final_path = a.out / 'siren_raw.csv', a.out / 'siren_final_bits.csv'
    rows = load_rows(raw_path) if raw_path.exists() else []
    final_rows = []
    if final_path.exists():
        with final_path.open() as f:
            for r in csv.DictReader(f):
                final_rows.append(dict(image=r['image'], width=int(r['width']), lr=float(r['lr']),
                                       seed=int(r['seed']), bits=int(r['bits']),
                                       step=int(r['step']) if r.get('step') else a.steps,
                                       bpp=float(r['bpp']), psnr_db=float(r['psnr_db'])))
    done = {(r['image'], r['width'], r['lr'], r['seed']) for r in rows}
    checkpoints = sorted({c for c in DEFAULT_CHECKPOINTS if c <= a.steps} | {a.steps})
    sweep_steps = {a.steps} | ({a.budget} if a.budget in checkpoints else set())

    def qeval(model, reference, w, h, width, bits, tmpdir):
        path = Path(tmpdir) / 'probe.sir'
        encode(model, path, w, h, width, bits, a.w0)
        decoder, meta = load_codec(path)                     # fresh model, bytes only
        return psnr(reference, reconstruct(decoder, meta['w'], meta['h'])), 8 * path.stat().st_size / (w * h)

    with tempfile.TemporaryDirectory() as tmpdir:
        for number in a.images:
            name = f'kodim{number:02d}'
            with Image.open(a.dataset / (name + '.png')) as im:
                reference = np.array(im.convert('RGB'))
            h, w = reference.shape[:2]
            pixels = torch.from_numpy(reference.copy()).float().reshape(-1, 3) / 255
            for width in a.widths:
                for lr in a.lrs:
                    for seed in a.seeds:
                        key = (name, width, lr, seed)
                        if key in done:
                            print(f'Skipping completed {key}', flush=True)
                            continue
                        torch.manual_seed(seed)
                        model = Siren(width, a.w0)
                        opt = torch.optim.Adam(model.parameters(), lr=lr)
                        train_s, t0 = 0.0, time.perf_counter()
                        for step in range(1, a.steps + 1):
                            idx = torch.randint(0, w * h, (a.batch,))
                            loss = ((model(coords(idx, w, h)) - pixels[idx]) ** 2).mean()
                            opt.zero_grad(); loss.backward(); opt.step()
                            if step in checkpoints:
                                train_s += time.perf_counter() - t0
                                state = torch.get_rng_state()
                                p, bpp = qeval(model, reference, w, h, width, a.bits, tmpdir)
                                pf = psnr(reference, reconstruct(model, w, h))
                                if step in sweep_steps:
                                    for eb in a.final_bits:
                                        pe, be = qeval(model, reference, w, h, width, eb, tmpdir)
                                        final_rows.append(dict(image=name, width=width, lr=lr, seed=seed,
                                                               bits=eb, step=step, bpp=be, psnr_db=pe))
                                torch.set_rng_state(state)
                                rows.append(dict(image=name, width=width, lr=lr, seed=seed, bits=a.bits,
                                                 step=step, train_seconds=train_s, bpp=bpp,
                                                 psnr_db=p, psnr_float_db=pf))
                                print(f'{name} w={width} lr={lr:g} seed={seed} step={step} '
                                      f'{train_s:.1f}s  {p:.2f} dB (float {pf:.2f}) {bpp:.4f} bpp', flush=True)
                                t0 = time.perf_counter()
                        save_csv(raw_path, rows, FIELDS)
                        save_csv(final_path, final_rows, FINAL_FIELDS)
    return rows


# ------------------------------------------------------------- summaries
def summarize(rows, out, fourier_csv=None, budget=5000, m2_csv=None):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    images = sorted({r['image'] for r in rows})
    steps = sorted({r['step'] for r in rows})
    b = budget if budget in steps else steps[-1]
    last = steps[-1]
    cfgs = sorted({(r['width'], r['lr']) for r in rows})
    agg = {}
    for r in rows:
        agg.setdefault((r['image'], r['width'], r['lr'], r['step']), []).append(r)
    fagg = {}
    if fourier_csv:
        for r in load_fourier(fourier_csv):
            if r['width'] == 64 and r['bits'] == 8:
                fagg.setdefault((r['image'], r['step']), []).append(r)

    def stats(g, key='psnr_db'):
        v = np.array([x[key] for x in g])
        return v.mean(), (v.std(ddof=1) if len(v) > 1 else float('nan')), v.min(), v.max()

    # console + csv summary
    print(f'\nPSNR (dB) after real {rows[0]["bits"]}-bit quantisation, mean +- std over seeds:')
    with (out / 'siren_time_curve_summary.csv').open('w', newline='') as f:
        wr = csv.writer(f)
        wr.writerow(['image', 'width', 'lr', 'step', 'n_seeds', 'mean_train_seconds',
                     'mean_psnr_db', 'min_psnr_db', 'max_psnr_db', 'mean_psnr_float_db', 'bpp'])
        for im in images:
            for (wd, lr) in cfgs:
                for s in steps:
                    g = agg.get((im, wd, lr, s))
                    if g:
                        m, sd, lo, hi = stats(g)
                        wr.writerow([im, wd, f'{lr:g}', s, len(g),
                                     f"{np.mean([x['train_seconds'] for x in g]):.2f}", f'{m:.3f}',
                                     f'{lo:.3f}', f'{hi:.3f}', f"{stats(g, 'psnr_float_db')[0]:.3f}",
                                     f"{g[0]['bpp']:.4f}"])
            for (wd, lr) in cfgs:
                g5, gl = agg.get((im, wd, lr, b)), agg.get((im, wd, lr, last))
                if g5:
                    m5, s5, _, _ = stats(g5)
                    ml = stats(gl)[0] if gl else float('nan')
                    print(f'  {im} SIREN w={wd} lr={lr:g}: step {b}: {m5:.2f} +- {s5:.2f}   step {last}: {ml:.2f}')
            if (im, b) in fagg:
                m5, s5, _, _ = stats(fagg[(im, b)])
                ml = stats(fagg[(im, last)])[0] if (im, last) in fagg else float('nan')
                print(f'  {im} Fourier-MLP w=64 (M2 setup): step {b}: {m5:.2f} +- {s5:.2f}   step {last}: {ml:.2f}')

    # LaTeX comparison table
    lines = [r'\begin{table}[ht]', r'\centering',
             rf'\caption{{SIREN vs.\ Fourier-MLP, {rows[0]["bits"]}-bit weights, real round trip. '
             rf'Mean $\pm$ sample std over seeds. SIREN width 71 is parameter-matched to the width-64 Fourier-MLP.}}',
             r'\begin{tabular}{llrrrr}\toprule',
             rf'Image & Model & Params & bpp & PSNR@{b} & PSNR@{last}\\\midrule']
    for im in images:
        if (im, b) in fagg:
            m5, s5, _, _ = stats(fagg[(im, b)])
            ml = stats(fagg[(im, last)])[0] if (im, last) in fagg else float('nan')
            lines.append(f"{im} & Fourier-MLP w64 & 10,627 & {fagg[(im, b)][0]['bpp']:.3f} & "
                         rf"{m5:.2f}$\pm${s5:.2f} & {ml:.2f}\\")
        for (wd, lr) in cfgs:
            g5, gl = agg.get((im, wd, lr, b)), agg.get((im, wd, lr, last))
            if g5:
                m5, s5, _, _ = stats(g5)
                ml = stats(gl)[0] if gl else float('nan')
                lines.append(f"{im} & SIREN w{wd} (lr {lr:g}) & {n_params(wd):,} & {g5[0]['bpp']:.3f} & "
                             rf"{m5:.2f}$\pm${s5:.2f} & {ml:.2f}\\")
        lines.append(r'\addlinespace')
    lines += [r'\bottomrule', r'\end{tabular}', r'\end{table}']
    (out / 'siren_vs_fourier_table.tex').write_text('\n'.join(lines) + '\n')

    # figure: one panel per image, SIREN solid vs Fourier dashed
    fig, axes = plt.subplots(1, len(images), figsize=(3.7 * len(images), 3.6), squeeze=False)
    for ax, im in zip(axes[0], images):
        for ci, (wd, lr) in enumerate(cfgs):
            xs, ym, lo, hi = [], [], [], []
            for s in steps:
                g = agg.get((im, wd, lr, s))
                if g:
                    xs.append(np.mean([x['train_seconds'] for x in g]))
                    m, _, mn, mx = stats(g)
                    ym.append(m); lo.append(mn); hi.append(mx)
            c = f'C{ci}'
            ax.plot(xs, ym, '-o', ms=3, color=c, label=f'SIREN w{wd}, lr {lr:g}')
            ax.fill_between(xs, lo, hi, color=c, alpha=0.2, linewidth=0)
            if b in steps and steps.index(b) < len(xs):
                ax.plot(xs[steps.index(b)], ym[steps.index(b)], '*', ms=11, color=c, mec='k')
        if fagg:
            xs, ym, lo, hi = [], [], [], []
            for s in steps:
                g = fagg.get((im, s))
                if g:
                    xs.append(np.mean([x['train_seconds'] for x in g]))
                    m, _, mn, mx = stats(g)
                    ym.append(m); lo.append(mn); hi.append(mx)
            ax.plot(xs, ym, '--s', ms=3, color='k', label='Fourier-MLP w64')
            ax.fill_between(xs, lo, hi, color='k', alpha=0.12, linewidth=0)
        ax.set_title(im, fontsize=9)
        ax.set_xlabel('training time (s, CPU)')
        ax.grid(alpha=0.3)
    axes[0][0].set_ylabel('PSNR (dB), decoded from bytes')
    handles, labels = axes[0][0].get_legend_handles_labels()
    handles.append(Line2D([], [], marker='*', ls='', ms=11, mfc='white', mec='k'))
    labels.append(f'{b} steps (M2 budget)')
    fig.legend(handles, labels, loc='lower center', ncol=len(handles), frameon=False, fontsize=8)
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    fig.savefig(out / 'siren_vs_fourier.png', dpi=200, bbox_inches='tight')
    fig.savefig(out / 'siren_vs_fourier.pdf', bbox_inches='tight')

    # weight-precision sweep (real round trip) + LaTeX table vs. the M2 Fourier-MLP numbers
    fp = out / 'siren_final_bits.csv'
    if fp.exists():
        with fp.open() as f:
            fr = list(csv.DictReader(f))
        if fr:
            by_sb = {}
            for r in fr:
                st = int(r['step']) if r.get('step') else last
                by_sb.setdefault((st, int(r['bits'])), []).append(r)
            print('\nWeight-precision sweep (mean PSNR over images and seeds):')
            for (st, bt) in sorted(by_sb):
                g = by_sb[(st, bt)]
                print(f"  step {st:5d}, {bt:2d}-bit: {np.mean([float(x['psnr_db']) for x in g]):.2f} dB "
                      f"at {np.mean([float(x['bpp']) for x in g]):.3f} bpp")
            m2 = {}
            if m2_csv:
                with Path(m2_csv).open() as f:
                    for r in csv.DictReader(f):
                        if int(float(r['width'])) == 64 and r['image'] in images:
                            m2.setdefault(int(float(r['bits'])), []).append(r)
            tl = [r'\begin{table}[ht]', r'\centering',
                  r'\caption{Weight-precision sweep after real quantisation and decoding, mean over the same '
                  r'images (and over seeds for SIREN). SIREN: width 71, ' + f'{last}' + r' and ' + f'{b}' +
                  r' steps. Fourier-MLP: width 64, M2 run (' + f'{b}' + r' steps, seed 42).}',
                  r'\begin{tabular}{rrrrrr}\toprule',
                  rf'Bits & SIREN bpp & SIREN@{b} & SIREN@{last} & Fourier bpp & Fourier@{b}\\\midrule']
            for bt in sorted({k[1] for k in by_sb}):
                gb, gl = by_sb.get((b, bt)), by_sb.get((last, bt))
                src = gb or gl
                sb = np.mean([float(x['bpp']) for x in src])
                pb = f"{np.mean([float(x['psnr_db']) for x in gb]):.2f}" if gb else '--'
                pl = f"{np.mean([float(x['psnr_db']) for x in gl]):.2f}" if gl else '--'
                if bt in m2:
                    fb = f"{np.mean([float(x['bpp']) for x in m2[bt]]):.3f}"
                    fpv = f"{np.mean([float(x['psnr_db']) for x in m2[bt]]):.2f}"
                else:
                    fb = fpv = '--'
                tl.append(f'{bt} & {sb:.3f} & {pb} & {pl} & {fb} & {fpv}' + r'\\')
            tl += [r'\bottomrule', r'\end{tabular}', r'\end{table}']
            (out / 'siren_bits_table.tex').write_text('\n'.join(tl) + '\n')
    print(f'\nWrote siren_time_curve_summary.csv, siren_vs_fourier_table.tex, siren_bits_table.tex, '
          f'siren_vs_fourier.png/.pdf to {out}')


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--dataset', type=Path)
    p.add_argument('--out', type=Path, default=Path('siren_results'))
    p.add_argument('--images', nargs='+', type=int, default=[1, 13, 23])
    p.add_argument('--seeds', nargs='+', type=int, default=[42, 43, 44])
    p.add_argument('--widths', nargs='+', type=int, default=[71])
    p.add_argument('--lrs', nargs='+', type=float, default=[1e-3])
    p.add_argument('--bits', type=int, default=8)
    p.add_argument('--final-bits', nargs='+', type=int, default=[6, 8, 10, 12])
    p.add_argument('--steps', type=int, default=20000)
    p.add_argument('--batch', type=int, default=2048)
    p.add_argument('--w0', type=float, default=30.0)
    p.add_argument('--threads', type=int, default=4)
    p.add_argument('--budget', type=int, default=5000)
    p.add_argument('--fourier-csv', type=Path, help='time_seed_raw.csv from m2_time_seed.py')
    p.add_argument('--m2-csv', type=Path, help='M2 neural_all.csv (Fourier-MLP bit sweep at 5,000 steps)')
    p.add_argument('--plot-only', action='store_true')
    a = p.parse_args()
    if a.plot_only:
        rows = load_rows(a.out / 'siren_raw.csv')
    else:
        if torch is None:
            p.error('torch is required for training')
        if a.dataset is None:
            p.error('--dataset required for training')
        rows = train(a)
    summarize(rows, a.out, a.fourier_csv, a.budget, a.m2_csv)


if __name__ == '__main__':
    main()