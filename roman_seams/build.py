"""Mosaic of a filter with the detector gradients taken off: python build.py f062  (after prep.py and gradients.py f062 measure)
-> antennae/roman_f062_gradient.pkl: data, sub (what was subtracted), raw, weight, header; block 6, the same grid for all filters
python build.py f062 x44y37: only this tile, full resolution -> roman_f062_x44y37.pkl"""
import pickle, sys, time
from concurrent.futures import ThreadPoolExecutor
from glob import glob
from scipy.ndimage import map_coordinates
from gradients import *
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import roman_plot as rp
D = '/media/yuval/PNY/Roman/antennae/'
KIND, FLAT = '3r0.05,0.2', .006


def fit(filt):
    m, J = Maps(filt), np.load(W + f'jumps_{filt}.npz')['J']
    f0 = Fit(m, J, kind=KIND)
    sky = empty_sky(m, np.array([f0.map(k) for k in m.K]), 32)[0]
    f = Fit(m, J, kind=KIND, sky=sky, flat=FLAT / 2)  # 32: a quarter of the equations of 16 -> half the error
    r, C = J['j'] - f.eqs(J) @ f.p, np.array([f.map(k) for k in m.K])
    for k, t in (0, 'seams visit 1'), (1, 'seams visit 2'), (9, 'between visits'):
        q = J['kind'] == k
        print(f'{filt} {t}: {q.sum()} pieces, x1000 median / 90%: before {stat(J["j"][q])}, after {stat(r[q])}')
    return m, f, C


def main(filt, tile=''):
    F, step = (1, 16) if tile else (6, 4)  # block, and the spacing (blocks) at which the smooth gradients are calculated
    t0 = time.time()
    m, f, _ = fit(filt)
    print(f'fitted, {time.time() - t0:.0f} s', flush=True)
    T = [rp.tile_info(p) for p in sorted(glob(D + f'*{tile}_{filt}_coadd.asdf'))]
    X, Y = min(t['x0'] for t in T) // F, min(t['y0'] for t in T) // F
    NX, NY = max(t['x0'] + t['nx'] - 1 for t in T) // F - X + 1, max(t['y0'] + t['ny'] - 1 for t in T) // F - Y + 1
    raw, sub, wt = (np.zeros((NY, NX), np.float32) for _ in range(3))
    num = {k: i for i, k in enumerate(m.images)}

    def one(t):
        s, w, (bt, shares, _) = rp.read_tile(t, F, True)
        x, y, lev, c = t['x0'] // F, t['y0'] // F, dict(zip(t['images'], t['levels'])), np.zeros_like(s)
        for k, i, j, b in shares:
            # smooth: every step-th pixel, then interpolated
            sh = [n // step + 2 for n in b.shape]
            yy, xx = np.mgrid[:sh[0], :sh[1]] * float(step)
            yy, xx, g = (yy + y + i) * F + (F - 1) / 2, (xx + x + j) * F + (F - 1) / 2, 0
            for n in bt[k]:
                q = np.stack([xx, yy, np.ones_like(xx)], -1) @ m.aff[num[n]]
                g = g + f.image(num[n], q) + m.level[num[n]] - lev[n]
            g = map_coordinates(g, np.meshgrid(*[np.arange(n) / step for n in b.shape], indexing='ij'), order=1)
            c[i:i + b.shape[0], j:j + b.shape[1]] += (g / len(bt[k]) * b).astype(np.float32)
        return s, w, c, x - X, y - Y
    with ThreadPoolExecutor(3) as ex:
        for s, w, c, x, y in ex.map(one, T):
            at = np.s_[y:y + s.shape[0], x:x + s.shape[1]]
            raw[at] += s; wt[at] += w; sub[at] += c
    for a in raw, sub:
        a[wt > 0] /= wt[wt > 0]
        a[wt <= 0] = np.nan
    data = raw - sub
    q = np.nanmedian(raw) - np.nanmedian(data)
    data, sub = data + q, sub - q
    w = WCS(naxis=2)
    w.wcs.ctype, w.wcs.crval = ['RA---TAN', 'DEC--TAN'], T[0]['ref']
    w.wcs.crpix = [(-0.5 - (F - 1) / 2) / F - X + 1, (-0.5 - (F - 1) / 2) / F - Y + 1]
    w.wcs.cdelt = [-T[0]['scale'] * F, T[0]['scale'] * F]
    h = w.to_header()
    h['FILTER'] = filt.upper()
    with open(D + f'roman_{filt}_{tile or "gradient"}.pkl', 'wb') as o:
        pickle.dump({'data': data, 'sub': sub, 'raw': raw, 'weight': wt, 'header': h.tostring(), 'filt': filt, 'block': F, 'X': X, 'Y': Y}, o, protocol=4)
    print(filt, data.shape, 'range', np.nanpercentile(data, [0, 3, 50, 98, 99.9, 100]).round(3), 'subtracted', np.nanpercentile(sub, [1, 50, 99]).round(4))


if __name__ == '__main__':
    main(*sys.argv[1:])
