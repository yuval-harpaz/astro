"""First look at a filter: maps in blocks of 8 px on one common grid, as in the files / with the pipeline's sky levels put back"""
import os, sys
from glob import glob
from concurrent.futures import ThreadPoolExecutor
H = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [H, H + '/roman_seams']
import numpy as np
import roman_plot as rp, prep
from astropy.wcs import WCS
from scipy.ndimage import map_coordinates
D = '/media/yuval/PNY/Roman/helix/'
B = 8


def grid(b, half=.2075, c=(337.41071 - .0095 / np.cos(np.radians(20.81)), -20.83733 + .0265)):
    w = WCS(naxis=2)
    n = int(2 * half * 3600 / .055 / b)
    s = .055 / 3600 * b
    w.wcs.ctype, w.wcs.crval, w.wcs.crpix, w.wcs.cdelt = ['RA---TAN', 'DEC--TAN'], c, [(n + 1) / 2] * 2, [-s, s]
    return w, n


def main(f):
    T = [rp.tile_info(p) for p in sorted(glob(D + f'partial/*_{f}_coadd.asdf'))]
    with ThreadPoolExecutor(4) as ex:
        R = list(ex.map(prep.small, T))
    im = sorted({i for t in T for i in t['images']})
    num = {k: i for i, k in enumerate(im)}
    print(f, len(T), 'tiles', len(im), 'images', im[0], im[-1])
    lv = np.full((len(T), len(im)), np.nan)
    for q, t in enumerate(T):
        lv[q, [num[i] for i in t['images']]] = t['levels']
    off = np.nanmedian(lv - np.nanmedian(lv, 0), 1)
    print('pipeline level per image: spread over tiles', np.nanstd(lv, 0).round(4)[:12], '\nmedian per image', np.nanmedian(lv, 0).round(4))
    w, n = grid(B)
    sky = w.pixel_to_world_values(*np.meshgrid(np.arange(n), np.arange(n)))
    out = [np.full((n, n), np.nan, np.float32) for _ in range(3)]
    for t, (m, c, s, bits, x, y) in zip(T, R):
        lev = dict(zip(t['images'], t['levels']))
        a = m + np.array([np.mean([lev[i] for i in b]) if b else 0 for b in bits], np.float32)[c]
        v = WCS(naxis=2)
        v.wcs.ctype, v.wcs.crval, v.wcs.cdelt = ['RA---TAN', 'DEC--TAN'], t['ref'], [-t['scale'] * B, t['scale'] * B]
        v.wcs.crpix = [(-.5 - (B - 1) / 2) / B - x + 1, (-.5 - (B - 1) / 2) / B - y + 1]
        px, py = v.world_to_pixel_values(*sky)
        k = np.array([sum(1 << num[i] for i in b) % 997 for b in bits], np.float32)[c]
        for o, q in zip(out, (m, a, k)):
            z = map_coordinates(q, [py, px], order=0 if o is out[2] else 1, cval=np.nan)
            h = np.isfinite(z) & ~np.isfinite(o)
            if o is out[1]:
                d = (z - o)[np.isfinite(z) & np.isfinite(o)]
                if len(d) > 500 and T.index(t) % 6 == 0: print('against tiles before: median %.4f' % np.median(d))
            o[h] = z[h]
    np.savez(D + f'look_{f}.npz', raw=out[0], lev=out[1], k=out[2])
    import matplotlib; matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    F, ax = plt.subplots(1, 2, figsize=(20, 10))
    for x, a, t in zip(ax, out, ('files', 'levels put back')):
        a = np.nanmedian(a[:n // 4 * 4, :n // 4 * 4].reshape(n // 4, 4, n // 4, 4).transpose(0, 2, 1, 3).reshape(n // 4, n // 4, 16), -1)
        lo, hi = np.nanpercentile(a, [1, 97])
        x.imshow(a, origin='lower', cmap='gray', vmin=lo, vmax=hi); x.set_title(f'{f} {t} {lo:.3f} {hi:.3f}'); x.axis('off')
    F.tight_layout(); F.savefig(D + f'look_{f}.jpg', dpi=95)


if __name__ == '__main__':
    main(sys.argv[1])
