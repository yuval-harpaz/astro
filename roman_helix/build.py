"""Mosaic of one filter on the common grid of look.grid, with the pipeline's sky levels put back and the detector
levels and gradients of seamfit.py taken off: python build.py f184 [block, 4]
-> helix/helix_<filt>_b<block>.npy (float32, row 0 south, east left; NaN = no data)"""
import re, sys, time
from look import *
import gradients as g
from seamfit import KIND
STEP = 100  # pixels between the points where a gradient is calculated


def correction(t, idx, bits, fit, v1):
    """what to subtract from each pixel: the mean over its detector images. v1: WCS of the tile as stored"""
    num, w8 = {k: i for i, k in enumerate(fit['images'])}, grid(B)[0]
    acc, cnt = np.zeros(idx.shape, np.float32), np.maximum(np.array([len(b) for b in bits]), 1).astype(np.float32)[idx]
    nb = g.basis(np.zeros((1, 2)), KIND).shape[1]
    dets = [re.search(r'wfi(\d+)', i)[1] for i in fit['images']]
    order = sorted(set(dets))
    for i in t['images']:
        h = np.array([i in b for b in bits])[idx]
        ys, xs = np.flatnonzero(h.any(1)), np.flatnonzero(h.any(0))
        if not len(ys):
            continue
        y0, y1, x0, x1 = ys[0], ys[-1] + 1, xs[0], xs[-1] + 1
        gy, gx = np.arange((y1 - y0) // STEP + 2.) * STEP + y0, np.arange((x1 - x0) // STEP + 2.) * STEP + x0
        x, y = w8.world_to_pixel_values(*v1.pixel_to_world_values(*np.meshgrid(gx, gy)))
        k = num[i]
        o = len(num) + 1 + nb * order.index(dets[k])
        c = fit['p'][k] + g.basis(np.stack([x, y, np.ones_like(x)], -1) @ fit['aff'][k], KIND) @ fit['p'][o:o + nb]
        # linear interpolation, rows then columns
        a, b = np.arange(y1 - y0) / STEP, np.arange(x1 - x0) / STEP
        ia, ib = a.astype(int), b.astype(int)
        c = c[ia] * (1 - a + ia)[:, None] + c[ia + 1] * (a - ia)[:, None]
        c = c[:, ib] * (1 - b + ib) + c[:, ib + 1] * (b - ib)
        q = np.s_[y0:y1, x0:x1]
        acc[q] += np.where(h[q], c, 0).astype(np.float32)
    return acc / cnt


def tile(t, F, w, n, fit=None):
    shape = t['ny'], t['nx']
    a, q = (rp.read_block(t['path'], t[k], shape) for k in ('off', 'woff'))
    idx, bits = rp.read_context(t)
    lev = dict(zip(t['images'], t['levels']))
    q = np.where((a > 0) & np.isfinite(q), q, 0).astype(np.float32)
    a = np.where(q > 0, a + np.array([np.mean([lev[i] for i in b]) if b else 0 for b in bits], np.float32)[idx], 0)
    if fit is not None:
        v = WCS(naxis=2)
        v.wcs.ctype, v.wcs.crval = ['RA---TAN', 'DEC--TAN'], t['ref']
        v.wcs.cdelt = [t['scale'] * (1 if t['flip'] else -1), t['scale']]
        v.wcs.crpix = [t['x0'] + t['nx'] + .5 if t['flip'] else .5 - t['x0'], .5 - t['y0']]
        a = np.where(q > 0, a - correction(t, idx, bits, fit, v), 0)
    if t['flip']:
        a, q = a[:, ::-1], q[:, ::-1]
    s, q = rp.bin_sum(a * q, t['x0'], t['y0'], F), rp.bin_sum(q, t['x0'], t['y0'], F)
    a = np.where(q > 0, s / np.maximum(q, 1e-12), np.nan)
    x, y = t['x0'] // F, t['y0'] // F
    v = WCS(naxis=2)
    v.wcs.ctype, v.wcs.crval, v.wcs.cdelt = ['RA---TAN', 'DEC--TAN'], t['ref'], [-t['scale'] * F, t['scale'] * F]
    v.wcs.crpix = [(-.5 - (F - 1) / 2) / F - x + 1, (-.5 - (F - 1) / 2) / F - y + 1]
    e = np.linspace(0, a.shape[1] - 1, 9), np.linspace(0, a.shape[0] - 1, 9)
    X, Y = w.world_to_pixel_values(*v.pixel_to_world_values(*np.meshgrid(*e)))
    x0, x1, y0, y1 = max(int(X.min()), 0), min(int(X.max()) + 2, n), max(int(Y.min()), 0), min(int(Y.max()) + 2, n)
    if x1 <= x0 or y1 <= y0:
        return None
    # the two projections differ by a smooth map: exact every 32 pixels, interpolated between
    gy, gx = np.arange((y1 - y0) // 32 + 2) * 32., np.arange((x1 - x0) // 32 + 2) * 32.
    P = v.world_to_pixel_values(*w.pixel_to_world_values(*np.meshgrid(gx + x0, gy + y0)))
    c = np.meshgrid(np.arange(y1 - y0) / 32, np.arange(x1 - x0) / 32, indexing='ij')
    px, py = (map_coordinates(p, c, order=1) for p in P)
    return np.s_[y0:y1, x0:x1], map_coordinates(a, [py, px], order=1, cval=np.nan).astype(np.float32)


def main(f, F=4):
    t0 = time.time()
    T = [rp.tile_info(p) for p in sorted(glob(D + f'partial/*_{f}_coadd.asdf'))]
    assert len(T) == 30 and all(t['levels'] for t in T)
    w, n = grid(F)
    fit = dict(np.load(D + f'fit_{f}.npz'))
    s, c = np.zeros((n, n), np.float32), np.zeros((n, n), np.uint8)
    diffs = []
    with ThreadPoolExecutor(5) as ex:
        for r in ex.map(lambda t: tile(t, F, w, n, fit), T):
            if r:
                h = np.isfinite(r[1])
                both = h & (c[r[0]] > 0)
                if both.sum() > 5000:
                    diffs.append(np.median((r[1] - s[r[0]] / np.maximum(c[r[0]], 1))[both]))
                s[r[0]][h] += r[1][h]
                c[r[0]] += h
    a = np.where(c > 0, s / np.maximum(c, 1), np.nan).astype(np.float32)
    np.save(D + f'helix_{f}_b{F}.npy', a)
    print(f, a.shape, 'covered', np.isfinite(a).mean().round(4), 'overlaps, largest median difference %.5f' % np.max(np.abs(diffs)),
          'percentiles', np.nanpercentile(a[::3, ::3], [1, 5, 25, 50, 90, 98, 99.8]).round(3), f'{time.time() - t0:.0f} s')


if __name__ == '__main__':
    main(sys.argv[1], *map(int, sys.argv[2:]))
