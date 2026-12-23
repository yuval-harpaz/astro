"""Color image of the Helix: python color.py [block, 4] -> helix/helix_color_b<block>.jpg, helix_bsky.jpg (small), helix_gradients.jpg
Each filter: a plane off (seams cannot tell a slope over the whole field), asinh stretch (faint outer ring and bright inner ring together).
Red F184, green 40% F184 + 60% F106, blue F062"""
import os, sys
import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter
D = '/media/yuval/PNY/Roman/helix/'
CROP = 408, 6404, 6, 6140  # rows from the south, columns, at block 4


def load(f, F=4):
    y0, y1, x0, x1 = (v * 4 // F for v in CROP)
    a = np.load(D + f'helix_{f}_b{F}.npy', mmap_mode='r')[y0:y1, x0:x1][::-1].copy()
    bad = ~np.isfinite(a)  # saturated centers of stars: from the neighbors
    s = 8 / F
    a[bad] = (gaussian_filter(np.where(bad, 0, a), s) / np.maximum(gaussian_filter((~bad).astype(np.float32), s), 1e-6))[bad]
    return a, bad.sum()


def stretch(a, lo, hi, soft):
    """0 at lo, 1 at hi; linear up to about soft, logarithmic above"""
    return np.arcsinh(np.maximum(a - lo, 0) / soft) / np.arcsinh((hi - lo) / soft)


def plane(a, n):
    """slope (east-west, north-south) of the faint level outside the nebula, n x n blocks"""
    h, w = a.shape[0] // n, a.shape[1] // n
    q = np.percentile(a[:h * n, :w * n].reshape(h, n, w, n).transpose(0, 2, 1, 3).reshape(h, w, -1), 20, -1).ravel()
    y, x = np.mgrid[:h, :w]
    X = np.c_[np.ones(h * w), (x.ravel() + .5) / w - .5, (y.ravel() + .5) / h - .5]
    k = np.hypot(X[:, 1] + .03, X[:, 2] - .07) > .47
    X, q, u = X[k], q[k], np.ones(k.sum())
    for _ in range(30):  # above the plane: more likely nebula
        p = np.linalg.lstsq(X * u[:, None], q * u, rcond=None)[0]
        e = q - X @ p
        u = np.where(e > 0, .35, 1) / np.sqrt(1 + (e / (2 * np.median(np.abs(e)))) ** 2)
    return p[1:]


def layer(f, F, lo, hi, soft):
    a, n = load(f, F)
    p = plane(a, 480 // F)
    H, W = a.shape
    a -= (p[0] * (np.arange(W) / W - .5) + p[1] * (np.arange(H) / H - .5)[:, None]).astype(np.float32)
    lo, hi = np.percentile(a[::3, ::3], [lo, hi])
    print(f, a.shape, n, 'empty pixels filled, plane x1000', (p * 1000).round(1), 'limits', lo.round(3), hi.round(3), flush=True)
    return np.clip(stretch(a, lo, hi, soft), 0, 1).astype(np.float32)


def small(im, side, name, limit):
    im = im.resize((side, round(side * im.size[1] / im.size[0])), Image.LANCZOS)
    for q in range(95, 40, -3):
        im.save(D + name, quality=q, optimize=True)
        if os.path.getsize(D + name) < limit:
            return print(name, im.size, 'quality', q, os.path.getsize(D + name))


def main(F=4):
    r, g, b = layer('f184', F, 1, 99.85, .07), layer('f106', F, 1.5, 99.9, .035), layer('f062', F, 1.5, 99.93, .09)
    rgb = np.stack([r, .4 * r + .6 * g, b], -1) ** 1.1
    im = Image.fromarray((rgb * 255).round().astype(np.uint8))
    im.save(D + f'helix_color_b{F}.jpg', quality=95)
    print(im.size)
    small(im, 2600, 'helix_bsky.jpg', 1900000)


def gradients():
    """before / subtracted / after of each filter"""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(3, 3, figsize=(20, 20.4), facecolor='black')
    for row, f in zip(ax, ('f184', 'f106', 'f062')):
        z = np.load(D + f'fit_{f}.npz')
        M, c = (z[k][204:3202, 3:3070] for k in ('M', 'c'))
        for x, a, t in zip(row, (M, c, M - c), ('before', 'subtracted', 'after')):
            if t == 'subtracted':
                x.imshow(a, origin='lower', cmap='RdBu_r', vmin=-.025, vmax=.025, interpolation='antialiased')
            else:
                lo, hi = np.nanpercentile(a, [.5, 99.5])
                x.imshow(stretch(a, lo, hi, .03), origin='lower', cmap='gray', vmin=0, vmax=1, interpolation='antialiased')
            x.set_title(f'{f.upper()} {t}', color='white', fontsize=22)
            x.axis('off')
    fig.subplots_adjust(.003, .003, .997, .973, .01, .05)
    fig.savefig(D + 'helix_gradients.png', dpi=130, facecolor='black')
    small(Image.open(D + 'helix_gradients.png').convert('RGB'), 2400, 'helix_gradients.jpg', 1900000)


if __name__ == '__main__':
    gradients()
    main(*map(int, sys.argv[1:]))
