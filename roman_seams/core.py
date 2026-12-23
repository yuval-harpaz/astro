"""The cores of the Antennae from one tile at full resolution, filt05, Blue 50%: python core.py  (after build.py <filt> x44y37 for each filter)
-> antennae/antennae_core_filt05_fac<factor>.jpg"""
import sys
from scipy.ndimage import gaussian_filter, label
from color import *
TILE, FILTS = 'x44y37', ['f062', 'f087', 'f158', 'f184']
BOX = np.s_[700:3900, 400:3800]  # y, x in the tile, north up


def fill(a, f):
    """pixels without data (saturated centers) get the mean of their neighbors"""
    bad = ~np.isfinite(a)
    l, n = label(bad, np.ones((3, 3)))
    print(f, bad.sum(), 'empty pixels filled, holes:', n, 'largest:', np.bincount(l.ravel())[1:].max() if n else 0)
    a[bad] = (gaussian_filter(np.where(bad, 0, a), 1.5) / np.maximum(gaussian_filter((~bad).astype(np.float32), 1.5), 1e-6))[bad]
    return a


def main(factors):
    A = []
    for f in FILTS:
        with open(D + f'roman_{f}_{TILE}.pkl', 'rb') as o:
            A.append(fill(pickle.load(o)['data'][BOX].copy(), f))
    full = np.all([np.isfinite(a) for a in A], 0)
    print('all filters in', full.mean().round(5), 'of the picture')
    cols = cl.colors_by_filt([int(f[1:]) for f in FILTS], .5)
    for fac in factors:
        rgb = sum(layer(np.where(full, a, np.nan), fac)[..., None] * np.array(c, np.float32) for a, c in zip(A, cols))
        rgb = np.clip(cl.blc_image(rgb / rgb.max()), 0, 1)
        print(fac, 'saturated', (rgb.min(-1) > .98).mean().round(5))
        Image.fromarray((rgb[::-1] * 255).round().astype(np.uint8)).save(D + f'antennae_core_filt05_fac{fac:g}.jpg', quality=95)


if __name__ == '__main__':
    main([float(a) for a in sys.argv[1:]] or [2])
