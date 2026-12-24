"""Small maps of all tiles of a filter for the seam fit: python prep.py f062  ->  work/prep_f062.npz
Per visit, in blocks of 8 pixels on the grid of the projection region: level (pipeline's sky levels put back, joined over tiles),
which detector images are averaged (bit mask), and how uniform the block is. Also the corners of the detector images."""
import os, re, sys, warnings
from concurrent.futures import ThreadPoolExecutor
from glob import glob
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import roman_plot as rp
from roman_seams.gradients import code
warnings.simplefilter('ignore', RuntimeWarning)
D, W, B = '/media/yuval/PNY/Roman/antennae/', '/media/yuval/PNY/Roman/work/', 8


def corners(t):
    """{detector image: its 4 corners (ra, dec)}"""
    tree, _ = rp.read_tree(t['path'])
    e = tree.index('name: s_region')
    P = re.findall(r"POLYGON[^,\]']*", tree[tree.rfind('!table/column', 0, e):e])
    assert len(P) == len(t['images'])
    return {i: np.array(p.split()[2:10], float).reshape(4, 2) for i, p in zip(t['images'], P)}


def small(t):
    a = rp.read_block(t['path'], t['off'], (t['ny'], t['nx']))
    k, bits = rp.read_context(t)
    if t['flip']:
        a, k = a[:, ::-1], k[:, ::-1]
    y, x = -t['y0'] % B, -t['x0'] % B
    ny, nx = (t['ny'] - y) // B, (t['nx'] - x) // B
    cut = np.s_[y:y + ny * B, x:x + nx * B]
    m = np.nanmean(np.where(a[cut] > 0, a[cut], np.nan).reshape(ny, B, nx, B), (1, 3))
    k = k[cut].reshape(ny, B, nx, B)
    c = k[:, B // 2, :, B // 2]
    return m, c, (k == c[:, None, :, None]).mean((1, 3)), bits, (t['x0'] + x) // B, (t['y0'] + y) // B


def maps(T, R, say=print):
    """T: tile_info of the tiles, R: small() of each -> dict for gradients.Maps"""
    images = sorted({i for t in T for i in t['images']})
    n, num, vis = len(images), {k: i for i, k in enumerate(images)}, sorted({t['visit'] for t in T})
    # one level per detector image: the pipeline's, whose zero differs between tiles
    eq, rh = [], []
    for q, t in enumerate(T):
        for i, v in zip(t['images'], t['levels']):
            e = np.zeros(n + len(T)); e[num[i]] = e[n + q] = 1; eq.append(e); rh.append(v)
    sol = np.linalg.lstsq(np.vstack([eq, 1e-3 * np.eye(n + len(T))]), np.r_[rh, np.zeros(n + len(T))], rcond=None)[0]
    x0, y0 = min(r[4] for r in R), min(r[5] for r in R)
    nx, ny = max(r[4] + r[0].shape[1] for r in R) - x0, max(r[5] + r[0].shape[0] for r in R) - y0
    M, K = np.full((len(vis), ny, nx), np.nan, np.float32), np.zeros((len(vis), ny, nx), np.int64)
    S = np.zeros((len(vis), ny, nx), np.float32)
    for t, (m, c, s, bits, x, y) in zip(T, R):
        lev, v = dict(zip(t['images'], t['levels'])), vis.index(t['visit'])
        m = m + np.array([np.mean([lev[i] for i in b]) if b else 0 for b in bits], np.float32)[c]
        c = np.array([code([num[i] for i in b], n) for b in bits], np.int64)[c]
        at = np.s_[v, y - y0:y - y0 + m.shape[0], x - x0:x - x0 + m.shape[1]]
        f = ~np.isfinite(M[at]) & np.isfinite(m)
        both = np.isfinite(M[at]) & np.isfinite(m)
        if both.any():
            say(t['cell'], t['visit'][-1], 'against its neighbours: median %.5f, 95%% within %.5f' % (np.median((m - M[at])[both]), np.percentile(np.abs(m - M[at])[both], 95)))
        M[at][f], K[at][f], S[at][f] = m[f], c[f], s[f]
    C = {}
    for t in T:
        C.update(corners(t))
    return dict(M=M, K=K, S=S, x0=x0, y0=y0, images=images, visit=np.array([next(vis.index(t['visit']) for t in T if i in t['images']) for i in images]),
                level=sol[:n], corners=np.array([C[i] for i in images]), ref=T[0]['ref'], scale=T[0]['scale'])


def main(filt):
    T = [rp.tile_info(p) for p in sorted(glob(D + f'*_{filt}_coadd.asdf'))]
    with ThreadPoolExecutor(3) as ex:
        z = maps(T, list(ex.map(small, T)))
    np.savez(W + f'prep_{filt}.npz', **z)
    print(filt, len(T), 'tiles', z['M'].shape, len(z['images']), 'images')


if __name__ == '__main__':
    main(sys.argv[1])
