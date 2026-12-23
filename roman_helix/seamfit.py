"""Level and gradient of each detector from the jumps along the seams (roman_seams/gradients.py) on the common grid: python seamfit.py f062
-> helix/fit_<filt>.npz: p, kind, images, aff. One visit and a nebula all over: no visit differences, no flat-sky term"""
import re, sys
from look import *
import gradients as g
KIND = '2r0.1'


class HMaps(g.Maps):
    def __init__(self, f):
        self.filt = f
        T = [rp.tile_info(p) for p in sorted(glob(D + f'partial/*_{f}_coadd.asdf'))]
        with ThreadPoolExecutor(5) as ex:
            R = list(ex.map(prep.small, T))
        self.images = sorted({i for t in T for i in t['images']})
        self.n, num = len(self.images), {k: i for i, k in enumerate(self.images)}
        assert self.n < 63
        det = [re.search(r'wfi(\d+)', i)[1] for i in self.images]
        self.dets = sorted(set(det))
        self.dn, self.visit = np.array([self.dets.index(d) for d in det]), np.zeros(self.n, int)
        w, n = grid(B)
        sky = w.pixel_to_world_values(*np.meshgrid(np.arange(n), np.arange(n)))
        M, K, S = np.full((n, n), np.nan, np.float32), np.zeros((n, n), np.int64), np.zeros((n, n), np.float32)
        C = {}
        for t, (m, c, s, bits, x, y) in zip(T, R):
            C.update(prep.corners(t))
            lev = dict(zip(t['images'], t['levels']))
            m = m + np.array([np.mean([lev[i] for i in b]) if b else 0 for b in bits], np.float32)[c]
            k = np.array([sum(1 << num[i] for i in b) for b in bits], np.int64)[c]
            v = WCS(naxis=2)
            v.wcs.ctype, v.wcs.crval, v.wcs.cdelt = ['RA---TAN', 'DEC--TAN'], t['ref'], [-t['scale'] * B, t['scale'] * B]
            v.wcs.crpix = [(-.5 - (B - 1) / 2) / B - x + 1, (-.5 - (B - 1) / 2) / B - y + 1]
            px, py = (np.rint(q).astype(int) for q in v.world_to_pixel_values(*sky))
            h = (px >= 0) & (py >= 0) & (px < m.shape[1]) & (py < m.shape[0]) & ~np.isfinite(M)
            M[h], K[h], S[h] = m[py[h], px[h]], k[py[h], px[h]], s[py[h], px[h]]
        self.M, self.K, self.S = M[None], K[None], S[None]
        self.aff = []
        for i in self.images:
            x, y = w.world_to_pixel_values(*C[i].T)
            self.aff.append(np.linalg.lstsq(np.c_[x, y, np.ones(4)], np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]], float), rcond=None)[0])

    def uv(self, i, y, x):
        return np.stack([x, y, np.ones_like(np.asarray(x, float))], -1) @ self.aff[i]


def main(f):
    m = HMaps(f)
    J = np.array([r + (0,) for r in g.seams(m.M[0], m.K[0], m.S[0])], g.DT)
    J = J[J['e'] < .003]
    print(f, m.n, 'images,', len(m.dets), 'detectors,', len(J), 'pieces; jumps', g.stat(J['j']), 'error', np.median(J['e']).round(5))
    for k in ('1', '2', '2r0.1', '3r0.1', '3r0.05,0.2'):
        print('  left-out pieces,', k, g.stat(g.heldout(m, J, kind=k, sk=.01)), flush=True)
    q = g.Fit(m, J, kind=KIND, sk=.01)
    c = q.map(m.K[0])
    c[m.K[0] == 0] = np.nan
    c -= np.nanmedian(c)
    print('  all pieces', KIND, g.stat(J['j'] - q.eqs(J) @ q.p), 'subtracted 1..99%', np.nanpercentile(c, [1, 99]).round(4))
    np.savez(D + f'fit_{f}.npz', p=q.p, images=m.images, aff=np.array(m.aff), M=m.M[0], c=c)


if __name__ == '__main__':
    main(sys.argv[1])
