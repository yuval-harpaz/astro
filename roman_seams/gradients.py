"""One gradient per detector, in the detector's own frame, from the maps of prep.py. See ROMAN_MOSAIC_NOTES.md
    python gradients.py f062 measure   -> work/jumps_f062.npz (jumps along the seams, differences of the visits)
    python gradients.py f062 test      -> compares models on left-out pieces"""
import os, re, sys, warnings
import numpy as np
from astropy.wcs import WCS
from scipy.ndimage import distance_transform_edt as edt, gaussian_filter, label, maximum_filter, percentile_filter
warnings.simplefilter('ignore', RuntimeWarning)
W, B = '/media/yuval/PNY/Roman/work/', 8
REACH, PIECE = 10, 32  # blocks: how far from a seam, length of a piece


class Maps:
    def __init__(self, filt):
        """filt: 'f062' (the file of prep.py) or the dict of prep.maps"""
        z = np.load(W + f'prep_{filt}.npz') if isinstance(filt, str) else filt
        self.big = []  # large objects, never empty sky: x, y, radius in blocks of the maps
        self.filt, self.K, self.S = filt, z['K'], z['S']
        self.x0, self.y0, self.images, self.visit, self.level = int(z['x0']), int(z['y0']), list(z['images']), z['visit'], z['level']
        self.n = len(self.images)
        det = [re.search(r'wfi(\d+)', i)[1] for i in self.images]
        self.dets = sorted(set(det))
        self.dn = np.array([self.dets.index(d) for d in det])
        w = WCS(naxis=2)
        w.wcs.ctype, w.wcs.crval, w.wcs.crpix = ['RA---TAN', 'DEC--TAN'], z['ref'], [0, 0]
        w.wcs.cdelt = [-float(z['scale']), float(z['scale'])]
        self.w, self.scale, self.aff = w, float(z['scale']), []
        for c in z['corners']:  # pixels of the region's grid -> detector frame, -1 ... 1
            x, y = w.wcs_world2pix(c[:, 0], c[:, 1], 0)
            self.aff.append(np.linalg.lstsq(np.c_[x + 0.5, y + 0.5, np.ones(4)], np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]], float), rcond=None)[0])
        self.M = np.array([m - self.mean(k, self.level) for m, k in zip(z['M'], self.K)])  # STScI's level off, the same in all tiles

    def mean(self, K, val):
        """mean over the images of each pixel; val: a number for each image"""
        u, inv = np.unique(K, return_inverse=True)
        return np.array([np.mean([val[i] for i in bits(k)]) if k else 0 for k in u], np.float32)[inv].reshape(K.shape)

    def uv(self, i, y, x):
        """y, x: in blocks of the maps"""
        X, Y = (np.asarray(x, float) + self.x0) * B + (B - 1) / 2, (np.asarray(y, float) + self.y0) * B + (B - 1) / 2
        return np.stack([X, Y, np.ones_like(X)], -1) @ self.aff[i]


BIG, SETS = 1 << 62, []  # more than 62 images do not fit in the bits of an int64: BIG + the place of the set of images in SETS


def code(images, n):
    """The set of images of a pixel (numbers below n) as one int64: a bit for each, or with n > 62 a number for the set"""
    images = sorted(images)
    if n <= 62 or not images:
        return sum(1 << i for i in images)
    if images not in SETS:
        SETS.append(images)
    return BIG + SETS.index(images)


def bits(k):
    k = int(k)
    if k >= BIG:
        return SETS[k - BIG]
    return [i for i in range(k.bit_length()) if k >> i & 1]


def having(K, n):
    """For each image below n: where it is in K (bool array)"""
    u, inv = np.unique(K, return_inverse=True)
    sets = [set(bits(k)) for k in u]
    for i in range(n):
        yield np.array([i in s for s in sets], bool)[inv].reshape(K.shape)


def seams(M, K, S):
    """Jumps along the seams of one visit: rows a, b (images on the two sides), y, x, jump a - b, its error, level"""
    ok = (S > 0.8) & np.isfinite(M) & (K > 0)
    for k in np.unique(K):
        l, _ = label(K == k)
        ok &= ~((l > 0) & (np.bincount(l.ravel())[l] < 400))
    hole = K == 0
    l, _ = label(hole)
    hole &= np.bincount(l.ravel())[l] >= 400
    R = np.where(hole, 0, K)
    i = edt(~(ok | hole), return_distances=False, return_indices=True)
    R = R[tuple(i)]
    good, near = ok & (R == K), {}
    for k in np.unique(R[R > 0]):
        ys, xs = np.nonzero(R == k)
        s = np.s_[max(ys.min() - 2, 0):ys.max() + 3, max(xs.min() - 2, 0):xs.max() + 3]
        d, (iy, ix) = edt(R[s] == k, return_indices=True)
        q = (R[s] == k) & (d <= REACH + .5) & (d > 1.6) & good[s]
        y, x = np.nonzero(q)
        near[k] = y + s[0].start, x + s[1].start, d[q], R[s][iy[q], ix[q]], iy[q] + s[0].start, ix[q] + s[1].start
    out = []
    for a in near:
        for b in near:
            if b <= a:
                continue
            A, Q = [v[near[a][3] == b] for v in near[a]], [v[near[b][3] == a] for v in near[b]]
            if len(A[0]) < 60 or len(Q[0]) < 60:
                continue
            ca, cb = [p[4] // PIECE * 1000 + p[5] // PIECE for p in (A, Q)]
            for c in np.intersect1d(ca, cb):
                p, q = ca == c, cb == c
                if p.sum() < 60 or q.sum() < 60:
                    continue
                y, x = np.r_[A[0][p], Q[0][q]], np.r_[A[1][p], Q[1][q]]
                v = M[y, x]
                G = np.c_[np.ones(len(v)), np.r_[np.ones(p.sum()), np.zeros(q.sum())], np.r_[A[2][p], -Q[2][q]], y - y.mean()]
                u = np.ones(len(v))
                for _ in range(12):
                    f = np.linalg.lstsq(G * u[:, None], v * u, rcond=None)[0]
                    r = v - G @ f
                    s = 1.4826 * np.median(np.abs(r - np.median(r))) + 1e-6
                    r = np.abs(r)
                    u = np.where(r > 2.5 * s, 0, np.sqrt(np.minimum(1, 1.5 * s / np.maximum(r, 1e-9))))
                    if (u > 0).sum() < 40:
                        break
                g = G * u[:, None]
                if np.linalg.cond(g) < 1e6:
                    out.append((a, b, y.mean(), x.mean(), f[1], s * np.sqrt(np.linalg.inv(g.T @ g)[1, 1]), f[0]))
    return out


def between(M1, K1, S1, M2, K2, S2):
    """Difference of two visits in squares of PIECE blocks, for each pair of image sets"""
    ok, out = np.isfinite(M1) & np.isfinite(M2) & (S1 > .9) & (S2 > .9), []
    for y in range(0, M1.shape[0], PIECE):
        for x in range(0, M1.shape[1], PIECE):
            s = np.s_[y:y + PIECE, x:x + PIECE]
            if ok[s].sum() < 100:
                continue
            for a, b in {(p, q) for p, q in zip(K1[s][ok[s]], K2[s][ok[s]])}:
                q = ok[s] & (K1[s] == a) & (K2[s] == b)
                if q.sum() < 100:
                    continue
                m, d = (M1[s] + M2[s])[q] / 2, (M1[s] - M2[s])[q]
                f = m <= np.median(m)
                yy, xx = np.nonzero(q)
                e = 1.4826 * np.median(np.abs(d[f] - np.median(d[f]))) / np.sqrt(f.sum()) * 1.25
                out.append((a, b, y + yy[f].mean(), x + xx[f].mean(), np.median(d[f]), e, np.median(m)))
    return out


DT = [('a', 'i8'), ('b', 'i8'), ('y', 'f8'), ('x', 'f8'), ('j', 'f8'), ('e', 'f8'), ('m', 'f8'), ('kind', 'i4')]


def measure(m, M=None):
    M = m.M if M is None else M
    J = [r + (min(v, 7),) for v in range(len(M)) for r in seams(M[v], m.K[v], m.S[v])]
    J += [r + (9,) for v in range(len(M)) for u in range(v) for r in between(M[u], m.K[u], m.S[u], M[v], m.K[v], m.S[v])]
    J = np.array(J, DT)
    return J[J['e'] < .003]


def basis(q, kind):
    """kind: degree of the polynomial, 'r', width of the rims (0.1: a tenth of half the detector)"""
    d, _, r = kind.partition('r')
    u, v = np.clip(q[..., 0], -1.02, 1.02), np.clip(q[..., 1], -1.02, 1.02)
    b = [u ** i * v ** j for i in range(int(d) + 1) for j in range(int(d) + 1 - i) if i + j]
    for w in r.split(',') if r else []:
        b += [np.exp((g - 1) / float(w)) for g in (u, -u, v, -v)]
    return np.stack(b, -1)


def empty_sky(m, C=None, b=16):
    """Blocks of empty sky (b x b blocks of the maps; not the galaxy, tails, bright stars): rows as measure() gives, with the level
    itself in j, b = 0 and kind 8. C: a correction already found (maps), to tell the objects better"""
    M = m.M if C is None else m.M - C
    n = np.isfinite(M).sum(0)
    a = np.where(n > 0, np.nansum(M, 0) / np.maximum(n, 1), np.nan)
    ny, nx = a.shape[0] // b, a.shape[1] // b
    bl = lambda a, q: np.nanpercentile(a[:ny * b, :nx * b].reshape(ny, b, nx, b).transpose(0, 2, 1, 3).reshape(ny, nx, b * b), q, -1)
    q = bl(a, 30)
    f = np.where(np.isfinite(q), q, np.nanmedian(q))
    bg = gaussian_filter(percentile_filter(f, 25, size=max(9, 480 // b)), 160 / b)
    obj = maximum_filter(f - bg > .004, 5) | ~np.isfinite(q)
    yy, xx = (np.mgrid[:ny, :nx] + .5) * b
    for x, y, r in m.big:  # wider than the window of bg, which would take them for sky
        obj |= (xx - x) ** 2 + (yy - y) ** 2 < r ** 2
    out = []
    for v in range(len(M)):
        k = m.K[v][b // 2::b, b // 2::b][:ny, :nx]
        z = bl(m.M[v], 30)
        same = (m.K[v][:ny * b, :nx * b].reshape(ny, b, nx, b) == k[:, None, :, None]).mean((1, 3)) > .8
        for y, x in np.argwhere(np.isfinite(z) & ~obj & same & (k > 0)):
            out.append((k[y, x], 0, (y + .5) * b - .5, (x + .5) * b - .5, z[y, x], 0, 0, 8))
    out = np.array(out, DT)
    if len(out):
        out['j'] -= np.median(out['j'])
    return out, obj


class Fit:
    def __init__(self, m, J, kind='2r0.1', shared=True, sk=.0005, sp=.02, sky=None, flat=.01):
        self.m, self.kind, self.shared = m, kind, shared
        self.nb = basis(np.zeros((1, 2)), kind).shape[1]
        self.col = m.dn if shared else m.dn + len(m.dets) * m.visit
        nv, self.np = max(m.visit) + 1, self.nb * (max(self.col) + 1)
        self.sky = np.median(J['m'])
        self.pri = np.diag(np.r_[np.ones(m.n) / sk, np.ones(nv) / .01, np.ones(self.np) / sp])
        self.nv = nv
        self.S, self.flat = sky, flat
        self.p = self.solve(J)

    def eqs(self, J):
        m = self.m
        E = np.zeros((len(J), m.n + self.nv + self.np))
        for sg, f in (1, 'a'), (-1, 'b'):
            c = np.array([len(bits(k)) for k in J[f]])
            for i, h in enumerate(having(J[f], m.n)):
                h = np.flatnonzero(h)
                if len(h):
                    E[h, i] += sg / c[h]
                    E[h, m.n + m.visit[i]] += sg / c[h]
                    o = m.n + self.nv + self.nb * self.col[i]
                    E[h, o:o + self.nb] += sg * basis(m.uv(i, J['y'][h], J['x'][h]), self.kind) / c[h, None]
        return E

    def solve(self, J):
        E, u = self.eqs(J), np.ones(len(J))
        w = 1 / np.sqrt(J['e'] ** 2 + .0005 ** 2 + (.03 * np.maximum(J['m'] - self.sky, 0)) ** 2)  # bright light: less exact
        pri, rhs = self.pri, np.zeros(len(self.pri))
        if self.S is not None:  # the empty sky is flat, weakly: seams cannot tell a slope over the whole field
            X = self.eqs(self.S)
            X -= X.mean(0)
            pri, rhs = np.vstack([pri, X / self.flat]), np.r_[rhs, (self.S['j'] - self.S['j'].mean()) / self.flat]
        N0, y0 = pri.T @ pri, pri.T @ rhs
        for _ in range(15):
            k = E * (w * u)[:, None]
            p = np.linalg.solve(N0 + k.T @ k, y0 + k.T @ (J['j'] * w * u))
            r = np.abs(J['j'] - E @ p) * w
            u = np.sqrt(np.minimum(1, 2.5 / np.maximum(r, 1e-9)))
        return p

    def image(self, i, q):
        """what to subtract from image i at detector frame q, besides STScI's level"""
        o = self.m.n + self.nv + self.nb * self.col[i]
        return self.p[i] + self.p[self.m.n + self.m.visit[i]] + basis(q, self.kind) @ self.p[o:o + self.nb]

    def map(self, K):
        t = np.zeros(K.shape)
        c = np.zeros(K.shape)
        for i, h in enumerate(having(K, self.m.n)):
            if h.any():
                y, x = np.nonzero(h)
                t[h] += self.image(i, self.m.uv(i, y, x))
                c += h
        return (t / np.maximum(c, 1)).astype(np.float32)


stat = lambda r: '%.2f / %.2f' % tuple(np.percentile(np.abs(r), [50, 90]) * 1e3)


def heldout(m, J, folds=4, **kw):
    f, r = np.random.default_rng(1).integers(0, folds, len(J)), np.zeros(len(J))
    for k in range(folds):
        t = f == k
        q = Fit(m, J[~t], **kw)
        r[t] = J['j'][t] - q.eqs(J[t]) @ q.p
    return r


if __name__ == '__main__':
    m = Maps(sys.argv[1])
    if sys.argv[2] == 'measure':
        J = measure(m)
        np.savez(W + f'jumps_{sys.argv[1]}.npz', J=J)
        print(len(J), 'pieces;', *[f'{t}: {(J["kind"] == k).sum()}, {stat(J["j"][J["kind"] == k])}, error {np.median(J["e"][J["kind"] == k]) * 1e3:.2f};' for t, k in (('visit 1', 0), ('visit 2', 1), ('between', 9))])
    else:
        J = np.load(W + f'jumps_{sys.argv[1]}.npz')['J']
        for kind in sys.argv[3:]:
            for shared in (True, False):
                r = heldout(m, J, kind=kind, shared=shared)
                print(kind, 'shared' if shared else 'per visit', '| seams 1:', stat(r[J['kind'] == 0]), '| seams 2:', stat(r[J['kind'] == 1]), '| between:', stat(r[J['kind'] == 9]), flush=True)
