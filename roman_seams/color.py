"""Color image of the gradient-free mosaics, filt05 as in Color Lab: python color.py [filters]
-> antennae/antennae_filt05_blue{50,0,100}.jpg, and with 'check': a gray image and before / subtracted / after for each filter"""
import os, pickle, sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from PIL import Image
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'docs'))
import color_lab as cl
D = '/media/yuval/PNY/Roman/antennae/'


def layer(a, factor=2):
    return np.nan_to_num(cl.level_adjust(cl.log1(a.copy()), factor=factor)).astype(np.float32)


def load(f):
    with open(D + f'roman_{f}_gradient.pkl', 'rb') as o:
        return pickle.load(o)


def color(filts, factor=2, blues=(.5, 0, 1), name='antennae_filt05_blue%d.jpg', crop=np.s_[:, :]):
    filts = sorted(filts)
    ms = [load(f) for f in filts]
    assert len({(m['X'], m['Y'], m['block'], m['data'].shape) for m in ms}) == 1, 'the mosaics are not on one grid'
    full = np.all([np.isfinite(m['data']) for m in ms], 0)
    print('all filters in', full.mean().round(4), 'of the picture')
    L = [layer(np.where(full, m['data'], np.nan), factor) for m in ms]
    for sb in blues:
        cols = cl.colors_by_filt([int(f[1:]) for f in filts], sb)
        rgb = sum(l[..., None] * np.array(c, np.float32) for l, c in zip(L, cols))
        rgb = np.clip(cl.blc_image(rgb / rgb.max()), 0, 1)
        Image.fromarray((rgb[::-1][crop] * 255).round().astype(np.uint8)).save(D + name % (sb * 100), quality=95)
        print(f'Blue % {sb * 100:g}:', {f: tuple(np.round(c, 2).tolist()) for f, c in zip(filts, cols)})


def check(f):
    m = load(f)
    Image.fromarray((layer(m['data'])[::-1] * 255).round().astype(np.uint8)).save(D + f'roman_{f}_gradient_log1_fac2_gray.jpg', quality=95)
    q = np.nanpercentile(m['data'], 30)
    g, r = plt.get_cmap('gray').copy(), plt.get_cmap('RdBu_r').copy()
    F, ax = plt.subplots(1, 3, figsize=(30, 14.4))
    w = np.nanpercentile(np.abs(m['sub'] - np.nanmedian(m['sub'])), 99)
    for k, (a, t) in enumerate(((m['raw'], 'before (as in the files)'), (m['sub'] - np.nanmedian(m['sub']), 'subtracted'), (m['data'], 'after'))):
        s = dict(cmap=r, vmin=-w, vmax=w) if k == 1 else dict(cmap=g, vmin=q - .02, vmax=q + .03)
        h = ax[k].imshow(a, origin='lower', interpolation='antialiased', **s)
        ax[k].axis('off')
        ax[k].set_title(f'{f.upper()} {t}', fontsize=24)
        F.colorbar(h, cax=F.add_axes([.04 + k * .333, .035, .25, .012]), orientation='horizontal').ax.tick_params(labelsize=16)
    F.subplots_adjust(.003, .06, .997, .955, .01)
    F.savefig(D + f'gradient_{f}_before_after.jpg', dpi=110, pil_kwargs={'quality': 92})
    plt.close(F)


if __name__ == '__main__':
    if sys.argv[1] == 'check':
        for f in sys.argv[2:]:
            check(f)
    else:
        color(sys.argv[1:])
