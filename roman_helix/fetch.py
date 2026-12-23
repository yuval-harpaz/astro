"""Helix Nebula, square of 5 x 5 tiles: only the parts of the level-3 files that a mosaic needs (tree, data, weight, context), from MAST.
python fetch.py f184 f062 ... -> helix/partial/*_coadd.asdf: right names and offsets, but the other arrays (err, var_*) are holes!"""
import os, re, sys, time, urllib.request
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import pandas as pd
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import roman_news as rn
D = '/media/yuval/PNY/Roman/helix/'
TMP = os.environ.get('HELIX_TMP', '')
PIECE = 8 << 20
pool = ThreadPoolExecutor(8)  # MAST slows long connections down: small pieces, a new connection for each
BOX = -.201, .219, -.179, .231  # tile centers, degrees east and north of NGC 7293


def get(u, a, b):
    """bytes a..b; a connection that hangs (15 s) or crawls (60 s for a piece) is dropped for a new one"""
    for k in range(40):
        t, out = time.time(), []
        try:
            with rn.OPENER.open(urllib.request.Request(u, headers={'Range': f'bytes={a}-{b}'}), timeout=15) as r:
                if r.status != 206:
                    raise IOError('no range support')
                while q := r.read(1 << 18):
                    out.append(q)
                    if time.time() - t > 60:
                        raise IOError('too slow')
            out = b''.join(out)
            if len(out) == b - a + 1:
                return out
        except Exception as e:
            err = e
        time.sleep(min(1 + k, 10))
    raise IOError(f'{u} {a}: {err}')


def fetch(name):
    out = f'{D}partial/{name}_coadd.asdf'
    if os.path.exists(out):
        return name, 0
    if TMP:  # PNY writes slowly: first into memory, with a link in partial/
        link, out = out, f'{TMP}{name}_coadd.asdf'
    u = rn.MAST_FILE + name + '_coadd.asdf'
    with rn._open_range(u, 0, 0) as r:
        size = int(r.headers['Content-Range'].split('/')[-1])
    tail = get(u, size - 65536, size - 1)
    offs = [int(x) for x in re.findall(rb'^- (\d+)', tail[tail.rfind(b'#ASDF BLOCK INDEX'):], re.M)]
    ends = offs[1:] + [size]
    head = get(u, 0, offs[0] - 1)
    got = 0
    with open(out + '.part', 'wb') as f:
        f.truncate(size)
        f.write(head)
        f.seek(size - len(tail))
        f.write(tail)
        for k in 'data', 'weight', 'context':
            i = int(re.search(rb'\n  %s: !core/ndarray-[\d.]+\s*\n    source: (\d+)' % k.encode(), head)[1])
            b = b''.join(pool.map(lambda a: get(u, a, min(a + PIECE, ends[i]) - 1), range(offs[i], ends[i], PIECE)))
            if len(b) != ends[i] - offs[i] or b[:4] != b'\xd3BLK':
                raise IOError(f'{name} {k}: bad block')
            f.seek(offs[i])
            f.write(b)
            got += len(b)
    os.rename(out + '.part', out)
    if TMP:
        os.symlink(out, link)
    return name, got


def tiles():
    """all level-3 tiles of program 1089 near the Helix"""
    d = pd.DataFrame(rn.search_all([{'dataset_category': 'skycell'}, {'program': '1089'}])).drop_duplicates('fileSetName')
    c = d['s_region'].map(rn.center)
    d['dx'], d['dy'] = (c.str[0] - 337.41071) * np.cos(np.radians(20.84)), c.str[1] + 20.83733
    d[(d['dx'].abs() < 1.2) & (d['dy'].abs() < 1.2)].to_csv(D + 'mast_tiles.csv', index=False)


if __name__ == '__main__':
    os.makedirs(D + 'partial', exist_ok=True)
    if not os.path.exists(D + 'mast_tiles.csv'):
        tiles()
    d = pd.read_csv(D + 'mast_tiles.csv')
    d = d[d['dx'].between(*BOX[:2]) & d['dy'].between(*BOX[2:])]
    for filt in sys.argv[1:]:
        names = list(d.loc[d['optical_element'].str.lower() == filt, 'fileSetName'])
        with ThreadPoolExecutor(3) as ex:
            n = [g for _, g in ex.map(fetch, names)]
        rn.log(f'{filt}: {len(n)} tiles, {sum(n) / 1e9:.1f} GB')
