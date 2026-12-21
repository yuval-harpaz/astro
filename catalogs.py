"""Named objects without SIMBAD: OpenNGC (NGC, IC, Messier; docs/openngc.csv) and LEDA (PGC galaxies, from VizieR at Harvard).

Used by hst_bot.py and roman_news.py when the SIMBAD servers are down; color_lab_worker.js does the same in JS.
    python catalogs.py    rewrites docs/openngc.csv from the OpenNGC copy of the GAVO data center (Heidelberg)
OpenNGC is by Mattia Verga, license CC-BY-SA-4.0: https://github.com/mattiaverga/OpenNGC
"""
import io
import os
import re

import numpy as np
import pandas as pd
import requests

OPENNGC = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'docs', 'openngc.csv')
GAVO = 'https://dc.g-vo.org/tap/sync'
VIZIER = 'https://vizier.cfa.harvard.edu/viz-bin/asu-tsv'
# OpenNGC types -> SIMBAD object type codes
OTYPES = {'G': 'G', 'GPair': 'PaG', 'GTrpl': 'GrG', 'GGroup': 'GrG', 'GCl': 'GlC', 'OCl': 'OpC', 'Cl+N': 'OpC', '*Ass': 'As*', 'PN': 'PN',
          'SNR': 'SNR', 'HII': 'HII', 'RfN': 'RNe', 'EmN': 'HII', 'Neb': 'GNe', 'Nova': 'No*', '*': '*', '**': '**', 'Other': '?'}
# alternate names in LEDA that make a better label than the LEDA number
LEDA_NAMES = [r'(NGC)(\d+[A-Z]?)', r'(IC)(\d+[A-Z]?)', r'(UGC)(\d+[A-Z]?)', r'(ESO)(\d+-\d+[A-Z]?)']


def _pretty(name):
    """'NGC0628' -> 'NGC 628', 'IC0080 NED01' -> 'IC 80'"""
    m = re.match(r'(NGC|IC)0*(\d+)\s*([A-Z]*)', name.split(' NED')[0])
    return f'{m.group(1)} {m.group(2)}{m.group(3)}' if m else name


def build():
    q = 'SELECT name, obj_type, raj2000, dej2000, maj_ax_deg, messier_nr, other_ngc, ic_cross FROM openngc.data'
    r = requests.get(GAVO, params={'REQUEST': 'doQuery', 'LANG': 'ADQL', 'FORMAT': 'csv', 'MAXREC': 20000, 'QUERY': q}, timeout=120)
    r.raise_for_status()
    df = pd.read_csv(io.StringIO(r.text), dtype=str, keep_default_na=False)
    if len(df) < 13000:
        raise RuntimeError(f'only {len(df)} OpenNGC rows')
    df['label'] = df['name'].map(_pretty)
    ids = {n: [n] for n in df['label']}
    for _, d in df[df['obj_type'] == 'Dup'].iterrows():  # a second NGC / IC number of the same object
        for cat, num in (('NGC', d['other_ngc']), ('IC', d['ic_cross'])):
            main = _pretty(cat + num) if num else None
            if main in ids:
                ids[main].append(d['label'])
    df = df[~df['obj_type'].isin(['Dup', 'NonEx']) & (df['raj2000'] != '')].drop_duplicates('label')
    messier = df['messier_nr'].str.lstrip('0')
    out = pd.DataFrame({'label': np.where(messier != '', 'M ' + messier, df['label']), 'otype': df['obj_type'].map(OTYPES).fillna('?'),
                        'ra': df['raj2000'].astype(float).round(5), 'dec': df['dej2000'].astype(float).round(5),
                        'size': (pd.to_numeric(df['maj_ax_deg']) * 60).round(2),  # major axis, arcmin
                        'ids': [';'.join(ids[n]) for n in df['label']]})
    out.to_csv(OPENNGC, index=False)
    return out


def _within(df, ra, dec, rad):
    d2r = np.pi / 180
    c = np.sin(df['dec'] * d2r) * np.sin(dec * d2r) + np.cos(df['dec'] * d2r) * np.cos(dec * d2r) * np.cos((df['ra'] - ra) * d2r)
    return df[np.degrees(np.arccos(np.clip(c, -1, 1))) <= rad]


def openngc(ra=None, dec=None, rad=None):
    """DataFrame label, otype, ra, dec, size, ids (list of names); all of it, or within rad degrees of a position."""
    df = pd.read_csv(OPENNGC, keep_default_na=False)
    if ra is not None:
        df = _within(df, ra, dec, rad)
    df = df.assign(ids=[list(dict.fromkeys([a, *b.split(';')])) for a, b in zip(df['label'], df['ids'])])
    return df.reset_index(drop=True)


def leda(ra, dec, rad):
    """LEDA galaxies within rad degrees: same columns as openngc. Raises when VizieR does not answer."""
    r = requests.get(VIZIER, timeout=(15, 60), params={
        '-source': 'VII/237/pgc', '-c': f'{ra:.6f} {dec:+.6f}', '-c.r': f'{rad * 60:.4f}', '-c.u': 'arcmin', '-out.max': 5000,
        '-oc.form': 'dec', '-out': 'PGC,_RAJ2000,_DEJ2000,logD25,ANames'})
    r.raise_for_status()
    if '#INFO' not in r.text:
        raise RuntimeError('VizieR: unexpected answer')
    rows = []
    for line in r.text.splitlines():
        p = line.split('\t')
        if line.startswith('#') or len(p) < 5 or not p[0].strip().isdigit():
            continue
        names = [f'{m.group(1)} {m.group(2)}' for rx in LEDA_NAMES for a in re.split(r'\s{2,}', p[4].strip())
                 for m in [re.fullmatch(rx, a)] if m]
        num = p[0].strip()
        rows.append({'label': names[0] if names else f'LEDA {num}', 'otype': 'G', 'ra': float(p[1]), 'dec': float(p[2]),
                     'size': round(0.1 * 10 ** float(p[3]), 2) if p[3].strip() else np.nan, 'ids': [*names, f'LEDA {num}', f'PGC {num}']})
    return pd.DataFrame(rows, columns=['label', 'otype', 'ra', 'dec', 'size', 'ids'])


def nearby(ra, dec, rad):
    """OpenNGC objects, then the LEDA galaxies that are not among them. When LEDA does not answer: OpenNGC alone if it has
    something there, else an error (an empty list would mean that nothing is there)."""
    ngc = openngc(ra, dec, rad)
    try:
        gal = leda(ra, dec, rad)
    except Exception as e:
        if not len(ngc):
            raise RuntimeError(f'LEDA unavailable: {e}')
        print(f'LEDA failed: {e}')
        return ngc
    row_of = {n: k for k, ids in enumerate(ngc['ids']) for n in ids}
    new = []
    for k, ids in enumerate(gal['ids']):
        hit = [row_of[n] for n in ids if n in row_of]
        if hit:  # the same galaxy: keep its LEDA and other names
            ngc.at[hit[0], 'ids'] = list(dict.fromkeys(ngc.at[hit[0], 'ids'] + ids))
        else:
            new.append(k)
    return pd.concat([ngc, gal.iloc[new]], ignore_index=True) if new else ngc


def mast_position(name):
    """(canonical name, ra, dec) of a name from MAST's resolver, or None when it is unknown."""
    r = requests.get('https://mastresolver.stsci.edu/Santa-war/query', params={'name': name, 'outputFormat': 'json'}, timeout=60)
    r.raise_for_status()
    o = (r.json().get('resolvedCoordinate') or [None])[0]
    return (' '.join(str(o.get('canonicalName') or name).split()), float(o['ra']), float(o['decl'])) if o else None


if __name__ == '__main__':
    print(f'{len(build())} objects -> {OPENNGC}')
