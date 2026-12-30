"""Named objects without SIMBAD: OpenNGC (NGC, IC, Messier; docs/openngc.csv) and LEDA (PGC galaxies, from VizieR at Harvard).

Used by hst_bot.py and roman_news.py when the SIMBAD servers are down; color_lab_worker.js does the same in JS.
    python catalogs.py    rewrites docs/openngc.csv from the OpenNGC copy of the GAVO data center (Heidelberg), and
                          docs/nicknames.csv (LEDA 63932 -> Cygnus A) from Wikidata: titles of English Wikipedia articles
OpenNGC is by Mattia Verga, license CC-BY-SA-4.0: https://github.com/mattiaverga/OpenNGC
"""
import io
import os
import re
import time
import unicodedata

import numpy as np
import pandas as pd
import requests

OPENNGC = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'docs', 'openngc.csv')
NICKNAMES = os.path.join(os.path.dirname(OPENNGC), 'nicknames.csv')
WIKIDATA = 'https://query.wikidata.org/sparql'
GAVO = 'https://dc.g-vo.org/tap/sync'
VIZIER = 'https://vizier.cfa.harvard.edu/viz-bin/asu-tsv'
# OpenNGC types -> SIMBAD object type codes
OTYPES = {'G': 'G', 'GPair': 'PaG', 'GTrpl': 'GrG', 'GGroup': 'GrG', 'GCl': 'GlC', 'OCl': 'OpC', 'Cl+N': 'OpC', '*Ass': 'As*', 'PN': 'PN',
          'SNR': 'SNR', 'HII': 'HII', 'RfN': 'RNe', 'EmN': 'HII', 'Neb': 'GNe', 'Nova': 'No*', '*': '*', '**': '**', 'Other': '?'}
# Messier objects with no NGC or IC number (the other two, M 24 and M 25, have IC numbers)
MESSIER_ONLY = [['M 45', 'OpC', 56.60083, 24.11389, 120.0, 'M 45'], ['M 40', '**', 185.55221, 58.08294, 0.83, 'M 40']]
SAME_ARCSEC = 6  # an NGC / IC galaxy without a LEDA entry of its name is the LEDA galaxy this close to it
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
    out = pd.concat([out, pd.DataFrame(MESSIER_ONLY, columns=out.columns)], ignore_index=True)
    out.to_csv(OPENNGC, index=False)
    return out


# famous galaxies whose Wikidata entry has no LEDA number
MORE_NICKNAMES = {'NGC 2070': 'Tarantula Nebula', 'NGC 4038': 'Antennae Galaxies',
                  'LEDA 54559': "Hoag's Object", 'LEDA 29653': 'Sextans A', 'LEDA 27182': 'I Zwicky 18'}
CATALOG_TITLE = re.compile(r'(NGC|IC|Messier|M|UGC|UGCA|ESO|PGC|LEDA|MCG|CGCG)[ -]*[\d+-]')


def _nickname(title):
    """Article title -> name for a label (plain ASCII, for OpenCV), None for catalog numbers and titles that need their
    parentheses: 'Leo I (dwarf galaxy)' -> 'Leo I', 'Ring Nebula (NGC 6822)' -> None"""
    m = re.fullmatch(r'(.*?)(?: \((.*)\))?', title)
    if CATALOG_TITLE.match(title) or re.search(r'\d', m.group(2) or ''):
        return None
    name = re.sub('[\u2010-\u2015\u2212]', '-', m.group(1)).replace('\u2019', "'")
    return unicodedata.normalize('NFKD', name).encode('ascii', 'ignore').decode().strip() or None


def build_nicknames():
    """id, name: LEDA numbers with any name, NGC / IC numbers only with names without digits (Iris Nebula, not 3C 75)."""
    names = {}
    for qid, cat in (('Q1479861', 'LEDA'), ('Q14534', 'NGC'), ('Q741672', 'IC')):  # PGC, NGC, IC
        q = f'''SELECT DISTINCT ?code ?title WHERE {{ ?st pq:P972 wd:{qid} ; ps:P528 ?code . ?item p:P528 ?st .
                ?art schema:about ?item ; schema:isPartOf <https://en.wikipedia.org/> ; schema:name ?title . }}'''
        r = requests.get(WIKIDATA, params={'query': q}, timeout=90,
                         headers={'Accept': 'text/csv', 'User-Agent': 'galaxy-nicknames/1.0'})
        r.raise_for_status()
        df = pd.read_csv(io.StringIO(r.content.decode('utf-8')), dtype=str, keep_default_na=False)
        print(f'{cat}: {len(df)} articles')
        for code, title in sorted(zip(df['code'], df['title'])):
            m = re.fullmatch(r'(?:[A-Z]+ ?)?0*(\d+)', code.strip())
            name = _nickname(title)
            if not m or not name or (cat != 'LEDA' and re.search(r'\d', name)):
                continue
            key = f'{cat} {m.group(1)}'
            if key not in names or len(name) < len(names[key]):
                names[key] = name
        time.sleep(2)
    if len(names) < 100:
        raise RuntimeError(f'only {len(names)} nicknames')
    names = {**MORE_NICKNAMES, **names}
    pd.DataFrame(sorted(names.items()), columns=['id', 'name']).to_csv(NICKNAMES, index=False)
    return names


_names = None


def nickname(ids):
    """The Wikipedia name of an object from its catalog names, or ''."""
    global _names
    if _names is None:
        df = pd.read_csv(NICKNAMES, dtype=str, keep_default_na=False)
        _names = dict(zip(df['id'], df['name']))
    return next((_names[i] for i in ids if i in _names), '')


def short_label(label, ids):
    """The Messier, NGC or IC number if there is one, else the nickname, else the label as it is."""
    return label if re.match(r'(M|NGC|IC) \d', label) else nickname(ids) or label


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


def size_in(wikitext):
    """Apparent size (arcmin, the larger one) in the infobox of a Wikipedia article (size_v = ...), None when there is none."""
    m = re.search(r'^\s*\|\s*size_v\s*=(.*)$', wikitext, re.M)
    if not m:
        return None
    s = re.sub(r'<ref.*|<!--.*?-->|\{\{(?:r|sfn|efn)\|.*', '', m.group(1), flags=re.I)
    unit = next((f for rx, f in ((r'arcsec|″|\'\'|"|\{\{(?:pprime|dprime)|\bul?=\"', 1 / 60), (r"arcmin|′|'|\{\{prime", 1),
                                 (r'°|\bdeg|\{\{deg', 60)) if re.search(rx, s, re.I)), None)
    n = [float(x) for x in re.findall(r'\d+(?:\.\d+)?', s)]
    return max(n[:2]) * unit if n and unit and max(n[:2]) > 0 else None


def wikipedia_size(name):
    """Apparent size of an object from its English Wikipedia article, None when it has no article or no size."""
    try:
        r = requests.get('https://en.wikipedia.org/w/api.php', timeout=(10, 30), headers={'User-Agent': 'Mozilla/5.0'}, params={
            'action': 'query', 'format': 'json', 'formatversion': 2, 'redirects': 1, 'prop': 'revisions', 'rvprop': 'content',
            'rvslots': 'main', 'titles': name})
        r.raise_for_status()
        q = r.json()['query']
        if any('tofragment' in x for x in q.get('redirects', [])) or q['pages'][0].get('missing'):  # a line in a list
            return None
        return size_in(q['pages'][0]['revisions'][0]['slots']['main']['content'])
    except (requests.RequestException, KeyError, ValueError):
        return None


def leda(ra, dec, rad, check=True):
    """LEDA galaxies within rad degrees: same columns as openngc. Raises when VizieR does not answer."""
    r = requests.get(VIZIER, timeout=(15, 60), params={
        '-source': 'VII/237/pgc', '-c': f'{ra:.6f} {dec:+.6f}', '-c.r': f'{rad * 60:.4f}', '-c.u': 'arcmin', '-out.max': 5000,
        '-oc.form': 'dec', '-out': 'PGC,_RAJ2000,_DEJ2000,logD25,ANames'})
    r.raise_for_status()
    if '#INFO' not in r.text or 'QUERY_STATUS=ERROR' in r.text:  # its database can be down: not the same as no galaxies
        raise RuntimeError('VizieR: unexpected answer or error')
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
    if check and not rows and not len(leda(187.70593, 12.39112, 0.02, check=False)):  # not even M 87: the server is broken, without saying so
        raise RuntimeError('VizieR: empty answers')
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
    same = {}  # LEDA row -> OpenNGC row, by name
    for k, ids in enumerate(gal['ids']):
        hit = [row_of[n] for n in ids if n in row_of]
        if hit:
            same[k] = hit[0]
    # then by position (LEDA lacks the NGC / IC name of about a quarter of them), nearest first, each used once
    pairs, taken = [], set(same.values())
    for j in ngc.index[ngc['otype'] == 'G']:
        if j not in taken and len(gal):
            d = 3600 * np.hypot(((gal['ra'] - ngc['ra'][j] + 180) % 360 - 180) * np.cos(np.radians(ngc['dec'][j])), gal['dec'] - ngc['dec'][j])
            pairs += [(d[k], k, j) for k in gal.index[d < SAME_ARCSEC] if k not in same]
    for _, k, j in sorted(pairs):
        if k not in same and j not in taken:
            same[k] = j
            taken.add(j)
    for k, j in same.items():  # the same galaxy: keep its LEDA and other names
        ngc.at[j, 'ids'] = list(dict.fromkeys(ngc.at[j, 'ids'] + gal['ids'][k]))
    new = [k for k in gal.index if k not in same]
    return pd.concat([ngc, gal.iloc[new]], ignore_index=True) if new else ngc


def mast_position(name):
    """(canonical name, ra, dec) of a name from MAST's resolver, or None when it is unknown."""
    r = requests.get('https://mastresolver.stsci.edu/Santa-war/query', params={'name': name, 'outputFormat': 'json'}, timeout=60)
    r.raise_for_status()
    o = (r.json().get('resolvedCoordinate') or [None])[0]
    return (' '.join(str(o.get('canonicalName') or name).split()), float(o['ra']), float(o['decl'])) if o else None


if __name__ == '__main__':
    print(f'{len(build())} objects -> {OPENNGC}')
    print(f'{len(build_nicknames())} names -> {NICKNAMES}')
