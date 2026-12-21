// Web worker for color_lab.html: downloads only the SCI extension of JWST i2d FITS files from the
// public STScI S3 mirror (CORS enabled, Range requests), block-averages it in JS, and hands the small
// array to Python (Pyodide, color_lab.py) for hole filling, reprojection and color composition.
importScripts('https://cdn.jsdelivr.net/pyodide/v0.27.7/full/pyodide.js');

const S3 = 'https://stpubdata.s3.amazonaws.com/jwst/public/';
const BLOCK = 2880;
// CDS main site down since Nov 2026 (cybersecurity incident); in Dec 2026 IDIA (South Africa) and Harvard time out too
const SIMBAD_HOSTS = ['simbad.idia.ac.za', 'simbad.cfa.harvard.edu', 'simbad.harvard.edu', 'simbad.cds.unistra.fr'];
const SIMBAD_MAX = 5000;
const OPENNGC = 'openngc.csv', NICKNAMES = 'nicknames.csv';  // written by catalogs.py
const SAME_ARCSEC = 6;  // as in catalogs.py
const LEDA = 'https://vizier.cfa.harvard.edu/viz-bin/asu-tsv';  // VII/237 (PGC / HyperLEDA galaxies) at VizieR Harvard
let simbadDownUntil = 0, ngcTable = null, nickTable = null;
let py = null;
let cacheKey = null;  // settings that require re-reading layers from scratch
let t0 = performance.now();  // clock shared with color_lab.step(), reset per compose

function post(type, payload) { self.postMessage({ type, ...payload }); }
function log(msg) { post('log', { msg }); }
function step(msg) { log(`[${((performance.now() - t0) / 1000).toFixed(1).padStart(6)}s] ${msg}`); }

// ---------- objects for the labels: [{id, otype, ra, dec, nbref, ids}] ----------
// Most referenced first: in dense fields (deep surveys hold thousands of catalogued galaxies) the known objects survive
// both the TOP cut here and the page's display limit. All servers are asked at once.
async function simbadObjects(ra, dec, rad) {
  if (Date.now() < simbadDownUntil) throw new Error('SIMBAD is down');
  const adql = `SELECT TOP ${SIMBAD_MAX} main_id, ra, dec, otype, nbref FROM basic ` +
    `WHERE CONTAINS(POINT('ICRS', ra, dec), CIRCLE('ICRS', ${ra}, ${dec}, ${rad})) = 1 AND ra IS NOT NULL ORDER BY nbref DESC`;
  const stop = new AbortController(), timer = setTimeout(() => stop.abort(), 20000);
  try {
    const json = await Promise.any(SIMBAD_HOSTS.map(async (host) => {
      const url = `https://${host}/simbad/sim-tap/sync?` + new URLSearchParams({ request: 'doQuery', lang: 'adql', format: 'json', query: adql });
      const r = await fetch(url, { signal: stop.signal });
      if (!r.ok) throw new Error(`HTTP ${r.status}`);
      return r.json();
    }));
    return json.data.map(r => ({ id: String(r[0]).trim(), ra: r[1], dec: r[2], otype: String(r[3] || '').trim(), nbref: +r[4] || 0 }));
  } catch (e) {
    simbadDownUntil = Date.now() + 5 * 60000;  // do not wait for dead servers on every image
    throw new Error('SIMBAD: no server answers');
  } finally { clearTimeout(timer); stop.abort(); }
}
function sepDeg(ra1, dec1, ra2, dec2) {
  const d = Math.PI / 180;
  return Math.acos(Math.min(1, Math.max(-1, Math.sin(dec1 * d) * Math.sin(dec2 * d) + Math.cos(dec1 * d) * Math.cos(dec2 * d) * Math.cos((ra1 - ra2) * d)))) / d;
}
async function ngcObjects(ra, dec, rad) {
  if (!ngcTable) {
    const r = await fetch(OPENNGC);
    if (!r.ok) throw new Error(`${OPENNGC}: HTTP ${r.status}`);
    ngcTable = (await r.text()).trim().split(/\r?\n/).slice(1).map(l => {
      const [id, otype, a, d, size, ids] = l.split(',');
      return { id, otype, ra: +a, dec: +d, nbref: 1e6 + (+size || 0), ids: [...new Set([id, ...ids.split(';')])] };
    });
  }
  return ngcTable.filter(o => Math.abs(o.dec - dec) <= rad && sepDeg(ra, dec, o.ra, o.dec) <= rad).map(o => ({ ...o, ids: [...o.ids] }));
}
async function nicknames() {  // {'LEDA 63932': 'Cygnus A'}: titles of Wikipedia articles
  if (!nickTable) {
    const r = await fetch(NICKNAMES);
    if (!r.ok) throw new Error(`${NICKNAMES}: HTTP ${r.status}`);
    nickTable = new Map((await r.text()).trim().split(/\r?\n/).slice(1).map(l => [l.slice(0, l.indexOf(',')), l.slice(l.indexOf(',') + 1).replace(/^"|"$/g, '')]));
  }
  return nickTable;
}
// LEDA galaxies into the OpenNGC list (one object for both): by name, then by position, nearest first, each used once
// (LEDA lacks the NGC / IC name of about a quarter of them). Like nearby() in catalogs.py
function mergeLeda(ngc, leda) {
  const known = new Map(ngc.flatMap(o => o.ids.map(n => [n, o]))), same = new Map();
  for (const g of leda) { const o = g.ids.map(n => known.get(n)).find(Boolean); if (o) same.set(g, o); }
  const taken = new Set(same.values()), pairs = [];
  for (const o of ngc) if (o.otype === 'G' && !taken.has(o))
    for (const g of leda) if (!same.has(g) && Math.abs(g.dec - o.dec) * 3600 < SAME_ARCSEC) {
      const d = 3600 * Math.hypot(((g.ra - o.ra + 540) % 360 - 180) * Math.cos(o.dec * Math.PI / 180), g.dec - o.dec);
      if (d < SAME_ARCSEC) pairs.push([d, g, o]);
    }
  for (const [, g, o] of pairs.sort((a, b) => a[0] - b[0])) if (!same.has(g) && !taken.has(o)) { same.set(g, o); taken.add(o); }
  for (const [g, o] of same) o.ids.push(...g.ids);
  return [...ngc, ...leda.filter(g => !same.has(g))];
}
// The label: M / NGC / IC number with the common name, "NGC 5128 (Centaurus A)"; else the name, "Cygnus A"; else the
// catalog number. With ledaFirst every galaxy of LEDA shows its LEDA number, the rest in parentheses.
function labelOf(o, nick, ledaFirst) {
  const name = o.ids.map(n => nick.get(n)).find(Boolean) || '', main = /^(M|NGC|IC) \d/.test(o.id), leda = o.ids.find(n => n.startsWith('LEDA '));
  if (name) o.ids.push(name);  // the filter finds it by name too
  if (ledaFirst && leda) { const other = main ? o.id : name || (o.id === leda ? '' : o.id); return other ? `${leda} (${other})` : leda; }
  return main ? (name && !/\d/.test(name) ? `${o.id} (${name})` : o.id) : name || o.id;
}
async function ledaObjects(ra, dec, rad) {  // like leda() in catalogs.py
  const r = await fetch(`${LEDA}?` + new URLSearchParams({ '-source': 'VII/237/pgc', '-c': `${ra.toFixed(6)} ${dec < 0 ? '' : '+'}${dec.toFixed(6)}`,
    '-c.r': (rad * 60).toFixed(4), '-c.u': 'arcmin', '-out.max': SIMBAD_MAX, '-oc.form': 'dec', '-out': 'PGC,_RAJ2000,_DEJ2000,logD25,ANames' }),
    { signal: AbortSignal.timeout(20000) });
  if (!r.ok) throw new Error(`HTTP ${r.status}`);
  const text = await r.text(), out = [];
  if (!text.includes('#INFO')) throw new Error('unexpected answer');
  for (const line of text.split('\n')) {
    const p = line.split('\t');
    if (line[0] === '#' || p.length < 5 || !/^\s*\d+\s*$/.test(p[0])) continue;
    const alt = p[4].trim().split(/\s{2,}/), num = p[0].trim(), names = [];
    for (const rx of [/^(NGC)(\d+[A-Z]?)$/, /^(IC)(\d+[A-Z]?)$/, /^(UGC)(\d+[A-Z]?)$/, /^(ESO)(\d+-\d+[A-Z]?)$/])
      for (const a of alt) { const m = a.match(rx); if (m) names.push(`${m[1]} ${m[2]}`); }
    out.push({ id: names[0] || `LEDA ${num}`, otype: 'G', ra: +p[1], dec: +p[2], nbref: p[3].trim() ? 10 ** +p[3] : 0, ids: [...names, `LEDA ${num}`, `PGC ${num}`] });
  }
  return out;
}

function memInfo() {
  let heap = null;
  try { heap = py._module.HEAP8.length; } catch (e) { }
  return { heapMB: heap ? Math.round(heap / 1048576) : null };
}

function s3url(fname) {
  if (!fname.startsWith('jw')) {  // HST pipeline product, e.g. jfq8jq010_drc.fits
    const obs = fname.split('_')[0];
    return `https://stpubdata.s3.amazonaws.com/hst/public/${obs.slice(0, 4)}/${obs}/${fname}`;
  }
  const m = fname.match(/^(jw\d{5})-([oc]\d+)_/);
  if (!m) throw new Error('cannot derive S3 path for ' + fname);
  return `${S3}${m[1]}/L3/t/${m[2]}/${fname}`;
}

async function getRange(url, start, end) {  // inclusive end
  const r = await fetch(url, { headers: { Range: `bytes=${start}-${end}` } });
  if (r.status === 404 || r.status === 403) throw new Error('not on S3 (yet?): ' + url.split('/').pop());
  if (r.status !== 206) throw new Error(`HTTP ${r.status} for ${url}`);
  return new Uint8Array(await r.arrayBuffer());
}

// Read one FITS header starting at byte `offset`. Returns {cards, text, dataStart, dataSize}.
async function readHeader(url, offset) {
  let text = '';
  let pos = offset;
  const chunk = BLOCK * 16;
  while (true) {
    const bytes = await getRange(url, pos, pos + chunk - 1);
    const t = new TextDecoder('ascii').decode(bytes);
    for (let i = 0; i + 80 <= t.length; i += 80) {
      const card = t.slice(i, i + 80);
      text += card;
      if (card.slice(0, 8).trim() === 'END') {
        const hdrLen = Math.ceil(text.length / BLOCK) * BLOCK;
        const cards = {};
        for (let j = 0; j < text.length; j += 80) {
          const c = text.slice(j, j + 80);
          if (c.slice(8, 10) === '= ') {
            let v = c.slice(10).split('/')[0].trim();
            if (v.startsWith("'")) v = c.slice(10).match(/'(.*?)'/)?.[1]?.trim() ?? v;
            cards[c.slice(0, 8).trim()] = v;
          }
        }
        const naxis = parseInt(cards.NAXIS || '0');
        let n = naxis > 0 ? 1 : 0;
        for (let a = 1; a <= naxis; a++) n *= parseInt(cards['NAXIS' + a]);
        const dataSize = n * Math.abs(parseInt(cards.BITPIX)) / 8;
        return { cards, text, dataStart: offset + hdrLen, dataSize };
      }
    }
    pos += bytes.length;
    if (bytes.length < chunk) throw new Error('END card not found');
  }
}

const MAMA = ['SBC', 'FUV-MAMA', 'NUV-MAMA'];  // photon-counting HST detectors, same as color_lab.MAMA
const LOW_WEIGHT = 0.5;  // same as color_lab.LOW_WEIGHT
let FILTERS = {};  // fname -> [filter label, wavelength nm], from the page (HST names carry no filter)
const shortName = (f) => { if (FILTERS[f]) return FILTERS[f][0]; const m = [...f.matchAll(/[-_](f\d{3,4}[a-z]*\d?)/gi)]; return m.length ? m[m.length - 1][1].toLowerCase() : f; };

// Download SCI and block-average (nan-mean) by an integer factor so the image is <= maxMP megapixels.
// cosmic: remove cosmic-ray hits at full resolution strip by strip (Python color_lab.clean_strip_buf), before the
// block-average, where a hit is still much sharper than a star; skipped when the header says the image needs none.
// Returns the binned data and, when cleaned, the binned hit mask (fraction of removed pixels per block).
async function readSci(fname, maxMP, cosmic) {
  const url = s3url(fname);
  let off = 0, hdr = null, moving = false, detector = '';
  for (let ext = 0; ext < 6; ext++) {
    hdr = await readHeader(url, off);
    if (ext === 0) {
      detector = (hdr.cards.DETECTOR || '').trim();  // moving target (comet, asteroid, planet): HST MTFLAG = T, JWST TARGTYPE = MOVING
      const mt = (hdr.cards.MTFLAG || '').trim().toUpperCase(), tt = (hdr.cards.TARGTYPE || '').trim().toUpperCase();
      moving = mt === 'T' || mt === 'TRUE' || tt === 'MOVING';
    }
    if (ext > 0 && hdr.cards.EXTNAME === 'SCI') break;
    off = hdr.dataStart + Math.ceil(hdr.dataSize / BLOCK) * BLOCK;
    hdr = null;
  }
  if (!hdr) throw new Error('no SCI extension in ' + fname);
  if (hdr.cards.BITPIX !== '-32') throw new Error('expected BITPIX=-32, got ' + hdr.cards.BITPIX);
  const nx = parseInt(hdr.cards.NAXIS1), ny = parseInt(hdr.cards.NAXIS2);
  const f = maxMP ? Math.max(1, Math.ceil(Math.sqrt(nx * ny / (maxMP * 1e6)))) : 1;  // same as color_lab.block_factor
  const ox = Math.ceil(nx / f), oy = Math.ceil(ny / f);
  // HST pixels without data (dead rows, bad columns: weight 0 in the drizzled product) become NaN before the
  // block-average, so they leave no dark lines: exactly 0, or for photon-counting detectors (0 counts is real)
  // weight 0 in the WHT extension that follows SCI (same as color_lab.no_data)
  const hst = !fname.split('/').pop().toLowerCase().startsWith('jw');
  let wht = null;
  if (hst && MAMA.includes(detector.toUpperCase())) {
    const w = await readHeader(url, hdr.dataStart + Math.ceil(hdr.dataSize / BLOCK) * BLOCK);
    if (w.cards.EXTNAME === 'WHT' && w.cards.NAXIS1 === hdr.cards.NAXIS1 && w.cards.NAXIS2 === hdr.cards.NAXIS2 && w.cards.BITPIX === '-32') {
      wht = w.dataStart;
      step(`${shortName(fname)}: ${detector} counts photons, zeros are real: reading the weight map (WHT, ${(w.dataSize / 1048576).toFixed(0)} MB) for missing data`);
    }
  }
  let clean = false;
  if (cosmic) {
    const cl = py.pyimport('color_lab');
    const why = cl.skip_cosmic_text(fname, hdr.text, detector);
    const margin = cl.CR_MARGIN;
    cl.destroy();
    clean = !why ? margin : false;  // rows borrowed from the neighbouring strips
    if (why && why !== 'JWST') step(`${shortName(fname)}: no speck removal (${why})`);
  }
  step(`${shortName(fname)}: downloading SCI ${nx}x${ny} (${(hdr.dataSize / 1048576).toFixed(0)} MB), block-average /${f} → ${ox}x${oy}`);
  const sum = new Float64Array(ox * oy), cnt = new Uint32Array(ox * oy);
  const hit = clean ? new Uint32Array(ox * oy) : null;
  let hits = 0, tClean = 0;
  // strips of whole output rows, ~32 MB each
  const rowsPerStrip = Math.max(f, Math.floor(32 * 1048576 / (nx * 4) / f) * f);
  const tDl = performance.now();
  for (let y0 = 0; y0 < ny; y0 += rowsPerStrip) {
    const y1 = Math.min(ny, y0 + rowsPerStrip);
    const a = clean ? Math.max(0, y0 - clean) : y0, b = clean ? Math.min(ny, y1 + clean) : y1;
    const bytes = await getRange(url, hdr.dataStart + a * nx * 4, hdr.dataStart + b * nx * 4 - 1);
    const dv = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
    const rows = new Float32Array((b - a) * nx);
    for (let i = 0; i < rows.length; i++) rows[i] = dv.getFloat32(i * 4, false);  // FITS is big-endian
    if (wht !== null) {
      const wb = await getRange(url, wht + a * nx * 4, wht + b * nx * 4 - 1);
      const wv = new DataView(wb.buffer, wb.byteOffset, wb.byteLength);
      const w = new Float32Array(rows.length);
      for (let i = 0; i < rows.length; i++) w[i] = wv.getFloat32(i * 4, false);
      // below LOW_WEIGHT x the median weight: mostly 0 counts (dead rows, frame edge), as color_lab.no_data
      const pos = []; for (let i = 0; i < w.length; i += 7) if (w[i] > 0) pos.push(w[i]);
      pos.sort((p, q) => p - q);
      const lim = pos.length ? LOW_WEIGHT * pos[pos.length >> 1] : 0;
      for (let i = 0; i < rows.length; i++) if (!(w[i] > 0 && w[i] >= lim)) rows[i] = NaN;
    } else if (hst) {
      for (let i = 0; i < rows.length; i++) if (rows[i] === 0) rows[i] = NaN;
    }
    let data = rows, mask = null, base = (y0 - a) * nx;  // base: first pixel of row y0 in data
    if (clean) {
      const t = performance.now();
      const cl = py.pyimport('color_lab');
      const res = cl.clean_strip_buf(new Uint8Array(rows.buffer), b - a, nx, y0 - a, b - y1);
      const [cb, mb, n] = res.toJs(); res.destroy(); cl.destroy();
      data = new Float32Array(cb.slice().buffer); mask = mb; hits += n; base = 0;
      tClean += performance.now() - t;
    }
    for (let y = y0; y < y1; y++) {
      const orow = Math.floor(y / f) * ox;
      const r = base + (y - y0) * nx, mr = (y - y0) * nx;
      for (let x = 0; x < nx; x++) {
        const v = data[r + x];
        const o = orow + Math.floor(x / f);
        if (v === v) { sum[o] += v; cnt[o]++; }  // not NaN
        if (mask && mask[mr + x]) hit[o]++;
      }
    }
    post('progress', { fname, frac: y1 / ny });
  }
  const out = new Float32Array(ox * oy);
  for (let i = 0; i < out.length; i++) out[i] = cnt[i] ? sum[i] / cnt[i] : NaN;
  let crmask = null;
  if (clean) {  // fraction of removed pixels per block (the last row / column of blocks may be partial)
    crmask = new Float32Array(ox * oy);
    for (let j = 0; j < oy; j++) {
      const h = Math.min(f, ny - j * f);
      for (let i = 0; i < ox; i++) crmask[j * ox + i] = hit[j * ox + i] / (h * Math.min(f, nx - i * f));
    }
    step(`${shortName(fname)}: removed specks (cosmic rays, hot pixels) at full resolution, ${hits} pixels (${(hits / (nx * ny) * 100).toFixed(2)}%), ${(tClean / 1000).toFixed(1)}s`);
  }
  step(`${shortName(fname)}: downloaded in ${((performance.now() - tDl) / 1000).toFixed(1)}s`);
  return { data: out, ny: oy, nx: ox, header: hdr.text, factor: f, moving, crmask };
}

// Euclid (ESA): a cutout over region [RA, Dec, radius] in degrees, at the band's native pixel size or coarser to stay
// within maxMP (color_lab.euclid_url): from the tiles of ESA's map (DR1), or the CDS map by hips2fits (CORS enabled).
// Float32, NaN outside Euclid's coverage; no block-average needed (factor 1).
const isDss = (f) => /^dss2_/i.test(f.split('/').pop());  // Digitized Sky Survey: same cutouts, 16-bit integers
const isCutout = (f) => /^euclid-/i.test(f.split('/').pop()) || isDss(f);
const euclidArea = {};  // name -> region of the cached layer, to fetch again when the area of the other layers changes
async function readEuclid(fname, maxMP, region, cosmic) {
  if (cosmic && /_nisp-/i.test(fname.split('/').pop())) {
    const L = await euclidClean(fname, maxMP, region);
    if (L) return L;
  }
  const c = await fetchEuclid(fname, region, maxMP);
  return { ...c, factor: 1, moving: false, crmask: null };
}

// Some DSS2 scans of CDS have no valid data in places (0, or -32768): then the band is read from its DSS2 color map
// (8 bit, but complete), red = plane 0, blue = plane 2 (same as color_lab._fetch_dss)
async function fetchEuclid(fname, region, maxMP) {  // -> {data, ny, nx, header}
  const cl = py.pyimport('color_lab');
  const pr = py.toPy(region), pl = cl.euclid_tile_plan(fname, pr, maxMP);
  let plan = null;
  if (pl) { plan = pl.toJs(); pl.destroy(); }
  if (plan) {
    const ht = cl.euclid_header(pr, plan[1]);
    pr.destroy(); cl.destroy();
    return euclidTiles(fname, region, plan, ht);
  }
  const res = cl.euclid_url(fname, pr, maxMP);
  const [url, n] = res.toJs(); res.destroy(); pr.destroy(); cl.destroy();
  if (!isDss(fname)) return fetchCutout(fname, region, url, n, 0);
  const c = await fetchCutout(fname, region, url, n, 0);
  let bad = 0; for (const v of c.data) if (!(v > 0)) bad++;
  if (bad <= DSS_MAX_BAD * c.data.length) return c;
  step(`${shortName(fname)}: this scan is damaged here (${Math.round(100 * bad / c.data.length)}% of it): using the survey's color map instead`);
  return fetchCutout(fname, region, url.replace(/DSS2(%2F|\/)(red|blue)/, 'DSS2$1color'), n, /_blue/i.test(fname) ? 2 : 0);
}
const DSS_MAX_BAD = 0.01;  // same as color_lab.DSS_MAX_BAD

async function fetchCutout(fname, region, url, n, plane) {  // FITS from hips2fits; plane: of a color map
  const what = isDss(fname) ? 'Sky survey cutout' : 'Euclid cutout';
  step(`${shortName(fname)}: ${what} ${n}x${n} (${(region[2] * 120).toFixed(1)}′ wide) from CDS hips2fits, ${(n * n * (isDss(fname) ? 2 : 4) / 1048576).toFixed(0)} MB`);
  const tDl = performance.now();
  const r = await fetch(url);
  if (!r.ok) throw new Error(`${what}: HTTP ${r.status} ${(await r.text().catch(() => '')).slice(0, 200)}`);
  const total = parseInt(r.headers.get('content-length') || '0'), parts = [], reader = r.body.getReader();
  let got = 0;
  for (; ;) {
    const { done, value } = await reader.read();
    if (done) break;
    parts.push(value); got += value.length;
    if (total) post('progress', { fname, frac: got / total });
  }
  const bytes = new Uint8Array(got);
  let o = 0; for (const p of parts) { bytes.set(p, o); o += p.length; }
  const c = fitsF32(bytes, what, plane);
  step(`${shortName(fname)}: downloaded in ${((performance.now() - tDl) / 1000).toFixed(1)}s`);
  if (!isDss(fname)) c.data = euclidRim(c.data, c.ny, c.nx);
  return c;
}

// Roman (NASA): a level-3 tile (ASDF on the public S3 bucket). Byte ranges: the block index at the end, the tree text
// (color_lab.roman_layout / roman_header: where the science image is, the WCS), then only the science image block,
// lz4 chunks of 4 MB unpacked one at a time and block-averaged into the output. 0 = no data -> NaN.
const isRoman = (f) => /^r\d{5}_p_v\d+_\w{6}x\d+y\d+_f\d{3}/i.test(f.split('/').pop());
function lz4Block(src, s, e, dst, d) {  // one LZ4 block (raw format) -> dst from d; returns the new end
  while (s < e) {
    const tok = src[s++]; let lit = tok >> 4;
    if (lit === 15) { let b; do { b = src[s++]; lit += b; } while (b === 255); }
    dst.set(src.subarray(s, s + lit), d); s += lit; d += lit;
    if (s >= e) break;
    const off = src[s] | (src[s + 1] << 8); s += 2;
    let ml = tok & 15;
    if (ml === 15) { let b; do { b = src[s++]; ml += b; } while (b === 255); }
    ml += 4;
    let m = d - off;
    if (off >= ml) { dst.copyWithin(d, m, m + ml); d += ml; } else { for (let i = 0; i < ml; i++) dst[d++] = dst[m++]; }
  }
  return d;
}
async function readRoman(fname, maxMP) {
  const cl = py.pyimport('color_lab');
  const url = cl.roman_url(fname);
  const h = await fetch(url, { method: 'HEAD' });
  if (!h.ok) { cl.destroy(); throw new Error('not on S3 (yet?): ' + url.split('/').pop()); }
  const size = Number(h.headers.get('Content-Length'));
  const tail = await getRange(url, Math.max(0, size - 300000), size - 1);
  const tt = new TextDecoder('latin1').decode(tail), ix = tt.lastIndexOf('#ASDF BLOCK INDEX');
  if (ix < 0) { cl.destroy(); throw new Error('no ASDF block index in ' + fname); }
  const offs = [...tt.slice(ix).matchAll(/^- (\d+)/gm)].map(m => Number(m[1]));
  const tree = new TextDecoder().decode(await getRange(url, 0, offs[0] - 1));
  const lay = cl.roman_layout(tree), [src, ny, nx] = lay.toJs(); lay.destroy();
  const header = cl.roman_header(tree, ny, nx);
  cl.destroy();
  const bh = await getRange(url, offs[src], offs[src] + 63), dvh = new DataView(bh.buffer, bh.byteOffset);
  const hs = dvh.getUint16(4), comp = String.fromCharCode(...bh.slice(10, 14)).replace(/\0/g, '');
  const used = dvh.getUint32(22) * 4294967296 + dvh.getUint32(26), raw = dvh.getUint32(30) * 4294967296 + dvh.getUint32(34);
  if (comp !== 'lz4' && comp !== '') throw new Error(`Roman: compression ${comp} not supported`);
  const f = maxMP ? Math.max(1, Math.ceil(Math.sqrt(nx * ny / (maxMP * 1e6)))) : 1;
  const ox = Math.ceil(nx / f), oy = Math.ceil(ny / f);
  step(`${shortName(fname)}: Roman tile ${nx}x${ny}, downloading the image (${(used / 1048576).toFixed(0)} MB of ${(size / 1048576).toFixed(0)}), block-average /${f} → ${ox}x${oy}`);
  const tDl = performance.now(), a0 = offs[src] + 6 + hs;
  const blk = new Uint8Array(used);
  const PIECE = 16 * 1048576;
  for (let a = 0; a < used; a += PIECE) {  // pieces, for progress
    blk.set(await getRange(url, a0 + a, a0 + Math.min(used, a + PIECE) - 1), a);
    post('progress', { fname, frac: 0.8 * Math.min(used, a + PIECE) / used });
  }
  const sum = new Float64Array(ox * oy), cnt = new Uint32Array(ox * oy);
  const addPixels = (bytes, n, p0) => {  // n float32 values (little endian, as the platform) from pixel index p0
    const v = new Float32Array(bytes.buffer, bytes.byteOffset, n);
    let y = Math.floor(p0 / nx), x = p0 - y * nx;
    for (let i = 0; i < n; i++) {
      const val = v[i];
      // > 0: zero is no data, and the rare negative values (about 1 in 200000) are bad pixels, deep in bright cores too; the sky is > 0
      if (val > 0) { const o = Math.floor(y / f) * ox + Math.floor(x / f); sum[o] += val; cnt[o]++; }
      if (++x === nx) { x = 0; y++; }
    }
  };
  if (comp === '') addPixels(blk, nx * ny, 0);
  else {
    const dv = new DataView(blk.buffer), scratch = new Uint8Array(8 * 1048576);
    let p = 0, pix = 0;
    while (p + 8 <= used && pix < nx * ny) {
      const n = dv.getUint32(p), len = lz4Block(blk, p + 8, p + 4 + n, scratch, 0);
      addPixels(scratch, len >> 2, pix);
      pix += len >> 2; p += 4 + n;
    }
    if (pix !== raw / 4) throw new Error(`Roman: unpacked ${pix} of ${raw / 4} pixels`);
  }
  const out = new Float32Array(ox * oy);
  for (let i = 0; i < out.length; i++) out[i] = cnt[i] ? sum[i] / cnt[i] : NaN;
  post('progress', { fname, frac: 1 });
  step(`${shortName(fname)}: downloaded and unpacked in ${((performance.now() - tDl) / 1000).toFixed(1)}s`);
  return { data: out, ny: oy, nx: ox, header, factor: f, moving: false, crmask: null };
}

// pixels next to missing data are too faint (the maps were resampled with the 0s in): missing too (color_lab.euclid_rim)
function euclidRim(data, ny, nx) {
  const out = data.slice();
  for (let y = 0, i = 0; y < ny; y++) for (let x = 0; x < nx; x++, i++) {
    if (data[i] === data[i]) continue;
    for (let b = Math.max(0, y - 1); b <= Math.min(ny - 1, y + 1); b++) for (let a = Math.max(0, x - 1); a <= Math.min(nx - 1, x + 1); a++) out[b * nx + a] = NaN;
  }
  return out;
}

function fitsF32(bytes, what, plane = 0) {  // first HDU of a FITS file, BITPIX -32 (or DSS2: 16, or 8 with color planes) -> {data, ny, nx, header}
  let text = '', end = -1;
  for (let i = 0; i + 80 <= bytes.length; i += 80) {
    const card = String.fromCharCode(...bytes.subarray(i, i + 80));
    text += card;
    if (card.slice(0, 8).trim() === 'END') { end = i + 80; break; }
  }
  if (end < 0 || !text.startsWith('SIMPLE')) throw new Error(`${what}: not a FITS file`);
  const cards = {};
  for (let i = 0; i < text.length; i += 80) if (text.slice(i + 8, i + 10) === '= ') cards[text.slice(i, i + 8).trim()] = text.slice(i + 10, i + 80).split('/')[0].trim();
  const nx = parseInt(cards.NAXIS1), ny = parseInt(cards.NAXIS2);
  if (cards.BITPIX === '8') {
    const at = Math.ceil(end / BLOCK) * BLOCK + plane * nx * ny;
    if (bytes.length < at + nx * ny) throw new Error(`${what}: incomplete`);
    return { data: Float32Array.from(bytes.subarray(at, at + nx * ny)), ny, nx, header: text };
  }
  const i16 = cards.BITPIX === '16';
  if (!i16 && cards.BITPIX !== '-32') throw new Error(`${what}: expected BITPIX=-32, 16 or 8, got ${cards.BITPIX}`);
  const start = Math.ceil(end / BLOCK) * BLOCK, dv = new DataView(bytes.buffer, bytes.byteOffset + start, nx * ny * (i16 ? 2 : 4));
  const data = new Float32Array(nx * ny);
  if (i16) {
    const scale = parseFloat(cards.BSCALE ?? '1'), zero = parseFloat(cards.BZERO ?? '0');
    for (let i = 0; i < data.length; i++) data[i] = dv.getInt16(i * 2, false) * scale + zero;
    return { data, ny, nx, header: text };
  }
  // Euclid maps hold exactly 0 where no exposure has valid data (color_lab.euclid_missing): NaN, filled with "fill holes"
  for (let i = 0; i < data.length; i++) data[i] = dv.getFloat32(i * 4, false) || NaN;
  return { data, ny, nx, header: text };
}

// ESA's maps tile by tile (HiPS FITS tiles of 512 x 512, CORS enabled), much faster than hips2fits reading them by URL:
// the tiles of order k (color_lab.euclid_tile_plan) under the n x n TAN cutout, resampled bilinearly onto it. Same as
// color_lab.euclid_sample_tiles. A tile array holds the pixel (x, y) of its HEALPix face at [511 - x % 512][y % 512].
const HPX_TILE = 512;
function spreadBits(v) {  // bits of v to the even bits
  v &= 0xffff;
  v = (v | (v << 8)) & 0x00ff00ff; v = (v | (v << 4)) & 0x0f0f0f0f;
  v = (v | (v << 2)) & 0x33333333; v = (v | (v << 1)) & 0x55555555;
  return v;
}
// calls fn(row, col, face, x, y) for every pixel of the cutout (every stride-th row and column, and the last ones),
// (x, y) continuous coordinates in the face at order p
const strided = (n, s) => { const v = []; for (let i = 0; i < n; i += s) v.push(i); if (v[v.length - 1] !== n - 1) v.push(n - 1); return v; };
function forEachFaceXY(region, n, p, fn, stride = 1) {
  const ra0 = region[0] * Math.PI / 180, dec0 = region[1] * Math.PI / 180, d = 2 * region[2] * Math.PI / 180 / n, c = (n - 1) / 2;
  const s0 = Math.sin(dec0), c0 = Math.cos(dec0), ns = 2 ** p, H = Math.PI / 2;
  const cols = strided(n, stride);
  for (const r of strided(n, stride)) {
    const eta = (r - c) * d, den = c0 - eta * s0, num = s0 + eta * c0;
    for (const q of cols) {
      const xi = -(q - c) * d;
      const h = Math.hypot(xi, den), z = num / Math.hypot(num, h), za = Math.abs(z);  // sin(dec)
      let tt = (ra0 + Math.atan2(xi, den)) / H; tt -= 4 * Math.floor(tt / 4);
      let face, x, y;
      if (za <= 2 / 3) {
        const t1 = ns * (0.5 + tt), t2 = ns * z * 0.75, jp = t1 - t2, jm = t1 + t2;
        const ifp = Math.floor(jp / ns), ifm = Math.floor(jm / ns);
        face = ifp === ifm ? (ifp | 4) : (ifp < ifm ? ifp : ifm + 8);
        x = jm - ns * Math.floor(jm / ns); y = ns - (jp - ns * Math.floor(jp / ns));
      } else {
        const ntt = Math.min(3, Math.floor(tt)), tp = tt - ntt, tmp = ns * Math.sqrt(3 * (1 - za));
        const jp = Math.min(tp * tmp, ns), jm = Math.min((1 - tp) * tmp, ns);
        if (z > 0) { face = ntt; x = ns - jm; y = ns - jp; } else { face = ntt + 8; x = jp; y = jm; }
      }
      fn(r, q, face, x, y);
    }
  }
}
async function euclidTiles(fname, region, [base, n, k], header) {
  const p = k + 9, ns = 2 ** p, top = ns - 1, t0 = performance.now();
  const tileOf = (face, i, j) => face * 4 ** k + spreadBits(i >> 9) + 2 * spreadBits(j >> 9);
  // tiles under a grid of every 8th pixel, and as far around each point as the next point (a tile is >= 256 pixels)
  const S = 8, m = Math.ceil(S * 2 * region[2] * 3600 / n / (211076.05 / ns)) + 2, need = new Set();
  forEachFaceXY(region, n, p, (r, q, face, x, y) => {
    const i0 = Math.floor(x), j0 = Math.floor(y);
    for (const a of [-m, 0, m]) for (const b of [-m, 0, m]) need.add(tileOf(face, Math.min(top, Math.max(0, i0 + a)), Math.min(top, Math.max(0, j0 + b))));
  }, S);
  const list = [...need].sort((a, b) => a - b);
  step(`${shortName(fname)}: Euclid cutout ${n}x${n} (${(region[2] * 120).toFixed(1)}′ wide) from ${list.length} tiles of ESA's map, ${list.length} MB`);
  const tiles = new Map();
  let done = 0, total = list.length;
  const getTile = async (t) => {
    const r = await fetch(`${base}Norder${k}/Dir${Math.floor(t / 10000) * 10000}/Npix${t}.fits`);
    if (r.status === 404) tiles.set(t, null);
    else if (!r.ok) throw new Error(`Euclid tile ${t}: HTTP ${r.status}`);
    else {
      const c = fitsF32(new Uint8Array(await r.arrayBuffer()), `Euclid tile ${t}`);
      if (c.nx !== HPX_TILE || c.ny !== HPX_TILE) throw new Error(`Euclid tile ${t}: ${c.nx}x${c.ny}`);
      tiles.set(t, c.data);
    }
    post('progress', { fname, frac: ++done / total });
  };
  await pool(list, 8, getTile);
  let tDl = performance.now();
  const data = new Float32Array(n * n), missed = new Set();
  let lt = -1, la = null;
  const val = (face, i, j) => {
    i = Math.min(top, Math.max(0, i)); j = Math.min(top, Math.max(0, j));
    const t = tileOf(face, i, j);
    if (t !== lt) { lt = t; la = tiles.get(t); if (la === undefined) { missed.add(t); la = null; } }
    return la ? la[(HPX_TILE - 1 - (i & 511)) * HPX_TILE + (j & 511)] : NaN;
  };
  const sample = () => forEachFaceXY(region, n, p, (r, q, face, x, y) => {
    const u = x - 0.5, v = y - 0.5, i0 = Math.floor(u), j0 = Math.floor(v), wu = u - i0, wv = v - j0;
    let acc = 0, ws = 0, a, w;
    a = val(face, i0, j0); w = (1 - wu) * (1 - wv); if (a === a) { acc += a * w; ws += w; }
    a = val(face, i0 + 1, j0); w = wu * (1 - wv); if (a === a) { acc += a * w; ws += w; }
    a = val(face, i0, j0 + 1); w = (1 - wu) * wv; if (a === a) { acc += a * w; ws += w; }
    a = val(face, i0 + 1, j0 + 1); w = wu * wv; if (a === a) { acc += a * w; ws += w; }
    data[r * n + q] = ws > 0.25 ? acc / ws : NaN;
  });
  sample();
  if (missed.size) {  // tiles the grid did not reach (corners near the edges of a HEALPix face): fetch, sample again
    total += missed.size;
    const more = [...missed];
    await pool(more, 8, getTile);
    missed.clear(); lt = -1;
    tDl = performance.now();
    sample();
    step(`${shortName(fname)}: ${more.length} more tiles`);
  }
  step(`${shortName(fname)}: downloaded in ${((tDl - t0) / 1000).toFixed(1)}s, resampled in ${((performance.now() - tDl) / 1000).toFixed(1)}s`);
  return { data: euclidRim(data, n, n), ny: n, nx: n, header };
}

// Specks of the Euclid NISP maps (hits, hot pixels, short streaks left in the stacks) are seen in one band only, while
// stars show in all: the Y, J and H cutouts of the release are read at native resolution and cleaned together, strip
// by strip (color_lab.euclid_clean_strip_buf), then block-averaged to maxMP. The set is kept for the other bands.
let euclidSet = { key: null, promise: null };  // one set at a time; the promise is shared by the bands asking for it
const EUCLID_STRIP = 256, EUCLID_MARGIN = 8;
async function euclidClean(fname, maxMP, region) {
  const key = JSON.stringify([fname.split('/').pop().split('_')[0], region, maxMP]);
  if (euclidSet.key !== key) euclidSet = { key, promise: euclidCleanSet(fname, maxMP, region).catch(e => { step(`Euclid specks: ${e.message}`); return {}; }) };
  return (await euclidSet.promise)[fname] || null;
}
async function euclidCleanSet(fname, maxMP, region) {
  const names = [], bands = [];
  const get = (b) => {
    const n = fname.replace(/_nisp-[yjh]/i, `_NISP-${b}`);
    return fetchEuclid(n, region, cmp).then(c => [n, c]).catch(e => { step(`${shortName(n)}: not read (${e.message})`); return null; });
  };
  const cl0 = py.pyimport('color_lab'), tiled = cl0.euclid_hips(fname).startsWith('https://'), pr = py.toPy(region);
  const cmp = cl0.euclid_clean_mp(fname, pr, maxMP);  // ESA's 0.4″ tiles when the image comes out as large
  pr.destroy(); cl0.destroy();
  const got = [];
  // in parallel (hips2fits: each cutout waits mostly for the server), but ESA's native tiles (~1 MB per 0.4 arcmin²) one
  // band at a time, to hold fewer at once: they share the browser's 6 connections to the server anyway
  if (tiled && !cmp) for (const b of 'YJH') got.push(await get(b));
  else got.push(...await Promise.all([...'YJH'].map(get)));
  for (const g of got) if (g) { names.push(g[0]); bands.push(g[1]); }
  if (bands.length < 2 || bands.some(c => c.nx !== bands[0].nx || c.ny !== bands[0].ny)) return {};
  const t = performance.now(), { nx, ny } = bands[0];
  // bright-star level of each band (color_lab.euclid_bright) from every 16th pixel
  const bright = bands.map(c => {
    const v = []; for (let i = 0; i < c.data.length; i += 16) if (c.data[i] === c.data[i]) v.push(c.data[i]);
    v.sort((a, b) => a - b); return v.length ? v[Math.min(v.length - 1, Math.floor(0.999 * v.length))] : Infinity;
  });
  const f = maxMP ? Math.max(1, Math.ceil(Math.sqrt(nx * ny / (maxMP * 1e6)))) : 1, ox = Math.ceil(nx / f), oy = Math.ceil(ny / f);
  const sums = bands.map(() => new Float64Array(ox * oy)), cnts = bands.map(() => new Uint32Array(ox * oy)), hits = bands.map(() => 0);
  const cl = py.pyimport('color_lab'), pb = py.toPy(bright);
  try {
    for (let y0 = 0; y0 < ny; y0 += EUCLID_STRIP) {
      const y1 = Math.min(ny, y0 + EUCLID_STRIP), a = Math.max(0, y0 - EUCLID_MARGIN), b = Math.min(ny, y1 + EUCLID_MARGIN);
      const bufs = bands.map(c => new Uint8Array(c.data.slice(a * nx, b * nx).buffer));
      const res = cl.euclid_clean_strip_buf(b - a, nx, y0 - a, b - y1, pb, ...bufs);
      const out = res.toJs(); res.destroy();
      bands.forEach((c, k) => {
        const d = new Float32Array(out[k].slice().buffer); hits[k] += out[bands.length + k];
        for (let y = y0; y < y1; y++) {
          const orow = Math.floor(y / f) * ox, r = (y - y0) * nx;
          for (let x = 0; x < nx; x++) { const v = d[r + x]; if (v === v) { sums[k][orow + Math.floor(x / f)] += v; cnts[k][orow + Math.floor(x / f)]++; } }
        }
      });
      post('progress', { fname, frac: y1 / ny });
    }
  } finally { pb.destroy(); cl.destroy(); }
  step(`Euclid NISP specks (seen in one band only), at ${cmp ? (region[2] * 7200 / nx).toFixed(1) + '″ per pixel' : 'full resolution'}: ${names.map((n, k) => `${n.match(/_nisp-(\w)/i)[1].toUpperCase()} ${hits[k]} px`).join(', ')}, ${((performance.now() - t) / 1000).toFixed(1)}s`);
  const layers = {};
  names.forEach((n, k) => {
    const data = new Float32Array(ox * oy);
    for (let i = 0; i < data.length; i++) data[i] = cnts[k][i] ? sums[k][i] / cnts[k][i] : NaN;
    layers[n] = { data, ny: oy, nx: ox, header: bands[k].header, factor: f, moving: false, crmask: null };
  });
  return layers;
}

// Saturated MIRI cores from the raw ramps (color_lab.uncal_*): frames 1-2 of each integration, only the detector rows
// that see the holes, read with range requests from the uncal files of the exposures listed in the i2d HDRTAB.
const uncalUrl = (base, kind) => `${S3}${base.slice(0, 7)}/${base.slice(0, 13)}/${base}_${kind}.fits`;
const nextHdu = (h) => h.dataStart + Math.ceil(h.dataSize / BLOCK) * BLOCK;

async function pool(items, n, fn) {  // run fn over items, at most n at a time
  const out = new Array(items.length);
  let next = 0;
  await Promise.all(Array.from({ length: Math.min(n, items.length) }, async () => {
    while (next < items.length) { const i = next++; out[i] = await fn(items[i], i); }
  }));
  return out;
}

async function uncalFill(fname, L) {
  const s = shortName(fname), t = performance.now();
  const cl = py.pyimport('color_lab');
  try {
    const nHole = cl.uncal_start(fname, new Uint8Array(L.data.buffer), L.ny, L.nx, L.header, L.factor);
    if (!nHole) { step(`${s}: saturated cores: none`); return; }
    const url = s3url(fname);
    let h = null, off = 0;
    for (let ext = 0; ext < 12; ext++) {
      h = await readHeader(url, off);
      if (ext > 0 && h.cards.EXTNAME === 'HDRTAB') break;
      off = nextHdu(h); h = null;
    }
    if (!h) { step(`${s}: saturated cores: no list of exposures (HDRTAB)`); return; }
    const tab = await getRange(url, h.dataStart, h.dataStart + h.dataSize - 1);
    const mp = cl.uncal_members(h.text, tab); const members = mp.toJs(); mp.destroy();
    step(`${s}: saturated cores: ${nHole} empty pixels, reading the positions of ${members.length} exposures`);
    const cals = await pool(members, 6, async ([base]) => { const u = uncalUrl(base, 'cal'); return (await readHeader(u, nextHdu(await readHeader(u, 0)))).text; });
    let y0 = Infinity, y1 = -Infinity, nx = 0;
    members.forEach(([base, tframe], i) => {
      const r = cl.uncal_rows(base, cals[i], tframe);
      if (r) { const [a, b] = r.toJs(); r.destroy(); y0 = Math.min(y0, a); y1 = Math.max(y1, b); nx = parseInt(cals[i].match(/NAXIS1  =\s*(\d+)/)[1]); }
    });
    if (!nx) { step(`${s}: saturated cores: no exposure covers them`); return; }
    cl.uncal_set_rows(y0, y1, nx);
    const bases = members.map(m => m[0]).filter(b => cl.uncal_has(b));
    const maxInts = cl.UNCAL_MAX_INTS;
    let bytes = 0, done = 0;
    await pool(bases, 4, async (base) => {
      const u = uncalUrl(base, 'uncal');
      const h1 = await readHeader(u, nextHdu(await readHeader(u, 0)));
      const fx = parseInt(h1.cards.NAXIS1), fy = parseInt(h1.cards.NAXIS2), ng = parseInt(h1.cards.NAXIS3), ni = parseInt(h1.cards.NAXIS4);
      for (let i = 0; i < Math.min(ni, maxInts); i++) {
        const a = h1.dataStart + i * ng * fy * fx * 2;
        const [f1, f2] = await Promise.all([getRange(u, a + y0 * fx * 2, a + y1 * fx * 2 - 1), getRange(u, a + (fy + y0) * fx * 2, a + (fy + y1) * fx * 2 - 1)]);
        cl.uncal_add(base, f1, f2);
        bytes += f1.length + f2.length;
      }
      post('progress', { fname, frac: ++done / bases.length });
    });
    const res = cl.uncal_fill(new Uint8Array(L.data.buffer), L.ny, L.nx);
    const [buf, before, after, k] = res.toJs(); res.destroy();
    L.data = new Float32Array(buf.slice().buffer);
    step(`${s}: saturated cores from the first raw frame of ${bases.length} exposures (rows ${y0}-${y1}, ${(bytes / 1048576).toFixed(0)} MB): ` +
      `empty pixels ${before} → ${after}, ${((performance.now() - t) / 1000).toFixed(1)}s`);
    if (L.moving) step(`${s}: moving target: the raw frames are placed by their sky coordinates and may be offset`);
  } catch (e) {
    log(`${s}: saturated cores failed (${e.message}), left as holes`);
  } finally {
    cl.uncal_clear(); cl.destroy();
  }
}

// MIRI background per exposure (color_lab.expo_*): the SCI of each exposure's cal file (~4 MB each), listed in the
// i2d HDRTAB; the glow is modelled on the detector and carried to the layer grid.
async function expoBackground(fname, L) {
  const s = shortName(fname), t = performance.now();
  const cl = py.pyimport('color_lab');
  try {
    const frac = cl.expo_start(fname, new Uint8Array(L.data.buffer), L.ny, L.nx, L.header, L.factor);
    const url = s3url(fname);
    let h = null, off = 0;
    for (let ext = 0; ext < 12; ext++) {
      h = await readHeader(url, off);
      if (ext > 0 && h.cards.EXTNAME === 'HDRTAB') break;
      off = nextHdu(h); h = null;
    }
    if (!h) { step(`${s}: background per exposure: no list of exposures (HDRTAB), left as is`); return; }
    const tab = await getRange(url, h.dataStart, h.dataStart + h.dataSize - 1);
    const mp = cl.uncal_members(h.text, tab); const members = mp.toJs(); mp.destroy();
    step(`${s}: background per exposure: sources cover ${(frac * 100).toFixed(0)}% of the image, reading ${members.length} exposures`);
    let bytes = 0, done = 0;
    await pool(members, 4, async ([base]) => {
      const u = uncalUrl(base, 'cal');
      const hs = await readHeader(u, nextHdu(await readHeader(u, 0)));
      const sci = await getRange(u, hs.dataStart, hs.dataStart + hs.dataSize - 1);
      cl.expo_add(base, hs.text, sci);
      bytes += sci.length;
      post('progress', { fname, frac: ++done / members.length });
    });
    const res = cl.expo_finish(new Uint8Array(L.data.buffer), L.ny, L.nx);
    const [buf, how] = res.toJs(); res.destroy();
    L.data = new Float32Array(buf.slice().buffer);
    step(`${s}: subtracted the MIRI background per exposure (${how}; ${(bytes / 1048576).toFixed(0)} MB), ${((performance.now() - t) / 1000).toFixed(1)}s`);
  } catch (e) {
    log(`${s}: background per exposure failed (${e.message}), left as is`);
  } finally {
    cl.expo_clear(); cl.destroy();
  }
}

async function init() {
  const t0 = performance.now();
  log('loading Python (Pyodide) + numpy, scipy, astropy…');
  py = await loadPyodide();
  py.setStdout({ batched: (s) => log(s) });
  py.setStderr({ batched: (s) => log('stderr: ' + s) });
  await py.loadPackage(['numpy', 'scipy', 'astropy']);
  const code = await (await fetch('color_lab.py?v=' + Date.now())).text();
  py.FS.writeFile('/home/pyodide/color_lab.py', code);
  py.runPython('import color_lab');
  log(`Color Lab ${py.runPython('color_lab.VERSION')}: Python ready in ${((performance.now() - t0) / 1000).toFixed(1)} s`);
  post('ready', memInfo());
}

const ready = init().catch(e => post('error', { msg: 'init failed: ' + e.message }));

self.onmessage = async (ev) => {
  const { cmd, id } = ev.data;
  await ready;
  let cl = null;
  try {
    if (cmd === 'compose') {
      const { red, green, blue, maxMP, fill, cosmic, bg, uncal, opts } = ev.data;
      let names = [...new Set([...red, ...green, ...blue])];
      const ref = opts.ref || names[0];  // reference grid; may be in no channel (read for its grid only)
      const gridOnly = !names.includes(ref);
      names = [ref, ...names.filter(n => n !== ref)];
      cl = py.pyimport('color_lab');
      FILTERS = { ...FILTERS, ...(opts.filters || {}) };
      const pf = py.toPy(opts.filters || {}); cl.set_filters(pf); pf.destroy();
      t0 = performance.now(); cl.reset_clock();
      const key = JSON.stringify({ maxMP, fill, cosmic: !!cosmic, bg: bg || 'off', uncal: !!uncal });
      if (cacheKey !== key) {
        if (cacheKey !== null) log('size / fill holes / cosmic rays / MIRI background / saturated cores changed: processing from scratch');
        cl.clear(); cacheKey = key;
      }
      cl.forget(py.toPy(names));
      log(`---- compose: R=${red.map(shortName)} G=${green.map(shortName)} B=${blue.map(shortName)}, reference grid ${shortName(names[0])}${gridOnly ? ' (grid only, in no channel)' : ''}`);
      // Euclid cutouts are requested all at once (the map server is slow per request, not per byte)
      const pre = {};
      for (const n of names.filter(isCutout)) {
        const area = JSON.stringify((opts.euclid || {})[n] || null);
        if (euclidArea[n] !== area) { cl.drop_layer(n); euclidArea[n] = area; }  // the other layers cover another area
        if (cl.has_layer(n)) continue;
        if (!(opts.euclid || {})[n]) throw new Error(`${shortName(n)}: no area for the cutout`);
        pre[n] = readEuclid(n, maxMP, opts.euclid[n], !!cosmic);
        pre[n].catch(() => { });  // awaited below, in order
      }
      for (const n of names) {
        if (cl.has_layer(n)) { step(`${shortName(n)}: using cached layer`); continue; }
        const L = isCutout(n) ? await pre[n] : isRoman(n) ? await readRoman(n, maxMP) : await readSci(n, maxMP, !!cosmic);
        if (uncal && /_miri_/i.test(n.split('/').pop())) await uncalFill(n, L);
        if (bg === 'expo' && /_miri_/i.test(n.split('/').pop())) await expoBackground(n, L);
        cl.add_layer(n, new Uint8Array(L.data.buffer), L.ny, L.nx, L.header, L.factor, fill, L.crmask ? new Uint8Array(L.crmask.buffer) : null, bg === true ? 'auto' : (bg || 'off'));
        cl.set_moving(n, L.moving);
        if (L.moving) step(`${shortName(n)}: moving target`);
        post('mem', memInfo());
      }
      const pyOpts = py.toPy(opts);
      const res = cl.compose(py.toPy(red), py.toPy(green), py.toPy(blue), pyOpts);
      pyOpts.destroy();
      const [bytesProxy, h, w] = res.toJs();
      const info = cl.ref_info(ref);
      const [refFactor, crval1, crval2, pixscale] = info.toJs(); info.destroy();
      const gb = cl.ref_grey_bytes();
      const refGrey = gb ? new Uint8Array(gb.toJs()) : null; if (gb) gb.destroy();
      const cb = cl.ref_cover_bytes();
      const refCover = cb ? new Uint8Array(cb.toJs()) : null; if (cb) cb.destroy();
      const gp = cl.LAST_GAINS; const gains = gp.toJs(); gp.destroy();
      const li = cl.layer_info();
      const layers = li.toJs({ dict_converter: Object.fromEntries }); li.destroy();
      const rgba = new Uint8ClampedArray(bytesProxy);  // copy out of WASM
      res.destroy();
      self.postMessage({ type: 'image', id, w, h, rgba, ref, refFactor, pixscale, layers, gains, refGrey, refCover, crval: [crval1, crval2], ...memInfo() }, [rgba.buffer, ...(refGrey ? [refGrey.buffer, refCover.buffer] : [])]);
    }
    else if (cmd === 'autoalign') {
      // nudges (arcsec) that line up the loaded layers' point sources with an anchor layer (color_lab.auto_align)
      const { names, ref, align } = ev.data;
      cl = py.pyimport('color_lab');
      cl.reset_clock();
      const res = cl.auto_align(py.toPy(names), ref, align);
      const shifts = res.toJs({ dict_converter: Object.fromEntries }); res.destroy();
      post('autoalign', { id, shifts });
    }
    else if (cmd === 'simbad') {
      // labels on the grid of the reference layer. source: simbad (OpenNGC + LEDA when no server answers), ngc, leda (= with OpenNGC)
      const { ref, source } = ev.data;
      cl = py.pyimport('color_lab');
      if (!cl.has_layer(ref)) throw new Error('reference layer not loaded');
      const fp = cl.footprint(ref); const [ra, dec, rad] = fp.toJs(); fp.destroy();
      const where = `within ${(rad * 60).toFixed(1)}′ of ${ra.toFixed(4)}, ${dec.toFixed(4)}`;
      let rows = null, note = '', truncated = false;
      if (source === 'simbad') {
        try {
          rows = await simbadObjects(ra, dec, rad);
          truncated = rows.length >= SIMBAD_MAX;
          log(`SIMBAD: ${rows.length} objects ${where}`);
        } catch (e) { note = 'SIMBAD is down: NGC / IC and LEDA'; log(`${e.message}; labels from OpenNGC and LEDA instead`); }
      }
      if (!rows) {
        rows = await ngcObjects(ra, dec, rad);
        log(`OpenNGC: ${rows.length} objects ${where}`);
        if (source !== 'ngc') {
          try {
            const gal = await ledaObjects(ra, dec, rad);
            log(`LEDA: ${gal.length} galaxies ${where}`);
            truncated = gal.length >= SIMBAD_MAX;
            rows = mergeLeda(rows, gal);
          } catch (e) { note = `${note ? 'SIMBAD and LEDA are' : 'LEDA is'} down: NGC / IC only`; log(`LEDA failed: ${e.message}`); }
        }
        const nick = await nicknames().catch(e => { log(`no common names: ${e.message}`); return new Map(); });
        for (const o of rows) o.id = labelOf(o, nick, source === 'leda');
      }
      const pr = cl.sky_to_pix(ref, py.toPy(rows.map(o => o.ra)), py.toPy(rows.map(o => o.dec)));
      const [xs, ys] = pr.toJs(); pr.destroy();
      const objects = [];
      rows.forEach((o, i) => { if (xs[i] === xs[i]) objects.push({ id: o.id, otype: o.otype, nbref: o.nbref, names: (o.ids || []).join(';'), x: xs[i], y: ys[i] }); });
      post('simbad', { id, ref, objects, truncated, note });
    }
    else throw new Error('unknown command ' + cmd);
  } catch (e) {
    if (cmd === 'simbad') post('simbad-error', { id, msg: e.message });
    else post('error', { id, msg: e.message });
  } finally {
    if (cl) cl.destroy();
  }
};
