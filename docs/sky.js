// Shared sky helpers for jwst_latest_release.html, hst_latest_release.html and color_lab.html:
// coordinate parsing / formatting, angular distance, cone filters, SIMBAD name lookup and autocomplete.
// Names are looked up first in our own lists (openngc.csv: NGC, IC, Messier; nicknames.csv: common names; both written by
// catalogs.py), without any server. Others are resolved by whichever answers first: MAST's resolver (STScI, the reliable one), Sesame at VizieR Harvard
// (on and off), Wikipedia for nicknames (article -> its NGC / SIMBAD name -> MAST) and the SIMBAD mirrors, which also serve the completions. The CDS main site is down since Nov 2026
// (cybersecurity incident); in Dec 2026 the mirrors at IDIA (South Africa) and Harvard time out too. All CORS enabled.
const Sky = (() => {
  const SIMBAD_HOSTS = ['simbad.idia.ac.za', 'simbad.cfa.harvard.edu', 'simbad.harvard.edu', 'simbad.cds.unistra.fr'];
  const d2r = Math.PI / 180;

  // Decimal degrees as in the CRVAL fields ("13.647655, -37.653867")
  const fmt = (ra, dec, digits = 5) => `${(+ra).toFixed(digits)}, ${(+dec).toFixed(digits)}`;

  // Angular distance in degrees
  function sep(ra1, dec1, ra2, dec2) {
    const s = Math.sin(dec1 * d2r) * Math.sin(dec2 * d2r) + Math.cos(dec1 * d2r) * Math.cos(dec2 * d2r) * Math.cos((ra1 - ra2) * d2r);
    return Math.acos(Math.min(1, Math.max(-1, s))) / d2r;
  }

  // Parse a position. Returns {ra, dec} in degrees or null.
  //   default: two decimal numbers, any separator      "13.647655, -37.653867"  "13.65 -37.65"  "13.65;-37.65"
  //   sexagesimal (RA in hours) when it has : h m s d ° ' " or six numbers:
  //     "00:54:53.5 -37:41:04"  "00h54m53.5s -37d41m04s"  "00 54 53.5 -37 41 04"
  function parse(text) {
    const t = (text || '').trim();
    if (!t) return null;
    const nums = t.match(/[+-]?\d+(?:\.\d*)?|[+-]?\.\d+/g) || [];
    const leftovers = t.replace(/[+-]?\d+(?:\.\d*)?|[+-]?\.\d+/g, '').replace(/[\s,;:|/hmsd°'"′″]/gi, '');
    if (leftovers) return null;  // words: not a position
    const sexa = /[:hmsd°'"′″]/i.test(t) || nums.length === 6;
    let ra, dec;
    if (!sexa && nums.length === 2) {
      [ra, dec] = nums.map(Number);
    } else if (sexa && nums.length === 6) {
      const n = nums.map(Number);
      const neg = /^-/.test(nums[3]) || /-\s*0*\.?0*$/.test(nums[3]);
      ra = (Math.abs(n[0]) + n[1] / 60 + n[2] / 3600) * 15;
      dec = (Math.abs(n[3]) + n[4] / 60 + n[5] / 3600) * (neg || n[3] < 0 ? -1 : 1);
    } else return null;
    if (!(ra >= 0 && ra < 360 && dec >= -90 && dec <= 90)) return null;
    return { ra, dec };
  }

  let simbadDownUntil = 0;
  // SIMBAD script query -> [{name, ra, dec, otype}]
  async function script(lines) {
    const body = ['output console=off script=off error=off', 'format object "%IDLIST(1)|%COO(d;A D)|%OTYPE(S)"', ...lines].join('\n');
    if (Date.now() < simbadDownUntil) throw new Error('SIMBAD mirrors are down');
    const stop = new AbortController(), timer = setTimeout(() => stop.abort(), 15000);
    let text;
    try {
      text = await Promise.any(SIMBAD_HOSTS.map(async (host) => {
        const r = await fetch(`https://${host}/simbad/sim-script?${new URLSearchParams({ script: body })}`, { signal: stop.signal });
        if (!r.ok) throw new Error(`SIMBAD ${host} HTTP ${r.status}`);
        return r.text();
      }));
    } catch (e) {
      simbadDownUntil = Date.now() + 5 * 60000;  // do not wait for dead mirrors on every search
      throw new Error('SIMBAD mirrors are down');
    } finally { clearTimeout(timer); stop.abort(); }
    const out = [];
    for (const line of text.split('\n')) {
      const p = line.split('|');
      if (p.length !== 3) continue;
      const c = p[1].trim().split(/\s+/).map(Number);
      if (c.length === 2 && c.every(isFinite)) out.push({ name: p[0].replace(/\s+/g, ' ').trim(), ra: c[0], dec: c[1], otype: p[2].trim() });
    }
    return out;
  }
  // A whole name ("NGC 7023") -> {name, ra, dec, otype}, or null when it is not known
  async function mast(name) {
    const r = await fetch(`https://mastresolver.stsci.edu/Santa-war/query?${new URLSearchParams({ name, outputFormat: 'json' })}`, { signal: AbortSignal.timeout(15000) });
    if (!r.ok) throw new Error(`MAST HTTP ${r.status}`);
    const o = ((await r.json()).resolvedCoordinate || [])[0];
    return o && isFinite(o.ra) && isFinite(o.decl) ? { name: (o.canonicalName || name).replace(/\s+/g, ' ').trim(), ra: +o.ra, dec: +o.decl, otype: o.objectType || '' } : null;
  }
  async function sesame(name) {
    const r = await fetch(`https://vizier.cfa.harvard.edu/viz-bin/nph-sesame/-ox/SNV?${encodeURIComponent(name)}`, { signal: AbortSignal.timeout(15000) });
    if (!r.ok) throw new Error(`Sesame HTTP ${r.status}`);
    const doc = new DOMParser().parseFromString(await r.text(), 'text/xml');
    for (const res of doc.querySelectorAll('Resolver')) {
      const get = (tag) => (res.querySelector(tag)?.textContent || '').replace(/\s+/g, ' ').trim();
      const ra = parseFloat(get('jradeg')), dec = parseFloat(get('jdedeg'));
      if (isFinite(ra) && isFinite(dec)) return { name: get('oname') || name, ra, dec, otype: get('otype') };
    }
    return null;
  }
  // A nickname through Wikipedia: its article -> the SIMBAD / NGC names on the article's Wikidata entry -> position from MAST.
  // Not the coordinates in Wikidata: some have RA in hours marked as degrees (NGC 3132). Starts after a delay, for names
  // the others do not find quickly: Wikipedia limits the rate of requests.
  async function wiki(name, delay = 2000, done = () => false) {
    await new Promise(r => setTimeout(r, delay));
    if (done()) return null;
    const api = async (site, params) => {
      const r = await fetch(`https://${site}/w/api.php?${new URLSearchParams({ format: 'json', formatversion: 2, origin: '*', ...params })}`, { signal: AbortSignal.timeout(10000) });
      if (!r.ok) throw new Error(`${site} HTTP ${r.status}`);
      return r.json();
    };
    const found = await api('en.wikipedia.org', { action: 'query', generator: 'search', gsrsearch: name, gsrlimit: 3, prop: 'pageprops', ppprop: 'wikibase_item' });
    const words = name.toLowerCase().split(/\s+/);
    const pages = (found.query?.pages || []).filter(p => p.pageprops?.wikibase_item)
      .filter(p => p.index === 1 || words.every(w => p.title.toLowerCase().includes(w)))  // lower hits are often unrelated
      .sort((a, b) => a.index - b.index);
    if (!pages.length) return null;
    const { entities = {} } = await api('www.wikidata.org', { action: 'wbgetentities', props: 'claims', ids: pages.map(p => p.pageprops.wikibase_item).join('|') });
    for (const p of pages) {
      const claims = entities[p.pageprops.wikibase_item]?.claims || {};
      const values = (prop) => (claims[prop] || []).map(c => c.mainsnak?.datavalue?.value).filter(v => typeof v === 'string');
      const ids = [...values('P3083'), ...values('P528').filter(v => /^(M|NGC|IC|Messier) ?\d+$/i.test(v))];  // SIMBAD name, catalog names
      if (!ids.length) continue;  // not a sky object
      const o = await firstFound([...new Set(ids)].slice(0, 3).map(lookup));
      const n = o && o.name.replace(/^NAME /, '');
      if (o) return { ...o, name: knownKey(p.title) === knownKey(n) ? n : `${p.title} (${n})` };
    }
    return null;
  }
  // The first of several lookups that finds something; null when none does
  const firstFound = (jobs) => Promise.any(jobs.map(async (j) => { const o = await j; if (!o) throw new Error('not found'); return o; })).catch(() => null);
  const lookupCache = {};
  async function lookup(name) {  // MAST and Sesame at once
    const key = name.toLowerCase();
    if (key in lookupCache) return lookupCache[key];
    const o = await firstFound([mast(name), sesame(name)]);
    if (o) lookupCache[key] = o;
    return o;
  }
  const cleanName = (s) => s.replace(/[\n\r"*]/g, ' ').trim();
  // Names resolved here, without SIMBAD (instant, and its mirrors are often slow or down): the targets of Roman's first
  // images (NASA, 2026-12-07), at the center of Roman's data where a name is a large area (Carina, the LMC), and a few
  // neighbours. [name, ra, dec, note, aliases]
  const KNOWN = [
    ['Carina Nebula', 159.58, -58.63, "Roman's first image", ['Carina', 'Carina Nebula Complex']],
    ['NGC 3324', 159.33, -58.62, 'Carina; Cosmic Cliffs', ['Gum 31', 'Cosmic Cliffs']],
    ['Eta Carinae', 161.2648, -59.6844, 'Carina', ['eta Car', 'NGC 3372', 'Keyhole Nebula']],
    ['Large Magellanic Cloud', 80.38, -69.52, "Roman's first image (the bar)", ['LMC', 'LMC bar']],
    ['Fornax A', 50.6738, -37.2083, "Roman's first image", ['NGC 1316']],
    ['NGC 1317', 50.6846, -37.1033, 'by Fornax A', []],
    ['Galactic Center', 266.4168, -29.0078, "Roman's first image", ['Galactic Centre', 'Milky Way center', 'Milky Way centre', 'Sgr A*', 'Sagittarius A*']],
    ['Abell 3128', 52.67, -52.58, "Roman's first image", ['ACO 3128', 'A3128']],
    ['Orion Nebula', 83.8221, -5.3911, "Roman's first image", ['Orion', 'M42', 'M 42', 'NGC 1976', 'Trapezium']],
    ['Beta Carinae', 138.2999, -69.7172, "Roman's first image (coronagraph)", ['beta Car', 'Miaplacidus']],
    // nicknames that MAST's resolver does not know
    ['Iris Nebula', 315.4038, 68.1633, 'NGC 7023', ['Iris']],
    ['Pillars of Creation', 274.717, -13.828, 'in the Eagle Nebula, M 16', ['Pillars']],
    ['Southern Ring Nebula', 151.7574, -40.4364, 'NGC 3132', ['Southern Ring', 'Eight-Burst Nebula']],
    ['Omega Nebula', 275.196, -16.172, 'M 17', ['Swan Nebula']],
    ["Cat's Paw Nebula", 260.2184, -36.1307, 'NGC 6334', ["Cat's Paw"]],
    ['Kepler field', 290.6667, 44.5, 'Roman: Kepler mega tile', ['Kepler mega tile']],
  ].map(([name, ra, dec, note, al]) => ({ name, ra, dec, otype: note, known: true, keys: [name, ...al].map(k => k.toLowerCase().replace(/[^a-z0-9]/g, '')) }));
  const knownKey = (t) => (t || '').toLowerCase().replace(/[^a-z0-9]/g, '');
  const knownExact = (t) => KNOWN.find(o => o.keys.includes(knownKey(t))) || null;
  // Names that start with what was typed (or contain it, from 3 letters)
  function known(text) {
    const k = knownKey(text);
    if (k.length < 2) return [];
    const by = (f) => KNOWN.filter(o => o.keys.some(f));
    return [...new Set([...by(x => x.startsWith(k)), ...(k.length >= 3 ? by(x => x.includes(k)) : [])])];
  }
  // Our own lists: [{name, ra, dec, otype, keys, nick}], read once, when first needed. An object with a common name is
  // there under both names. Empty when the files cannot be read (tried again at the next search).
  const BASE = new URL('.', document.currentScript?.src || location.href);
  const listKey = (t) => knownKey(t).replace(/^messier(?=\d)/, 'm').replace(/^(ngc|ic|m)0+(?=\d)/, '$1');
  let listJob = null;
  function lists() {
    const get = async (file) => {
      const r = await fetch(new URL(file, BASE), { signal: AbortSignal.timeout(15000) });
      if (!r.ok) throw new Error(`${file}: HTTP ${r.status}`);
      return (await r.text()).trim().split(/\r?\n/).slice(1);
    };
    return listJob ||= Promise.all([get('openngc.csv'), get('nicknames.csv').catch(() => [])]).then(([ngc, nick]) => {
      const byId = new Map(), out = [];
      for (const l of ngc) {
        const [id, otype, ra, dec, size, ids] = l.split(',');
        const all = [...new Set([id, ...(ids || '').split(';')])].filter(Boolean);
        const o = { name: id, ra: +ra, dec: +dec, otype: otype === '?' ? '' : otype, size: +size || 0, keys: all.map(listKey) };
        all.forEach(n => { if (!byId.has(n)) byId.set(n, o); });
        out.push(o);
      }
      for (const l of nick) {
        const i = l.indexOf(','), o = byId.get(l.slice(0, i)), name = l.slice(i + 1).replace(/^"|"$/g, '');
        if (o && !o.common) o.common = name;
        if (o) out.push({ ...o, name, otype: o.name, keys: [listKey(name)], nick: true });
      }
      return out;
    }).catch(() => { listJob = null; return []; });
  }
  // Objects of our lists in a tile (half: its half width in degrees), those centered in it first, then by size: the center
  // is in the tile, or the tile's center in the object (sizes are the long axis, taken as a circle). No stars.
  async function inTile(ra, dec, half) {
    const all = (await lists()).filter(o => !o.nick && o.otype && !/\*$/.test(o.otype) && Math.abs(o.dec - dec) < half + o.size / 120);
    return all.map(o => {
      const x = Math.abs(((o.ra - ra + 540) % 360) - 180) * Math.cos(dec * d2r), y = Math.abs(o.dec - dec);
      return { o, own: x <= half && y <= half, over: sep(o.ra, o.dec, ra, dec) <= o.size / 120 };
    }).filter(t => t.own || t.over).sort((a, b) => b.own - a.own || b.o.size - a.o.size)
      .map(({ o }) => o.common && o.common !== o.name ? `${o.name} (${o.common})` : o.name);
  }
  // A whole name in our lists ("M51", "NGC 0253", "Whirlpool Galaxy", also just "whirlpool") -> object or null
  async function listed(text) {
    const k = listKey(text), all = k.length < 2 ? [] : await lists();
    return all.find(o => o.keys.includes(k)) || all.find(o => o.nick && o.keys.some(x => x.startsWith(k) && /^(galaxy|galaxies|nebula|cluster)$/.test(x.slice(k.length)))) || null;
  }
  // Names in our lists for what was typed so far: common names first, then the shortest catalog names
  async function listedLike(text, limit = 8) {
    const k = listKey(text), all = k.length < 2 ? [] : await lists();
    const rank = (o) => Math.min(...o.keys.map(x => x === k ? 0 : x.startsWith(k) ? (o.nick ? 1 : 2) : o.nick && k.length >= 3 && x.includes(k) ? 3 : 9));
    return all.map(o => [rank(o), o]).filter(([r]) => r < 9).sort((a, b) => a[0] - b[0] || a[1].name.length - b[1].name.length).slice(0, limit).map(([, o]) => o);
  }
  // Resolve a name ("ngc628", "Pillars of Creation", "M74") -> {name, ra, dec, otype} or null
  async function resolve(name) {
    const o = knownExact(name) || await listed(name);
    if (o) return o;
    const p = cleanName(name);
    let found = false;
    const jobs = [lookup(p), script([p]).then(r => r[0])];
    jobs.forEach(j => j.then(o => { if (o) found = true; }, () => {}));
    return firstFound([...jobs, wiki(p, 2000, () => found)]);
  }
  // A common name SIMBAD keeps as "NAME ..." and does not resolve as typed: "horsehead" -> NAME Horsehead Nebula
  async function resolveLoose(name) {
    const p = cleanName(name);
    if (p.length < 3) return null;
    const o = known(p)[0] || (await listedLike(p, 1)).find(o => o.nick);
    if (o) return o;
    const jobs = [script(['set limit 1', `query id wildcard NAME ${p}*`]).then(r => r[0])];
    if (!/\d|nebula|galaxy|cluster/i.test(p)) jobs.push(lookup(`${p} nebula`), lookup(`${p} galaxy`));
    return firstFound(jobs);
  }
  // Name completions for what was typed so far
  async function complete(prefix, limit = 8) {
    const p = cleanName(prefix);
    if (p.length < 2) return [];
    return script([`set limit ${limit}`, `query id wildcard ${p}*`]);
  }
  // The object whose whole name was typed, as a completion (works while the SIMBAD mirrors are down)
  async function exact(text) {
    const p = cleanName(text);
    if (p.length < 3 || parse(p) || knownExact(p)) return [];
    const o = await lookup(p);
    return o ? [o] : [];
  }

  // Autocomplete box under an <input>. sources: async (text) => [{label, hint, value}] lists, merged in order.
  // onPick(item) is called with the chosen item.
  function autocomplete(input, sources, onPick) {
    const box = document.createElement('div');
    box.className = 'sky-ac';
    Object.assign(box.style, { position: 'absolute', zIndex: 60, display: 'none', background: '#1f2833', border: '1px solid #45a29e',
      borderRadius: '4px', maxHeight: '320px', overflowY: 'auto', fontSize: '13px', minWidth: '260px', boxShadow: '0 4px 12px #000a' });
    document.body.appendChild(box);
    let items = [], active = -1, seq = 0, timer = null;
    const place = () => { const r = input.getBoundingClientRect(); Object.assign(box.style, { left: (r.left + scrollX) + 'px', top: (r.bottom + scrollY + 2) + 'px', width: Math.max(260, r.width) + 'px' }); };
    const hide = () => { box.style.display = 'none'; active = -1; };
    const render = () => {
      box.innerHTML = '';
      items.forEach((it, i) => {
        const row = document.createElement('div');
        Object.assign(row.style, { padding: '5px 8px', cursor: 'pointer', display: 'flex', justifyContent: 'space-between', gap: '10px',
          background: i === active ? '#45a29e' : 'transparent', color: i === active ? '#0b0c10' : '#c5c6c7' });
        row.innerHTML = `<span></span><span style="opacity:.7;white-space:nowrap"></span>`;
        row.children[0].textContent = it.label; row.children[1].textContent = it.hint || '';
        row.onmousedown = (e) => { e.preventDefault(); hide(); onPick(it); };
        box.appendChild(row);
      });
      if (items.length) { place(); box.style.display = 'block'; } else hide();
    };
    input.setAttribute('autocomplete', 'off');
    input.addEventListener('input', () => {
      clearTimeout(timer);
      const text = input.value, my = ++seq;
      if (text.trim().length < 2 || parse(text)) { items = []; render(); return; }
      timer = setTimeout(() => {  // all sources at once; rows in the order of the sources, whichever answers first
        items = [];
        const got = sources.map(() => []);
        const key = (l) => l.toLowerCase().replace(/[^a-z0-9]/g, '');
        sources.forEach((src, k) => Promise.resolve().then(() => src(text)).catch(() => []).then(rows => {
          if (my !== seq) return;
          got[k] = rows || [];
          const seen = new Set();
          items = got.flat().filter(g => { const q = key(g.label); return !seen.has(q) && seen.add(q); });
          active = -1; render();
        }));
      }, 250);
    });
    input.addEventListener('keydown', (e) => {
      if (box.style.display === 'none') return;
      if (e.key === 'ArrowDown' || e.key === 'ArrowUp') {
        e.preventDefault();
        active = (active + (e.key === 'ArrowDown' ? 1 : -1) + items.length) % items.length; render();
      } else if (e.key === 'Enter' && active >= 0) {
        e.preventDefault(); e.stopImmediatePropagation(); const it = items[active]; hide(); onPick(it);
      } else if (e.key === 'Escape') hide();
    });
    input.addEventListener('blur', () => setTimeout(hide, 150));
    window.addEventListener('resize', () => { if (box.style.display !== 'none') place(); });
    return { hide };
  }

  // Does an image (center s_ra, s_dec, radius s_rad in degrees) reach within radiusDeg of a position?
  function near(item, pos, radiusDeg) {
    const ra = parseFloat(item.s_ra), dec = parseFloat(item.s_dec);
    if (!isFinite(ra) || !isFinite(dec)) return false;
    return sep(ra, dec, pos.ra, pos.dec) <= radiusDeg + (parseFloat(item.s_rad) || 0);
  }

  // Wire a search box: positions (Sky.parse), known names and SIMBAD picks call onPos({ra, dec, label}); text calls onText(text).
  // localNames: async (text) => [names] from our own lists, offered first in the autocomplete.
  function searchBox({ input, button, localNames, onText, onPos }) {
    const go = () => {
      const t = input.value.trim();
      if (!t) return;
      const p = parse(t), k = !p && knownExact(t);
      if (p) onPos({ ...p, label: fmt(p.ra, p.dec) });
      else if (k) onPos({ ra: k.ra, dec: k.dec, label: `${k.name} (${fmt(k.ra, k.dec)})` });  // LMC, Carina Nebula...: by position
      else onText(t);
    };
    button.onclick = go;
    input.addEventListener('keydown', (e) => { if (e.key === 'Enter') go(); });
    autocomplete(input, [  // known names, our lists, then SIMBAD (a pick searches by position), then names only in our lists
      async (t) => known(t).map(s => ({ label: s.name, hint: s.otype, ...s })),
      async (t) => (await listedLike(t)).map(s => ({ label: s.name, hint: s.otype, ...s })),
      async (t) => (await exact(t)).map(s => ({ label: s.name, hint: `${s.otype} · SIMBAD`, ...s })),
      async (t) => (await complete(t)).map(s => ({ label: s.name, hint: `${s.otype} · SIMBAD`, ...s })),
      async (t) => (await localNames(t)).slice(0, 8).map(n => ({ label: n, hint: 'in list', local: true })),
    ], (it) => {
      input.value = it.label;
      if (it.local) onText(it.label); else onPos({ ra: it.ra, dec: it.dec, label: `${it.name} (${fmt(it.ra, it.dec)})` });
    });
  }

  // Images near a position, nearest first, with item._sep (degrees from the position)
  function cone(items, pos, radiusDeg) {
    return items.filter(it => near(it, pos, radiusDeg))
      .map(it => (it._sep = sep(+it.s_ra, +it.s_dec, pos.ra, pos.dec), it))
      .sort((a, b) => a._sep - b._sep);
  }

  return { fmt, sep, parse, known, listed, inTile, resolve, resolveLoose, exact, complete, autocomplete, near, searchBox, cone };
})();
