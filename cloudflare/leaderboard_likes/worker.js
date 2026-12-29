// Likes of docs/leaderboard.html, for visitors without a Bluesky account (Cloudflare Worker + D1 database).
// GET /likes -> {likes: {"bot/post id": number}}
// POST /session {turnstile} -> {session}: a signed random visitor id, given after the Turnstile check
// POST /like {session, post, on} -> {likes}: one like per post and visitor, on = false takes it back
// IP addresses are never stored: only a keyed hash that changes every day, for the daily limits.
const SESSIONS_A_DAY = 20, LIKES_A_DAY = 300, SESSION_DAYS = 180;
const POST = /^(jwst|hst|roman|euclid)\/[a-z2-7]{13}$/;
const text = new TextEncoder();

async function sign(env, s) {
  if (!env.SIGN_KEY) throw new Error('SIGN_KEY is missing');
  const k = await crypto.subtle.importKey('raw', text.encode(env.SIGN_KEY), { name: 'HMAC', hash: 'SHA-256' }, false, ['sign']);
  const b = new Uint8Array(await crypto.subtle.sign('HMAC', k, text.encode(s)));
  return [...b].map(x => x.toString(16).padStart(2, '0')).join('');
}

function same(a, b) {
  let d = a.length ^ b.length;
  for (let i = 0; i < Math.min(a.length, b.length); i++) d |= a.charCodeAt(i) ^ b.charCodeAt(i);
  return d === 0;
}

async function visitorOf(env, session) {
  const [id, day, mac] = String(session || '').split('.');
  if (!id || !day || !mac || !same(mac, await sign(env, `session.${id}.${day}`))) return null;
  return Date.now() / 864e5 - Number(day) < SESSION_DAYS ? id : null;
}

async function within(env, request, what, limit) {
  const day = Math.floor(Date.now() / 864e5);
  const who = what + (await sign(env, `ip.${day}.${request.headers.get('CF-Connecting-IP')}`)).slice(0, 32);
  const [, r] = await env.DB.batch([
    env.DB.prepare('DELETE FROM used WHERE day < ?').bind(day),
    env.DB.prepare('INSERT INTO used (who, day, times) VALUES (?, ?, 1) ON CONFLICT (day, who) DO UPDATE SET times = times + 1 RETURNING times').bind(who, day)]);
  return r.results[0].times <= limit;
}

async function person(env, request, token) {
  if (!env.TURNSTILE_SECRET) return false;  // no secret, no likes: never open by mistake
  const r = await fetch('https://challenges.cloudflare.com/turnstile/v0/siteverify', { method: 'POST', headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ secret: env.TURNSTILE_SECRET, response: String(token || ''), remoteip: request.headers.get('CF-Connecting-IP') }) });
  return (await r.json()).success === true;
}

async function answer(request, env) {
  const path = new URL(request.url).pathname;
  if (request.method === 'GET' && path === '/likes') {
    const { results } = await env.DB.prepare('SELECT post, likes FROM counts WHERE likes > 0').all();
    return [200, { likes: Object.fromEntries(results.map(r => [r.post, r.likes])) }];
  }
  if (request.method !== 'POST') return [404, { error: 'not found' }];
  if (request.headers.get('Origin') !== env.ORIGIN) return [403, { error: 'origin' }];
  let body;
  try { body = await request.json(); } catch { body = null; }
  if (!body || typeof body !== 'object') return [400, { error: 'json' }];
  if (path === '/session') {
    if (!await within(env, request, 's', SESSIONS_A_DAY)) return [429, { error: 'too many' }];
    if (!await person(env, request, body.turnstile)) return [403, { error: 'check' }];
    const s = `${crypto.randomUUID()}.${Math.floor(Date.now() / 864e5)}`;
    return [200, { session: `${s}.${await sign(env, 'session.' + s)}` }];
  }
  if (path === '/like') {
    const visitor = await visitorOf(env, body.session);
    if (!visitor) return [401, { error: 'session' }];
    if (typeof body.post !== 'string' || !POST.test(body.post) || typeof body.on !== 'boolean') return [400, { error: 'post' }];
    if (!await within(env, request, 'l', LIKES_A_DAY)) return [429, { error: 'too many' }];
    const change = body.on
      ? env.DB.prepare('INSERT OR IGNORE INTO votes (post, visitor, time) VALUES (?, ?, ?)').bind(body.post, visitor, Date.now())
      : env.DB.prepare('DELETE FROM votes WHERE post = ? AND visitor = ?').bind(body.post, visitor);
    const [, r] = await env.DB.batch([change,
      env.DB.prepare('INSERT INTO counts (post, likes) VALUES (?1, (SELECT COUNT(*) FROM votes WHERE post = ?1)) ON CONFLICT (post) DO UPDATE SET likes = excluded.likes RETURNING likes').bind(body.post)]);
    return [200, { likes: r.results[0].likes }];
  }
  return [404, { error: 'not found' }];
}

export default {
  async fetch(request, env) {
    const headers = { 'Access-Control-Allow-Origin': env.ORIGIN, 'Vary': 'Origin' };
    if (request.method === 'OPTIONS')
      return new Response(null, { status: 204, headers: { ...headers, 'Access-Control-Allow-Methods': 'GET, POST', 'Access-Control-Allow-Headers': 'Content-Type', 'Access-Control-Max-Age': '86400' } });
    try {
      const [status, body] = await answer(request, env);
      return Response.json(body, { status, headers });
    } catch (e) {
      console.error(e);
      return Response.json({ error: 'server' }, { status: 500, headers });
    }
  },
};
