/*
 * Optional shared leaderboard for the GitHub Pages build.
 * Deploy this module as a Cloudflare Worker with a D1 binding named DB.
 * Apply the schema below once, then set the rally-score-endpoint meta tag
 * to the Worker's HTTPS URL ending in /scores.
 *
 * CREATE TABLE race_laps (
 *   track TEXT NOT NULL, driver TEXT NOT NULL, name TEXT NOT NULL, car TEXT NOT NULL,
 *   ms INTEGER NOT NULL CHECK (ms BETWEEN 5000 AND 3600000),
 *   PRIMARY KEY (track, driver)
 * );
 * CREATE INDEX race_laps_ranking ON race_laps (track, ms, driver);
 */
const gameOrigin = 'https://attic-bubble.github.io';
const tracks = new Set(['cantal', 'jungle', 'beach', 'desert', 'japan', 'ice']);
const cars = new Set(['twingo', 'r5', 'fuego']);
const responseHeaders = {
  'Access-Control-Allow-Origin': gameOrigin,
  'Access-Control-Allow-Methods': 'GET, POST, OPTIONS',
  'Access-Control-Allow-Headers': 'Content-Type',
  'Cache-Control': 'no-store',
  'X-Content-Type-Options': 'nosniff'
};
const response = (data, status = 200) =>
  Response.json(data, { status, headers: responseHeaders });

function cleanNickname(value) {
  if (typeof value !== 'string') return '';
  const name = value.trim().normalize('NFKC').replace(/ +/g, ' ');
  return name.length >= 2 && name.length <= 20 && /^[\p{L}\p{N} _.-]+$/u.test(name) ? name : '';
}

async function records(db, track) {
  const { results } = await db.prepare(
    'SELECT track, name, car, ms FROM race_laps WHERE track = ? ORDER BY ms, driver LIMIT 100'
  ).bind(track).all();
  return response({ records: results });
}

async function parseSubmission(request) {
  const length = Number(request.headers.get('Content-Length'));
  if (Number.isFinite(length) && length > 1024) return null;
  const reader = request.body?.getReader();
  if (!reader) return null;
  const bytes = new Uint8Array(1024);
  let size = 0;
  try {
    for (;;) {
      const { done, value } = await reader.read();
      if (done) break;
      if (size + value.length > bytes.length) {
        await reader.cancel();
        return null;
      }
      bytes.set(value, size);
      size += value.length;
    }
    const input = JSON.parse(new TextDecoder().decode(bytes.subarray(0, size)));
    if (!input || !tracks.has(input.track) || !cars.has(input.car)
      || !Number.isSafeInteger(input.ms) || input.ms < 5000 || input.ms > 3600000) return null;
    const name = cleanNickname(input.name);
    return name ? { track: input.track, car: input.car, ms: input.ms, name } : null;
  } catch {
    return null;
  } finally {
    reader.releaseLock();
  }
}

export default {
  async fetch(request, env) {
    const url = new URL(request.url);
    if (url.pathname !== '/scores') return response({ error: 'Route not found' }, 404);
    const origin = request.headers.get('Origin');
    if (origin && origin !== gameOrigin) return response({ error: 'Origin not allowed' }, 403);
    if (request.method === 'OPTIONS') return new Response(null, { status: 204, headers: responseHeaders });
    try {
      if (request.method === 'GET') {
        const track = url.searchParams.get('track');
        return tracks.has(track) ? await records(env.DB, track) : response({ error: 'Unknown circuit' }, 400);
      }
      if (request.method !== 'POST') return response({ error: 'Method not allowed' }, 405);
      const submission = await parseSubmission(request);
      if (!submission) return response({ error: 'Invalid lap submission' }, 400);
      const { track, car, ms, name } = submission;
      const driver = name.toLowerCase();
      await env.DB.prepare(
        'INSERT INTO race_laps (track, driver, name, car, ms) VALUES (?, ?, ?, ?, ?) ' +
        'ON CONFLICT(track, driver) DO UPDATE SET name = excluded.name, car = excluded.car, ms = excluded.ms ' +
        'WHERE excluded.ms < race_laps.ms'
      ).bind(track, driver, name, car, ms).run();
      return await records(env.DB, track);
    } catch {
      return response({ error: 'Score storage unavailable' }, 503);
    }
  }
};
