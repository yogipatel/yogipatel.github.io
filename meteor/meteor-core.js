// meteor-core.js — geometry for the layered meteor. Pure functions, no DOM.
// Every part is a "radial shell": a patch of the unit sphere (the domain) pushed out to an outer
// radius and an inner radius, with radial walls along the patch boundary. Cracks and the equator
// split are cut out of the domain, so parts are watertight by construction and need no booleans.

export const DEFAULTS = {
  size: 102,          // mm across
  rockSeed: 9, boltSeed: 4,
  lumpy: 0.06,        // overall irregularity (fraction of radius)
  rough: 1.0,         // surface roughness multiplier
  craters: 1.0,       // crater count multiplier
  craterDepth: 1.0,   // crater depth multiplier
  rockThick: 5.5,     // mm, typical rock shell thickness
  boltCount: 7, boltSegs: 8, segLen: 0.26, zig: 0.5, forks: 1.25, forkSegs: 3,
  boltWidth: 7.5,     // mm at the surface
  crackDepth: 1.6,    // mm of rock at the crack edge
  bevel: 5,           // mm, how far the surface slopes down toward a crack
  edgeStep: 0.5,      // mm of red and of orange showing on each side of a crack
  shell: 1.6,         // mm, red / orange shell thickness
  keySlack: 0.25,     // mm of play per side between each tab and its notch (0 = the original, looser tabs)
  band: 3,            // mm above the seam where the red / orange shells stay solid, so they print as one piece
  clearance: 0.2,     // mm gap between nested parts
  overhang: 45,       // deg, steepest overhang allowed on a crack's upper wall (90 = no limit)
  supportFree: 1,     // 1: cracks only run toward the equator, forks branch downward, cracks never cross
};

const TH = 50 * Math.PI / 180, SIN_TH = Math.sin(TH), TAN_TH = Math.tan(TH);
const T_RATIO = 1.04;          // flat top of the inner domes sits at 1.04 x radius
const MIN_WALL = 2.4, KEY_RIB = 1.0, KEY_NOTCH = 1.3, KEY_W = 3.5, KEY_H = 4.0, KEY_M = 0.5;
export const PLA_DENSITY = 1.24;

export function mulberry(seed) {
  let a = (seed | 0) + 0x9e3779b9 | 0;
  const u = () => { a |= 0; a = a + 0x6D2B79F5 | 0; let t = Math.imul(a ^ a >>> 15, 1 | a);
    t = t + Math.imul(t ^ t >>> 7, 61 | t) ^ t; return ((t ^ t >>> 14) >>> 0) / 4294967296; };
  u.range = (lo, hi) => lo + (hi - lo) * u();
  u.int = (lo, hi) => Math.floor(u.range(lo, hi + 1));          // inclusive
  u.normal = () => Math.sqrt(-2 * Math.log(1 - u())) * Math.cos(2 * Math.PI * u());
  u.dir = () => norm([u.normal(), u.normal(), u.normal()]);
  return u;
}
const dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
const cross = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
const add = (a, b, s = 1) => [a[0] + b[0] * s, a[1] + b[1] * s, a[2] + b[2] * s];
const scale = (a, s) => [a[0] * s, a[1] * s, a[2] * s];
function norm(a) { const l = Math.hypot(a[0], a[1], a[2]) || 1; return [a[0] / l, a[1] / l, a[2] / l]; }
function rot(v, axis, ang) {
  const c = Math.cos(ang), s = Math.sin(ang), k = dot(axis, v) * (1 - c), x = cross(axis, v);
  return [v[0] * c + x[0] * s + axis[0] * k, v[1] * c + x[1] * s + axis[1] * k, v[2] * c + x[2] * s + axis[2] * k];
}

// ---------------------------------------------------------------- sphere meshes
const icoCache = new Map();
function icosphere(sub) {
  if (icoCache.has(sub)) return icoCache.get(sub);
  const t = (1 + Math.sqrt(5)) / 2;
  let V = [[-1, t, 0], [1, t, 0], [-1, -t, 0], [1, -t, 0], [0, -1, t], [0, 1, t], [0, -1, -t], [0, 1, -t],
    [t, 0, -1], [t, 0, 1], [-t, 0, -1], [-t, 0, 1]].map(norm);
  let F = [[0, 11, 5], [0, 5, 1], [0, 1, 7], [0, 7, 10], [0, 10, 11], [1, 5, 9], [5, 11, 4], [11, 10, 2], [10, 7, 6],
    [7, 1, 8], [3, 9, 4], [3, 4, 2], [3, 2, 6], [3, 6, 8], [3, 8, 9], [4, 9, 5], [2, 4, 11], [6, 2, 10], [8, 6, 7], [9, 8, 1]];
  for (let s = 0; s < sub; s++) {
    const mid = new Map(), F2 = [];
    const m = (a, b) => { const k = a < b ? a * 1e7 + b : b * 1e7 + a; let i = mid.get(k);
      if (i === undefined) { i = V.length; V.push(norm(add(V[a], V[b]))); mid.set(k, i); } return i; };
    for (const [a, b, c] of F) { const ab = m(a, b), bc = m(b, c), ca = m(c, a);
      F2.push([a, ab, ca], [b, bc, ab], [c, ca, bc], [ab, bc, ca]); }
    F = F2;
  }
  // tilt slightly so no vertex sits exactly on the equator
  const q = norm([0.31, 0.17, 0.05]), ang = 0.123;
  const verts = new Float32Array(V.length * 3), tris = new Uint32Array(F.length * 3);
  V.forEach((v, i) => { const r = rot(v, q, ang); verts.set(r, i * 3); });
  F.forEach((f, i) => tris.set(f, i * 3));
  const out = { verts, tris }; icoCache.set(sub, out); return out;
}

// Keep the part of a sphere mesh where s > 0. New vertices land on the s = 0 line.
function clip(mesh, s, snapEquator = false) {
  const { verts, tris } = mesh, N = verts.length / 3;
  const nv = Array.from(verts), map = new Map(), out = [];
  const cut = (a, b) => {
    const k = a < b ? a * N + b : b * N + a; let i = map.get(k);
    if (i !== undefined) return i;
    let t = s[a] / (s[a] - s[b]); t = Math.min(0.999, Math.max(0.001, t));
    let p = [0, 1, 2].map(j => verts[a * 3 + j] + (verts[b * 3 + j] - verts[a * 3 + j]) * t);
    if (snapEquator) p[2] = 0;
    p = norm(p); i = nv.length / 3; nv.push(p[0], p[1], p[2]); map.set(k, i); return i;
  };
  for (let i = 0; i < tris.length; i += 3) {
    let a = tris[i], b = tris[i + 1], c = tris[i + 2];
    const n = (s[a] > 0) + (s[b] > 0) + (s[c] > 0);
    if (n === 0) continue;
    if (n === 3) { out.push(a, b, c); continue; }
    if (n === 1) { while (!(s[a] > 0)) [a, b, c] = [b, c, a]; out.push(a, cut(a, b), cut(a, c)); }
    else { while (s[c] > 0) [a, b, c] = [b, c, a]; const bc = cut(b, c), ca = cut(c, a); out.push(a, b, bc, a, bc, ca); }
  }
  return compact(nv, out);
}
function compact(nv, idx) {
  const remap = new Int32Array(nv.length / 3).fill(-1), v = []; let n = 0;
  const tris = new Uint32Array(idx.length);
  for (let i = 0; i < idx.length; i++) { const o = idx[i];
    if (remap[o] < 0) { remap[o] = n++; v.push(nv[o * 3], nv[o * 3 + 1], nv[o * 3 + 2]); } tris[i] = remap[o]; }
  return { verts: new Float32Array(v), tris };
}
// Drop everything except the biggest connected piece; returns how many loose pieces were removed.
function largestPiece(mesh) {
  const N = mesh.verts.length / 3, par = new Int32Array(N); for (let i = 0; i < N; i++) par[i] = i;
  const find = x => { while (par[x] !== x) { par[x] = par[par[x]]; x = par[x]; } return x; };
  const T = mesh.tris;
  for (let i = 0; i < T.length; i += 3) { const a = find(T[i]); par[find(T[i + 1])] = a; par[find(T[i + 2])] = a; }
  const cnt = new Map();
  for (let i = 0; i < T.length; i += 3) { const r = find(T[i]); cnt.set(r, (cnt.get(r) || 0) + 1); }
  if (cnt.size <= 1) return { mesh, removed: 0 };
  let best = -1, bestN = 0; for (const [r, c] of cnt) if (c > bestN) { best = r; bestN = c; }
  const keep = []; for (let i = 0; i < T.length; i += 3) if (find(T[i]) === best) keep.push(T[i], T[i + 1], T[i + 2]);
  return { mesh: compact(Array.from(mesh.verts), keep), removed: cnt.size - 1 };
}
const hemiCache = new Map();
function hemisphere(sub, top) {
  const key = sub + (top ? 't' : 'b'); if (hemiCache.has(key)) return hemiCache.get(key);
  const ico = icosphere(sub), s = new Float32Array(ico.verts.length / 3);
  for (let i = 0; i < s.length; i++) s[i] = top ? ico.verts[i * 3 + 2] : -ico.verts[i * 3 + 2];
  const h = clip(ico, s, true); hemiCache.set(key, h); return h;
}

// ---------------------------------------------------------------- bolts
function makeBolts(p, R) {
  const rng = mulberry(p.boltSeed * 7919 + 13);
  const lim = Math.sin(Math.min(90, p.overhang) * Math.PI / 180), FLOW_MAX = 72 * Math.PI / 180;
  // Each half prints dome-up from the equator, so "down" is toward the equator. With `flow` set (+1 north,
  // -1 south) a crack's latitude only ever moves one way: it can zigzag sideways but never dips and climbs
  // back, which is what leaves a tooth of rock hanging in mid-air.
  const zMonotone = (a, b, flow) => { let prev = a[2];
    for (const t of [0.25, 0.5, 0.75, 1]) { const z = norm(add(scale(a, 1 - t), b, t))[2]; if ((z - prev) * flow < 0) return false; prev = z; }
    return true; };
  const bolt = (start, heading, nseg, len, zig, flow = 0, stayInHalf = false) => {
    let pt = norm(start), base = norm(add(heading, pt, -dot(heading, pt))), sign = rng() < 0.5 ? -1 : 1;
    const pts = [pt], z0 = pt[2];
    for (let i = 0; i < nseg; i++) {
      let d = rot(base, pt, sign * rng.range(zig * 0.7, zig * 1.3)); sign = -sign;
      const L = rng.range(len * 0.8, len * 1.2), step = (dir) => norm(add(scale(pt, Math.cos(L)), dir, Math.sin(L)));
      let np = step(d);
      // Printed dome-up, a crack's upper wall is a ceiling unless the crack runs steeply enough.
      // The wall is the plane through the centre and the segment, so its tilt is the z part of p x np.
      const ok = (q) => (lim >= 0.999 || Math.abs(norm(cross(pt, q))[2]) <= lim) && (!flow || zMonotone(pt, q, flow));
      if (!ok(np)) {
        if (Math.abs(pt[2]) > 0.995) { if (flow) break; } else {
          const e = norm(cross([0, 0, 1], pt)), m = cross(pt, e), sa = flow || (dot(d, m) < 0 ? -1 : 1), sb = dot(d, e) < 0 ? -1 : 1;
          let a = Math.atan2(Math.abs(dot(d, e)), dot(d, m) * sa); if (flow) a = Math.min(a, FLOW_MAX);
          for (; a > -0.005; a -= 0.01) { d = add(scale(m, sa * Math.cos(Math.max(0, a))), e, sb * Math.sin(Math.max(0, a))); np = step(d); if (ok(np)) break; }
          if (!ok(np)) break;
        }
      }
      if (stayInHalf && Math.sign(np[2]) !== Math.sign(z0)) break;
      if (flow) {   // stop before running over the far pole, and drift the general heading toward the flow
        if (Math.sign(np[2]) !== Math.sign(z0) && Math.abs(np[2]) > 0.93) break;
        const e = norm(cross([0, 0, 1], np)), m = cross(np, e);
        base = norm(add(scale(rot(base, norm(cross(pt, np)), L), 0.7), m, 0.3 * flow));
        pt = np; base = norm(add(base, pt, -dot(base, pt))); pts.push(pt); continue;
      }
      base = rot(base, norm(cross(pt, np)), L); pt = np; base = norm(add(base, pt, -dot(base, pt))); pts.push(pt);
    }
    return pts;
  };
  const taper = (n, both) => Array.from({ length: n }, (_, k) => {
    let w = Math.min(1, 0.25 + 0.75 * (n - 1 - k) / 1.3); if (both) w = Math.min(w, 0.45 + 0.55 * k);
    return Math.max(0.08, w); });
  // spread the starting points evenly, then spin the whole arrangement at random
  const ax = rng.dir(), ang = rng.range(0, Math.PI * 2), ax2 = rng.dir(), ang2 = rng.range(0, Math.PI * 2);
  const all = [], NB = Math.round(p.boltCount);
  for (let i = 0; i < NB; i++) {
    const phi = Math.acos(1 - 2 * (i + 0.5) / NB), th = Math.PI * (1 + Math.sqrt(5)) * (i + 0.5);
    const s = rot(rot([Math.cos(th) * Math.sin(phi), Math.sin(th) * Math.sin(phi), Math.cos(phi)], ax, ang), ax2, ang2);
    const flow = p.supportFree ? (s[2] > 0 ? -1 : 1) : 0, me = all.length;
    const pts = bolt(s, cross(s, rng.dir()), Math.max(2, Math.round(p.boltSegs + rng.range(-1.5, 1.5))), p.segLen, p.zig, flow);
    if (pts.length < 2) continue;
    const w = taper(pts.length, true); all.push({ pts, w, parent: -1 });
    const nf = Math.floor(p.forks) + (rng() < p.forks % 1 ? 1 : 0);
    for (let f = 0; f < nf && pts.length > 2; f++) {
      const i2 = rng.int(1, pts.length - 2), q = pts[i2];
      let fwd = norm(add(pts[i2 + 1], pts[i2 - 1], -1)); fwd = norm(add(fwd, q, -dot(fwd, q)));
      // a fork branches downward (toward the equator) so the wedge between it and the main crack sits point-up
      const fp = bolt(q, rot(fwd, q, (rng() < 0.5 ? -1 : 1) * rng.range(0.6, 1.1)),
        Math.max(1, Math.round(p.forkSegs + rng.range(-1, 1))), p.segLen * 0.7, p.zig, p.supportFree ? (q[2] > 0 ? -1 : 1) : 0, !!p.supportFree);
      if (fp.length >= 2) all.push({ pts: fp, w: taper(fp.length, false).map(x => x * w[i2] * 0.7), parent: me });
    }
  }
  // Prune on a lat/long grid: a bolt stops before it would fence off a loose chip in either half.
  const NLAT = 180, NLON = 360, mask = new Uint8Array(NLAT * NLON), G = new Float32Array(NLAT * NLON * 3);
  for (let i = 0; i < NLAT; i++) for (let j = 0; j < NLON; j++) {
    const la = (i + 0.5 - 90) * Math.PI / 180, lo = j * Math.PI / 180;
    G.set([Math.cos(la) * Math.cos(lo), Math.cos(la) * Math.sin(lo), Math.sin(la)], (i * NLON + j) * 3); }
  const owner = new Int32Array(NLAT * NLON).fill(-1);
  const segCells = (a, b, hw, me, allowed) => { const d = add(b, a, -1), dd = dot(d, d), cells = []; let hit = -1;
    for (let c = 0; c < NLAT * NLON; c++) {
      const x = G[c * 3] - a[0], y = G[c * 3 + 1] - a[1], z = G[c * 3 + 2] - a[2];
      let t = (x * d[0] + y * d[1] + z * d[2]) / dd; t = t < 0 ? 0 : t > 1 ? 1 : t;
      if (Math.hypot(x - t * d[0], y - t * d[1], z - t * d[2]) >= hw) continue;
      if (!mask[c]) cells.push(c); else if (owner[c] !== me && owner[c] !== allowed) hit = owner[c]; }
    return { cells, hit }; };
  const seen = new Int32Array(NLAT * NLON); let stamp = 0; const stack = new Int32Array(NLAT * NLON);
  const connected = () => {
    for (const [i0, i1] of [[90, 180], [0, 90]]) {
      stamp++; let comps = 0;
      for (let i = i0; i < i1; i++) for (let j = 0; j < NLON; j++) {
        const c0 = i * NLON + j; if (mask[c0] || seen[c0] === stamp) continue;
        if (++comps > 1) return false;
        let sp = 0; stack[sp++] = c0; seen[c0] = stamp;
        while (sp) { const c = stack[--sp], ci = (c / NLON) | 0, cj = c % NLON;
          const nb = [ci * NLON + (cj + 1) % NLON, ci * NLON + (cj + NLON - 1) % NLON, ci + 1 < i1 ? c + NLON : -1, ci - 1 >= i0 ? c - NLON : -1];
          for (const n of nb) if (n >= 0 && !mask[n] && seen[n] !== stamp) { seen[n] = stamp; stack[sp++] = n; } }
      }
    }
    return true;
  };
  const kept = [], crossings = new Set(), keptLen = new Map();
  all.forEach(({ pts, w, parent }, me) => {
    const kp = [pts[0]], kw = [w[0]];
    for (let i = 0; i < pts.length - 1; i++) {
      const { cells, hit } = segCells(pts[i], pts[i + 1], 0.5 * 1.25 * p.boltWidth * Math.max(w[i], w[i + 1]) / R + 0.012, me, i === 0 ? parent : -2);
      if (hit >= 0 && p.supportFree) break;          // crossing another crack leaves a wedge hanging point-down
      for (const c of cells) { mask[c] = 1; owner[c] = me; }
      if (!connected()) { for (const c of cells) { mask[c] = 0; owner[c] = -1; } break; }
      if (hit >= 0) crossings.add(Math.min(me, hit) + ':' + Math.max(me, hit));
      kp.push(pts[i + 1]); kw.push(w[i + 1]);
    }
    if (kp.length >= 2) { kw[kw.length - 1] = Math.min(kw[kw.length - 1], 0.1); kept.push({ pts: kp, w: kw, parent, me }); keptLen.set(me, kp.length); }
  });
  // Spots that will start in mid-air when printed: a crack that dips and climbs back (a V), a fork that
  // branches upward, and two cracks crossing. Heights are |z| because each half prints from the equator.
  const onBed = 0.6 / R; let spots = crossings.size;
  for (const { pts, parent } of kept) {
    for (let i = 1; i < pts.length - 1; i++) { const z = Math.abs(pts[i][2]);
      if (z > onBed && z < Math.abs(pts[i - 1][2]) && z < Math.abs(pts[i + 1][2]) && Math.sign(pts[i - 1][2]) === Math.sign(pts[i + 1][2])) spots++; }
    if (parent >= 0 && keptLen.has(parent) && Math.abs(pts[1][2]) > Math.abs(pts[0][2]) && Math.sign(pts[1][2]) === Math.sign(pts[0][2])) spots++;
  }
  // alignment key goes where the equator is clearest of bolts
  const clear = new Uint8Array(NLON);
  for (let j = 0; j < NLON; j++) { clear[j] = 1; for (let i = 84; i < 96; i++) if (mask[i * NLON + j]) clear[j] = 0; }
  let bestJ = 0, bestD = -1;
  for (let j = 0; j < NLON; j++) { let d = 0; while (d < 180 && clear[(j + d) % NLON] && clear[(j - d + NLON * 2) % NLON]) d++;
    if (d > bestD) { bestD = d; bestJ = j; } }
  const segs = [];
  for (const { pts, w } of kept) for (let i = 0; i < pts.length - 1; i++) {
    const a = pts[i], b = pts[i + 1], d = add(b, a, -1);
    segs.push([a[0], a[1], a[2], d[0], d[1], d[2], dot(d, d), 0.5 * p.boltWidth * w[i] / R, 0.5 * p.boltWidth * (w[i + 1] - w[i]) / R]);
  }
  return { segs, count: kept.length, spots, keyLon: bestJ * Math.PI / 180 };
}
// distance (in radians, roughly) from each direction to the nearest crack edge; negative inside a crack
function boltDistance(verts, segs) {
  const n = verts.length / 3, out = new Float32Array(n).fill(9);
  for (const [ax, ay, az, dx, dy, dz, dd, h0, h1] of segs)
    for (let i = 0; i < n; i++) {
      const x = verts[i * 3] - ax, y = verts[i * 3 + 1] - ay, z = verts[i * 3 + 2] - az;
      let t = (x * dx + y * dy + z * dz) / dd; t = t < 0 ? 0 : t > 1 ? 1 : t;
      const ex = x - t * dx, ey = y - t * dy, ez = z - t * dz, v = Math.sqrt(ex * ex + ey * ey + ez * ez) - (h0 + t * h1);
      if (v < out[i]) out[i] = v;
    }
  return out;
}

// ---------------------------------------------------------------- radius functions
// Inner domes: a sphere up to a 50 degree overhang, then a cone, then a small flat top (prints unsupported).
function cav(sn, r) {
  sn = Math.abs(sn); if (sn <= SIN_TH) return r;
  const cs = Math.sqrt(1 - sn * sn);
  return Math.min((r / SIN_TH) * TAN_TH / (cs + sn * TAN_TH), T_RATIO * r / sn);
}
function rockSurface(p, R) {
  const rng = mulberry(p.rockSeed * 104729 + 7);
  const lumps = Array.from({ length: 10 }, () => [...rng.dir(), rng.range(-1, 1) * p.lumpy * R, rng.range(0.5, 1.1)]);
  const waves = [];
  for (const [freq, amp, n] of [[5, .016, 10], [11, .010, 14], [24, .006, 18], [50, .0035, 22], [100, .0018, 26]])
    for (let i = 0; i < n; i++) { const k = scale(rng.dir(), freq * rng.range(0.7, 1.3));
      waves.push([k[0], k[1], k[2], rng.range(0, Math.PI * 2), amp * R * p.rough / Math.sqrt(n / 2)]); }
  const craters = [];
  for (const [cnt, s0, s1, d0, d1] of [[4, .20, .28, .050, .065], [12, .09, .15, .028, .042], [34, .04, .07, .014, .022], [70, .018, .032, .007, .012]])
    for (let i = 0, n = Math.round(cnt * p.craters); i < n; i++) {
      const d = rng.dir(), s = rng.range(s0, s1), dep = rng.range(d0, d1) * R * p.craterDepth;
      craters.push([d[0], d[1], d[2], s, dep, Math.cos(Math.min(3.1, s * 1.7))]); }
  const margin = 0.055 * R * Math.max(0.3, Math.min(1.5, Math.max(p.rough, p.craterDepth)));
  const Rcav = R - p.rockThick, bev = Math.max(1e-4, p.bevel / R);
  // The thickness floor follows a smooth dome (a spheroid through the cavity's equator and the rim of its
  // flat ceiling) rather than the cavity itself, so it never presses the top of the rock into a flat plateau.
  const rimR = (1 / SIN_TH - T_RATIO) * TAN_TH * Rcav, capH = T_RATIO * Rcav;
  const domeB = capH / Math.sqrt(1 - (rimR / Rcav) ** 2), ia2 = 1 / (Rcav * Rcav), ib2 = 1 / (domeB * domeB);
  const dome = (z) => Math.max(cav(z, Rcav), 1 / Math.sqrt((1 - z * z) * ia2 + z * z * ib2));
  return (x, y, z, rIn, d) => {
    const base = cav(z, Rcav);
    let r = R * (1 + 0.05 * z * z);
    for (const [lx, ly, lz, a, s] of lumps) { const an = Math.acos(Math.max(-1, Math.min(1, x * lx + y * ly + z * lz))) / s; r += a * Math.exp(-an * an); }
    r = Math.max(r, dome(z) + MIN_WALL + margin);
    for (const [kx, ky, kz, ph, a] of waves) r += a * Math.sin(x * kx + y * ky + z * kz + ph);
    for (const [cx, cy, cz, s, dep, cmin] of craters) {
      const c = x * cx + y * cy + z * cz; if (c < cmin) continue;
      const q = Math.acos(Math.min(1, c)) / s;
      if (q < 1) r += dep * (q * q - 1) * (1 - 0.25 * q * q);
      const e = (q - 1.02) / 0.22; r += 0.28 * dep * Math.exp(-e * e);
    }
    r = Math.max(r, rIn + MIN_WALL);
    if (p.bevel > 0.01) { const lip = base + p.crackDepth;
      if (r > lip) { const t = Math.max(0, Math.min(1, d / bev)); r = lip + (r - lip) * t * t * (3 - 2 * t); } }
    return Math.max(r, rIn + 0.8);
  };
}

// ---------------------------------------------------------------- parts
function shell(dom, rOut, rIn) {
  const { verts, tris } = dom, n = verts.length / 3;
  const po = new Float32Array(n * 3), pi = new Float32Array(n * 3);
  for (let i = 0; i < n; i++) for (let j = 0; j < 3; j++) { po[i * 3 + j] = verts[i * 3 + j] * rOut[i]; pi[i * 3 + j] = verts[i * 3 + j] * rIn[i]; }
  const edges = new Set();
  for (let i = 0; i < tris.length; i += 3) for (let e = 0; e < 3; e++) edges.add(tris[i + e] * n + tris[i + (e + 1) % 3]);
  const w = [];
  for (let i = 0; i < tris.length; i += 3) for (let e = 0; e < 3; e++) {
    const a = tris[i + e], b = tris[i + (e + 1) % 3]; if (edges.has(b * n + a)) continue;
    const A = a * 3, B = b * 3;
    w.push(pi[A], pi[A + 1], pi[A + 2], pi[B], pi[B + 1], pi[B + 2], po[B], po[B + 1], po[B + 2],
      pi[A], pi[A + 1], pi[A + 2], po[B], po[B + 1], po[B + 2], po[A], po[A + 1], po[A + 2]);
  }
  const inv = new Uint32Array(tris.length);
  for (let i = 0; i < tris.length; i += 3) { inv[i] = tris[i]; inv[i + 1] = tris[i + 2]; inv[i + 2] = tris[i + 1]; }
  return { outer: { pos: po, idx: tris }, inner: { pos: pi, idx: inv }, walls: new Float32Array(w) };
}
function eachTri(g, fn) {
  for (const s of [g.outer, g.inner]) for (let i = 0; i < s.idx.length; i += 3) fn(s.pos, s.idx[i] * 3, s.idx[i + 1] * 3, s.idx[i + 2] * 3);
  for (let i = 0; i < g.walls.length; i += 9) fn(g.walls, i, i + 3, i + 6);
}
function measure(g) {
  let vol = 0, n = 0; const lo = [1e9, 1e9, 1e9], hi = [-1e9, -1e9, -1e9];
  eachTri(g, (p, a, b, c) => { n++;
    vol += (p[a] * (p[b + 1] * p[c + 2] - p[b + 2] * p[c + 1]) - p[a + 1] * (p[b] * p[c + 2] - p[b + 2] * p[c]) + p[a + 2] * (p[b] * p[c + 1] - p[b + 1] * p[c])) / 6; });
  for (let i = 0; i < g.outer.pos.length; i++) { const j = i % 3, v = g.outer.pos[i]; if (v < lo[j]) lo[j] = v; if (v > hi[j]) hi[j] = v; }
  return { volume: vol, tris: n, lo, hi };
}

export const LAYERS = [
  { id: 'rock', file: '1_rock', label: 'Rock' }, { id: 'red', file: '2_dark_red', label: 'Dark red' },
  { id: 'orange', file: '3_orange', label: 'Orange' }, { id: 'yellow', file: '4_yellow_core', label: 'Yellow core' }];

export function generate(params, detail = 6, innerDetail = Math.min(detail, 6)) {
  const p = { ...DEFAULTS, ...params }, R = p.size / 2, Rcav = R - p.rockThick;
  const bolts = makeBolts(p, R), surf = rockSurface(p, R);
  const r1 = Rcav - p.clearance, r2 = r1 - p.shell - p.clearance, r3 = r2 - p.shell - p.clearance;
  const key = (x, y, z, shrink, r) => {
    let dl = Math.atan2(y, x) - bolts.keyLon; dl = Math.atan2(Math.sin(dl), Math.cos(dl));
    return Math.abs(dl) * r < KEY_W - shrink && Math.abs(z) * r < KEY_H - shrink;
  };
  // How far each tab or notch is shrunk from KEY_W (bigger = narrower): rock notch, red tab, red notch,
  // orange tab, orange notch, yellow tab. Each tab is keySlack narrower than the notch it sits in.
  const S = p.keySlack, SH = S > 0 ? [-0.8] : [-0.8, KEY_M, 2 * KEY_M, 3 * KEY_M, 4 * KEY_M, 5 * KEY_M];
  // The rock is built on a finer mesh than the shells, so the red tab gets 0.2 mm extra to clear its notch's edges.
  if (S > 0) for (let i = 1; i < 6; i++) SH.push(SH[i - 1] + (i === 1 ? S + 0.2 : i % 2 ? S : 0.5));
  const parts = []; let removed = 0;
  for (const top of [true, false]) {
    const cutFor = (extra, hemi = hemisphere(innerDetail, top), d = boltDistance(hemi.verts, bolts.segs), band = 0) => { const s = new Float32Array(d.length);
      for (let i = 0; i < s.length; i++) s[i] = band > 0 ? Math.max(d[i] + extra, band - Math.abs(hemi.verts[i * 3 + 2])) : d[i] + extra;
      const r = largestPiece(clip(hemi, s)); removed += r.removed; return r.mesh; };
    const build = (dom, fOut, fIn) => { const n = dom.verts.length / 3, o = new Float32Array(n), q = new Float32Array(n), v = dom.verts;
      for (let i = 0; i < n; i++) { q[i] = fIn(v[i * 3], v[i * 3 + 1], v[i * 3 + 2], i); o[i] = fOut(v[i * 3], v[i * 3 + 1], v[i * 3 + 2], q[i], i); }
      return shell(dom, o, q); };
    const rockDom = cutFor(0, hemisphere(detail, top)), dRock = boltDistance(rockDom.verts, bolts.segs);
    const geoms = [
      build(rockDom, (x, y, z, rIn, i) => surf(x, y, z, rIn, Math.max(0, dRock[i])), (x, y, z) => cav(z, Rcav) + (key(x, y, z, SH[0], Rcav) ? KEY_NOTCH : 0)),
      build(cutFor(p.edgeStep / R, undefined, undefined, p.band / r1), (x, y, z) => cav(z, r1) + (key(x, y, z, SH[1], Rcav) ? KEY_RIB : 0), (x, y, z) => cav(z, r1 - p.shell) + (key(x, y, z, SH[2], Rcav) ? KEY_NOTCH : 0)),
      build(cutFor(2 * p.edgeStep / R, undefined, undefined, p.band / r2), (x, y, z) => cav(z, r2) + (key(x, y, z, SH[3], Rcav) ? KEY_RIB : 0), (x, y, z) => cav(z, r2 - p.shell) + (key(x, y, z, SH[4], Rcav) ? KEY_NOTCH : 0)),
      build(hemisphere(innerDetail, top), (x, y, z) => cav(z, r3) + (key(x, y, z, SH[5], Rcav) ? KEY_RIB : 0), (x, y, z) => cav(z, r3 - 2.4)),
    ];
    geoms.forEach((geom, i) => parts.push({ ...LAYERS[i], layer: i, top, geom, ...measure(geom) }));
  }
  const lo = [0, 1, 2].map(j => Math.min(...parts.filter(q => q.layer === 0).map(q => q.lo[j])));
  const hi = [0, 1, 2].map(j => Math.max(...parts.filter(q => q.layer === 0).map(q => q.hi[j])));
  return { parts, params: p, info: { bolts: bolts.count, supportSpots: bolts.spots, chipsRemoved: removed, extents: [0, 1, 2].map(j => hi[j] - lo[j]),
    bridge: 2 * (1 / SIN_TH - T_RATIO) * TAN_TH * Rcav } };
}

// ---------------------------------------------------------------- export
// Binary STL, turned so the flat equator face sits on the build plate.
export function toSTL(part) {
  const buf = new ArrayBuffer(84 + part.tris * 50), dv = new DataView(buf); dv.setUint32(80, part.tris, true);
  let o = 84; const f = part.top ? 1 : -1;
  eachTri(part.geom, (p, a, b, c) => {
    const A = [p[a], f * p[a + 1], f * p[a + 2]], B = [p[b], f * p[b + 1], f * p[b + 2]], C = [p[c], f * p[c + 1], f * p[c + 2]];
    const n = norm(cross(add(B, A, -1), add(C, A, -1)));
    for (const v of [n, A, B, C]) for (let j = 0; j < 3; j++) { dv.setFloat32(o, v[j], true); o += 4; }
    o += 2;
  });
  return new Uint8Array(buf);
}
// Minimal ZIP writer (stored, no compression).
export function zip(files) {
  const crcT = new Uint32Array(256).map((_, n) => { for (let k = 0; k < 8; k++) n = n & 1 ? 0xEDB88320 ^ (n >>> 1) : n >>> 1; return n >>> 0; });
  const crc = (u8) => { let c = ~0; for (let i = 0; i < u8.length; i++) c = crcT[(c ^ u8[i]) & 255] ^ (c >>> 8); return ~c >>> 0; };
  const enc = new TextEncoder(), chunks = [], central = []; let off = 0;
  for (const { name, data } of files) {
    const nm = enc.encode(name), c = crc(data), h = new DataView(new ArrayBuffer(30));
    h.setUint32(0, 0x04034b50, true); h.setUint16(4, 20, true); h.setUint32(14, c, true);
    h.setUint32(18, data.length, true); h.setUint32(22, data.length, true); h.setUint16(26, nm.length, true);
    chunks.push(new Uint8Array(h.buffer), nm, data);
    const e = new DataView(new ArrayBuffer(46));
    e.setUint32(0, 0x02014b50, true); e.setUint16(4, 20, true); e.setUint16(6, 20, true); e.setUint32(16, c, true);
    e.setUint32(20, data.length, true); e.setUint32(24, data.length, true); e.setUint16(28, nm.length, true); e.setUint32(42, off, true);
    central.push(new Uint8Array(e.buffer), nm); off += 30 + nm.length + data.length;
  }
  const cs = central.reduce((s, c) => s + c.length, 0), end = new DataView(new ArrayBuffer(22));
  end.setUint32(0, 0x06054b50, true); end.setUint16(8, files.length, true); end.setUint16(10, files.length, true);
  end.setUint32(12, cs, true); end.setUint32(16, off, true);
  return new Blob([...chunks, ...central, new Uint8Array(end.buffer)], { type: 'application/zip' });
}
export function readme(res, code = '') {
  const p = res.params, e = res.info.extents.map(v => v.toFixed(0)).join(' x ');
  return `LAYERED METEOR - about ${e} mm - made with the Meteor forge page

Print each part flat face down, supports OFF, one colour per part (no AMS needed).
  1_rock_top / _bottom          rock colour
  2_dark_red_top / _bottom      dark red   (${p.shell} mm shell)
  3_orange_top / _bottom        orange     (${p.shell} mm shell)
  4_yellow_core_top / _bottom   yellow     (hollow)

Inside, each dome steepens to a 50 degree overhang and ends in a flat bridge about
${res.info.bridge.toFixed(0)} mm across. Those faces are hidden once assembled.
0.2 mm layers or finer. Print at 100% scale: the ${p.clearance} mm fit is built in.

Assembly: every layer has a small tab at the equator that sits in a notch in the layer
around it, so the cracks line up. Nest yellow -> orange -> dark red -> rock for each half,
then glue the two rock halves together.

Meteor code: ${code}   (paste it into Meteor forge to rebuild this exact meteor)
Settings: ${JSON.stringify(params_only(p))}
`;
}
const params_only = (p) => Object.fromEntries(Object.keys(DEFAULTS).map(k => [k, p[k]]));
