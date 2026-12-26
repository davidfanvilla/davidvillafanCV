// Seguimiento de la cámara: mide cuánto se movió el teléfono mirando solo el fondo (sin la persona).
// Así el fondo aprendido se mantiene "pegado" al mundo real aunque sostengas el teléfono en la mano.
//
// Devuelve H: homografía  lienzo del fondo → cuadro actual  (ambos en píxeles de la imagen pequeña).
// JavaScript puro, sin DOM: se puede probar en Node.
//
// Idea: un mapa de puntos fijos del fondo (esquinas), cada uno con su recorte de imagen. En cada cuadro
// se busca cada recorte (Lucas-Kanade) y con todos los que coinciden se calcula la homografía de forma
// robusta. Como siempre se compara contra el recorte original, el error no se acumula.

const R = 5, N = 2 * R + 1, NN = N * N;       // recorte de 11x11
const CELL = 14;                              // una esquina por cada celda de 14 px
const MAX_POINTS = 420;                       // tope del mapa completo
const MAX_ACTIVE = 130;                       // tope de puntos buscados por cuadro
const RIGID = 5, SIDE = 0.5;                  // peso del modelo físico frente a los puntos medidos

// ---------- Álgebra 3x3 (arreglos de 9, por filas) ----------
export const IDENTITY = () => new Float64Array([1, 0, 0, 0, 1, 0, 0, 0, 1]);
export function mul3(a, b) {
  const o = new Float64Array(9);
  for (let r = 0; r < 3; r++) for (let c = 0; c < 3; c++) o[r * 3 + c] = a[r * 3] * b[c] + a[r * 3 + 1] * b[3 + c] + a[r * 3 + 2] * b[6 + c];
  return norm3(o);
}
export function norm3(m) { const k = 1 / m[8]; for (let i = 0; i < 9; i++) m[i] *= k; return m; }
export function inv3(m) {
  const [a, b, c, d, e, f, g, h, i] = m;
  const A = e * i - f * h, B = f * g - d * i, C = d * h - e * g, det = a * A + b * B + c * C;
  return norm3(new Float64Array([A / det, (c * h - b * i) / det, (b * f - c * e) / det, B / det, (a * i - c * g) / det, (c * d - a * f) / det, C / det, (b * g - a * h) / det, (a * e - b * d) / det]));
}

// ---------- Niveles de imagen ----------
class Level {
  constructor(w, h) { this.w = w; this.h = h; this.d = new Float32Array(w * h); }
}
function blur3(src, dst, tmp, w, h) {         // binomial [1 2 1]/4 en cada eje
  for (let y = 0; y < h; y++) {
    const r = y * w;
    tmp[r] = (3 * src[r] + src[r + 1]) * 0.25;
    for (let x = 1; x < w - 1; x++) tmp[r + x] = (src[r + x - 1] + 2 * src[r + x] + src[r + x + 1]) * 0.25;
    tmp[r + w - 1] = (3 * src[r + w - 1] + src[r + w - 2]) * 0.25;
  }
  for (let y = 0; y < h; y++) {
    const r = y * w, a = y > 0 ? r - w : r, b = y < h - 1 ? r + w : r;
    for (let x = 0; x < w; x++) dst[r + x] = (tmp[a + x] + 2 * tmp[r + x] + tmp[b + x]) * 0.25;
  }
}
function half(src, sw, dst, w, h) {
  for (let y = 0; y < h; y++) {
    const a = 2 * y * sw, r = y * w;
    for (let x = 0; x < w; x++) { const i = a + 2 * x; dst[r + x] = (src[i] + src[i + 1] + src[i + sw] + src[i + sw + 1]) * 0.25; }
  }
}
function halfMax(src, sw, dst, w, h) {
  for (let y = 0; y < h; y++) {
    const a = 2 * y * sw, r = y * w;
    for (let x = 0; x < w; x++) { const i = a + 2 * x; dst[r + x] = src[i] | src[i + 1] | src[i + sw] | src[i + sw + 1]; }
  }
}

export class CameraTracker {
  constructor(w, h) {
    this.w = w; this.h = h;
    this.cx = w / 2; this.cy = h / 2; this.s = Math.max(w, h) / 2;
    this.tmp = new Float32Array(w * h);
    const mk = () => { const l = []; for (let k = 0, a = w, b = h; k < 4; k++, a >>= 1, b >>= 1) l.push(new Level(a, b)); return l; };
    this.cur = mk(); this.prev = mk();
    const mkB = () => this.cur.map((l) => new Uint8Array(l.w * l.h));
    this.bCur = mkB(); this.bPrev = mkB();
    this.gw = Math.ceil(w / CELL); this.gh = Math.ceil(h / CELL);
    this.occ = new Uint8Array(this.gw * this.gh);
    this.pI = new Float32Array(NN);
    this.reset();
  }

  reset() {
    this.H = IDENTITY();        // última estimación buena
    this.pose = IDENTITY();     // la del cuadro actual (aproximada si no se pudo medir bien)
    this.out = IDENTITY();      // la que se usa para dibujar (con bloqueo cuando la cámara está quieta)
    this.points = [];
    this.frames = 0; this.lost = 0; this.inliers = 0; this.speed = 0; this.seed = 1;
    this.locked = false; this.still = 0; this.away = 0; this.anchor = IDENTITY();
    this.ok = true; this.textured = true;
    // Modelo físico: focal (se calibra sola), desplazamiento lateral y origen del lienzo respecto a la primera vista
    this.f = 1.8; this.fxx = 0.03; this.fxy = 0.03 / (1.8 * 1.8); this.side = [0, 0]; this.base = IDENTITY();
  }

  // Cambia el origen del lienzo: el mapa y las poses pasan a las nuevas coordenadas (X' = T·X)
  rebase(T) {
    const Ti = inv3(T);
    for (const p of this.points) {
      const w = T[6] * p.X + T[7] * p.Y + T[8], X = (T[0] * p.X + T[1] * p.Y + T[2]) / w, Y = (T[3] * p.X + T[4] * p.Y + T[5]) / w;
      p.X = X; p.Y = Y; p.Hk = mul3(p.Hk, Ti);
    }
    this.H = mul3(this.H, Ti); this.pose = mul3(this.pose, Ti); this.out = mul3(this.out, Ti); this.anchor = mul3(this.anchor, Ti);
    this.base = mul3(T, this.base);
    if (this.shift(IDENTITY(), this.pose) < 0.01) { this.base = IDENTITY(); this.side = [0, 0]; }   // el origen es la vista actual
  }

  // Una cámara en la mano solo puede girar (de ahí sale la perspectiva), acercarse y correrse un poco. Separa
  // el giro de T y devuelve cuánto se aparta el resto: [estiramiento, cizalla, corrimiento x, corrimiento y]
  physical(T) {
    const f = this.f, a = T[6] / T[8], b = T[7] / T[8], n = Math.hypot(1, f * a, f * b), x = f * a / n, y = f * b / n, z = 1 / n, c = 1 / (1 + z);
    const r0 = 1 - x * x * c, r1 = -x * y * c, r4 = 1 - y * y * c, k = 1 / (n * T[8]);
    return [
      (T[0] * r0 + T[1] * r1 - T[2] * x / f - T[3] * r1 - T[4] * r4 + T[5] * y / f) * k,
      (T[0] * r1 + T[1] * r4 - T[2] * y / f + T[3] * r0 + T[4] * r1 - T[5] * x / f) * k,
      (T[0] * x * f + T[1] * y * f + T[2] * z) * k, (T[3] * x * f + T[4] * y * f + T[5] * z) * k,
    ];
  }

  // El cuadro actual en gris, ligeramente suavizado
  get image() { return this.cur[0].d; }

  rand() { this.seed = (this.seed * 16807) % 2147483647; return this.seed / 2147483647; }

  // gray: imagen pequeña en gris · blocked: 1 donde hay persona (o no se puede confiar) · empty: cuadro sin nadie
  update(gray, blocked, empty = false) {
    this.empty = empty;
    const { w, h } = this;
    // "prev" es siempre el último cuadro bien ubicado: si uno falla, el siguiente se compara contra ese
    if (this.ok) { [this.cur, this.prev] = [this.prev, this.cur]; [this.bCur, this.bPrev] = [this.bPrev, this.bCur]; }
    blur3(gray, this.cur[0].d, this.tmp, w, h);
    this.bCur[0].set(blocked);
    for (let k = 1; k < 4; k++) {
      const a = this.cur[k - 1], b = this.cur[k];
      half(a.d, a.w, b.d, b.w, b.h); halfMax(this.bCur[k - 1], a.w, this.bCur[k], b.w, b.h);
    }
    if (this.frames++ === 0) { this.addPoints(); return this.out; }

    // 1) Predicción: desplazamiento global respecto al último cuadro bueno
    const t = this.coarseShift(), pred = mul3(new Float64Array([1, 0, t.x, 0, 1, t.y, 0, 0, 1]), this.H);

    // 2) Buscar los puntos del mapa y calcular la homografía (se queda la partida que más puntos explique)
    let fit = this.solve(pred, false);
    if (!(fit.ok && fit.n >= 14) && (t.x || t.y)) { const b = this.solve(this.H, false); if (b.ok && (!fit.ok || b.n > fit.n)) fit = b; }
    if (fit.ok) fit = this.solve(fit.H, true);                        // segunda vuelta, ya bien encaminada
    this.ok = fit.ok || !this.textured; this.inliers = fit.n;
    const pose = fit.ok ? fit.H : this.textured && t.sure ? pred : this.H;
    this.speed = this.shift(this.pose, pose); this.pose = pose;
    if (fit.ok) {
      // 3) Mantener el mapa al día
      this.H = pose; this.lost = 0; this.prune(); if (this.frames % 3 === 0) this.addPoints();
    } else if (!this.textured) { this.lost = 0; if (this.frames % 3 === 0) this.addPoints(); }  // pared lisa: no hay de dónde medir
    else this.lost++;
    this.lock(pose);
    return this.out;
  }

  // Con el teléfono apoyado, el ruido de medición haría temblar el fondo: se congela la pose
  lock(pose) {
    const d = this.shift(this.anchor, pose);
    if (this.locked) {
      if (d > 0.22) { if (++this.away > 2) { this.locked = false; this.still = 0; } } else this.away = 0;
      if (this.locked) { this.out = this.anchor; return; }
    }
    if (d < 0.14) this.still++;
    else { this.still = 0; this.anchor = pose; }
    if (this.still > 14) { this.locked = true; this.away = 0; this.out = this.anchor; } else this.out = pose;
  }

  // Desplazamiento medio (px) entre dos poses, en una rejilla 3x3 del cuadro
  shift(A, B) {
    const M = mul3(B, inv3(A)); let s = 0;
    for (let j = 0; j < 3; j++) for (let i = 0; i < 3; i++) {
      const x = i * this.w / 2, y = j * this.h / 2, q = M[6] * x + M[7] * y + M[8];
      s += Math.hypot((M[0] * x + M[1] * y + M[2]) / q - x, (M[3] * x + M[4] * y + M[5]) / q - y);
    }
    return s / 9;
  }

  // Búsqueda de traslación en miniatura (1/8 y luego 1/4), ignorando a la persona y el cambio de brillo
  coarseShift() {
    const search = (k, x0, y0, r) => {
      const A = this.prev[k], B = this.cur[k], ba = this.bPrev[k], bb = this.bCur[k], W = A.w, H = A.h;
      let best = Infinity, bx = x0, by = y0, n0 = 0; const E = new Map(), cand = [];
      for (let dy = y0 - r; dy <= y0 + r; dy++) for (let dx = x0 - r; dx <= x0 + r; dx++) {
        let n = 0, s = 0, q = 0;
        for (let y = Math.max(0, -dy); y < Math.min(H, H - dy); y++) for (let x = Math.max(0, -dx), i = y * W + x, j = (y + dy) * W + x + dx, e = Math.min(W, W - dx); x < e; x++, i++, j++) {
          if (ba[i] | bb[j]) continue;
          const d = B.d[j] - A.d[i]; n++; s += d; q += d * d;
        }
        if (dx === x0 && dy === y0) n0 = n;
        if (n < W * H * 0.05) continue;
        cand.push([dx, dy, n, (q - s * s / n) / n]);
      }
      for (const [dx, dy, n, e] of cand) {
        if (n < n0 * 0.6) continue;
        const v = e + 0.05 * (dx * dx + dy * dy); E.set(dy * 1000 + dx, v);
        if (v < best) { best = v; bx = dx; by = dy; }
      }
      const para = (a, b, c) => { const d = a - 2 * b + c; return d > 1e-6 && isFinite(d) ? Math.max(-0.5, Math.min(0.5, (a - c) / (2 * d))) : 0; };
      const g = (x, y) => E.get(y * 1000 + x) ?? Infinity;
      return { x: bx, y: by, gain: (g(0, 0) + 2) / (best + 2), fx: bx + para(g(bx - 1, by), best, g(bx + 1, by)), fy: by + para(g(bx, by - 1), best, g(bx, by + 1)) };
    };
    const a = search(3, 0, 0, 4), b = search(2, a.x * 2, a.y * 2, 2);
    return { x: b.fx * 4, y: b.fy * 4, sure: a.gain > 2 };
  }

  // Busca los puntos visibles partiendo de la pose dada y ajusta la homografía
  solve(H0, refine) {
    const { w, h, points } = this, vis = [];
    for (const p of points) {
      const q = H0[6] * p.X + H0[7] * p.Y + H0[8]; if (q < 0.2) continue;
      const x = (H0[0] * p.X + H0[1] * p.Y + H0[2]) / q, y = (H0[3] * p.X + H0[4] * p.Y + H0[5]) / q;
      p.seen = false; p.good = false;
      if (x < R + 3 || y < R + 3 || x > w - R - 4 || y > h - R - 4 || this.isBlocked(x, y)) continue;
      p.x = x; p.y = y; vis.push(p);
    }
    if (vis.length > MAX_ACTIVE) { vis.sort((a, b) => b.score - a.score); vis.length = MAX_ACTIVE; }
    const m = [];
    for (const p of vis) {
      p.seen = true;
      if (!refine && !this.align(p, H0, 1)) continue;
      if (!this.align(p, H0, 0)) continue;
      if (this.isBlocked(p.x, p.y)) { p.seen = false; continue; }
      m.push(p);
    }
    this.textured = vis.length >= 8;
    if (m.length < 8) return { ok: false, n: m.length, H: H0 };
    return this.fit(m, vis.length, H0);
  }

  isBlocked(x, y) {
    const b = this.bCur[0], w = this.w, h = this.h, r = R - 1;
    for (let j = -r; j <= r; j += r) for (let i = -r; i <= r; i += r) {
      const xx = Math.min(w - 1, Math.max(0, (x + i) | 0)), yy = Math.min(h - 1, Math.max(0, (y + j) | 0));
      if (b[yy * w + xx]) return true;
    }
    return false;
  }

  // Lucas-Kanade (composición inversa) de un recorte, con brillo y contraste libres
  align(p, H0, k) {
    const T = p.t[k], L = this.cur[k], W = L.w, D = L.d, I = this.pI, sc = 1 / (1 << k);
    if (!T) return true;
    // Cómo se deforma el recorte entre el cuadro donde se guardó y este (rotación, zoom)
    const M = mul3(H0, p.Hki), kx = p.kx, ky = p.ky, q = M[6] * kx + M[7] * ky + M[8];
    const ux = (M[0] * kx + M[1] * ky + M[2]) / q, uy = (M[3] * kx + M[4] * ky + M[5]) / q;
    const a = (M[0] - ux * M[6]) / q, b = (M[1] - ux * M[7]) / q, c = (M[3] - uy * M[6]) / q, d = (M[4] - uy * M[7]) / q;
    const off = k ? (sc - 1) / 2 : 0;                       // centro de píxel entre niveles
    let x = p.x * sc + off, y = p.y * sc + off;
    const x0 = x, y0 = y, lim = k ? 5 : 2.6, rx = (Math.abs(a) + Math.abs(b)) * R + 1.01, ry = (Math.abs(c) + Math.abs(d)) * R + 1.01;
    let zncc = 0;
    for (let it = 0; it < 8; it++) {
      if (x < rx || y < ry || x > W - 1 - rx || y > L.h - 1 - ry) return false;
      let mean = 0;
      for (let j = -R, i = 0; j <= R; j++) for (let ii = -R; ii <= R; ii++, i++) {
        const X = x + a * ii + b * j, Y = y + c * ii + d * j, xi = X | 0, yi = Y | 0, fx = X - xi, fy = Y - yi, o = yi * W + xi;
        const v = (D[o] * (1 - fx) + D[o + 1] * fx) * (1 - fy) + (D[o + W] * (1 - fx) + D[o + W + 1] * fx) * fy;
        I[i] = v; mean += v;
      }
      mean /= NN;
      let sTT = T.e, sIT = 0, sII = 0;
      for (let i = 0; i < NN; i++) { const v = I[i] - mean; I[i] = v; sIT += v * T.v[i]; sII += v * v; }
      zncc = sIT / Math.sqrt(sTT * sII + 1e-6);
      if (zncc < 0.25) return false;
      const g = sTT / Math.max(sIT, 1e-6);
      let bx = 0, by = 0;
      for (let i = 0; i < NN; i++) { const e = I[i] * g - T.v[i]; bx += e * T.gx[i]; by += e * T.gy[i]; }
      const du = T.i0 * bx + T.i1 * by, dv = T.i1 * bx + T.i2 * by;
      x -= a * du + b * dv; y -= c * du + d * dv;
      if (Math.abs(x - x0) > lim || Math.abs(y - y0) > lim) return false;
      if (du * du + dv * dv < 0.0004) break;
    }
    if (zncc < (k ? 0.6 : 0.8)) return false;
    if (p.edge) { const det = a * d - b * c, nx = (d * T.nx - c * T.ny) / det, ny = (a * T.ny - b * T.nx) / det, l = Math.hypot(nx, ny); p.nx = nx / l; p.ny = ny / l; }
    p.x = (x - off) / sc; p.y = (y - off) / sc; p.zncc = zncc;
    return true;
  }

  // Homografía robusta: consenso con semejanzas de 2 puntos y luego Gauss-Newton con pesos de Tukey
  fit(m, visible, H0) {
    const n = m.length, TH = 1.0;
    // Lo que se agregó con alguien en el cuadro puede ser su sombra, sus lentes o lo que lleva en la mano:
    // si se ven bastantes puntos de cuando no había nadie, mandan esos
    let sure = 0; for (const p of m) if (p.sure) sure++;
    for (const p of m) p.w = p.weight * (p.sure || sure < 14 ? 1 : 0.1);
    // Partida: la pose dada, o esa pose corregida con una semejanza que explique mejor los puntos
    const P = new Float64Array(n * 2), cor = [];
    for (let i = 0; i < n; i++) { const p = m[i], q = H0[6] * p.X + H0[7] * p.Y + H0[8]; P[i * 2] = (H0[0] * p.X + H0[1] * p.Y + H0[2]) / q; P[i * 2 + 1] = (H0[3] * p.X + H0[4] * p.Y + H0[5]) / q; if (!p.edge) cor.push(i); }
    const cost = (c, s, tx, ty, limit) => {
      let e = 0;
      for (let i = 0; i < n && e < limit; i++) {
        const p = m[i], u = P[i * 2], v = P[i * 2 + 1], dx = c * u - s * v + tx - p.x, dy = s * u + c * v + ty - p.y;
        if (p.edge) { const z = dx * p.nx + dy * p.ny; e += p.w * 0.5 * Math.min(TH, z * z); } else e += p.w * Math.min(TH, dx * dx + dy * dy);
      }
      return e;
    };
    let best = cost(1, 0, 0, 0, Infinity), H = H0;
    for (let it = 0; it < 70 && cor.length > 3; it++) {
      const i = cor[(this.rand() * cor.length) | 0], j = cor[(this.rand() * cor.length) | 0]; if (i === j) continue;
      const ux = P[i * 2], uy = P[i * 2 + 1], ax = P[j * 2] - ux, ay = P[j * 2 + 1] - uy, l = ax * ax + ay * ay; if (l < 400) continue;
      const bx = m[j].x - m[i].x, by = m[j].y - m[i].y, c = (ax * bx + ay * by) / l, s = (ax * by - ay * bx) / l;
      if (Math.abs(c - 1) > 0.25 || Math.abs(s) > 0.25) continue;
      const tx = m[i].x - c * ux + s * uy, ty = m[i].y - s * ux - c * uy, e = cost(c, s, tx, ty, best);
      if (e < best) { best = e; H = mul3(new Float64Array([c, -s, tx, s, c, ty, 0, 0, 1]), H0); }
    }
    // Gauss-Newton sobre los 8 parámetros, en coordenadas centradas y normalizadas
    const { cx, cy, s } = this, C = new Float64Array([s, 0, cx, 0, s, cy, 0, 0, 1]), Ci = inv3(C);
    // El desplazamiento del lienzo puede ser grande: se resuelve la corrección G sobre H (x = G·H·X)
    let G = IDENTITY(); const Hn = mul3(Ci, H), Q = mul3(mul3(Hn, this.base), C), total = () => { const T = new Float64Array(9); for (let r = 0; r < 3; r++) for (let c = 0; c < 3; c++) T[r * 3 + c] = G[r * 3] * Q[c] + G[r * 3 + 1] * Q[3 + c] + G[r * 3 + 2] * Q[6 + c]; return T; };
    for (let i = 0; i < n; i++) { const p = m[i], q = Hn[6] * p.X + Hn[7] * p.Y + Hn[8]; P[i * 2] = (Hn[0] * p.X + Hn[1] * p.Y + Hn[2]) / q; P[i * 2 + 1] = (Hn[3] * p.X + Hn[4] * p.Y + Hn[5]) / q; }
    const A = new Float64Array(72), r2 = new Float64Array(n), jx = new Float64Array(8), jy = new Float64Array(8);
    let c = 1.2;
    for (let it = 0; it < 9; it++) {
      A.fill(0);
      for (let i = 0; i < n; i++) {
        const u = P[i * 2], v = P[i * 2 + 1], q = G[6] * u + G[7] * v + 1, X = (G[0] * u + G[1] * v + G[2]) / q, Y = (G[3] * u + G[4] * v + G[5]) / q;
        const pt = m[i]; let ex = (X * s + cx) - pt.x, ey = (Y * s + cy) - pt.y, e2 = ex * ex + ey * ey;
        if (pt.edge) { ex = ex * pt.nx + ey * pt.ny; e2 = ex * ex; }
        r2[i] = e2;
        if (e2 > c * c) continue;
        const t = 1 - e2 / (c * c), wt = t * t * m[i].w, k = s / q;
        jx[0] = u * k; jx[1] = v * k; jx[2] = k; jx[3] = jx[4] = jx[5] = 0; jx[6] = -X * u * k; jx[7] = -X * v * k;
        jy[0] = jy[1] = jy[2] = 0; jy[3] = u * k; jy[4] = v * k; jy[5] = k; jy[6] = -Y * u * k; jy[7] = -Y * v * k;
        if (pt.edge) { for (let a = 0; a < 8; a++) { jx[a] = jx[a] * pt.nx + jy[a] * pt.ny; jy[a] = 0; } ey = 0; }
        for (let a = 0; a < 8; a++) {
          const wa = wt * jx[a], wb = wt * jy[a]; if (!wa && !wb) continue;
          for (let b = a; b < 8; b++) A[a * 9 + b] += wa * jx[b] + wb * jy[b];
          A[a * 9 + 8] -= wa * ex + wb * ey;
        }
      }
      for (let a = 0; a < 8; a++) for (let b = 0; b < a; b++) A[a * 9 + b] = A[b * 9 + a];
      // Además, el movimiento tiene que ser uno que una cámara en la mano pueda hacer: sin esto, cuando el
      // cuerpo tapa casi todo y solo queda una franja de fondo, la perspectiva se inventa y el fondo se corre
      const T = total(), r0 = this.physical(T), EPS = 1e-5, Jp = [];
      for (let a = 0; a < 8; a++) { const T2 = T.slice(), row = ((a / 3) | 0) * 3, col = (a % 3) * 3; for (let c = 0; c < 3; c++) T2[row + c] += EPS * Q[col + c]; Jp.push(this.physical(T2).map((v, i) => (v - r0[i]) / EPS)); }
      r0[2] -= this.side[0]; r0[3] -= this.side[1];
      for (let i = 0; i < 4; i++) { const k = s * s * (i < 2 ? RIGID : SIDE); for (let a = 0; a < 8; a++) { for (let b = 0; b < 8; b++) A[a * 9 + b] += k * Jp[a][i] * Jp[b][i]; A[a * 9 + 8] -= k * Jp[a][i] * r0[i]; } }
      const dlt = solve8(A); if (!dlt) return { ok: false, n: 0, H: H0 };
      let mx = 0;
      for (let a = 0; a < 8; a++) { G[a] += dlt[a]; mx = Math.max(mx, Math.abs(dlt[a])); }
      if (it > 0) { const o = r2.slice().sort(), med = Math.sqrt(o[n >> 1]); c = Math.max(0.3, Math.min(1.2, 4.2 * med)); }
      if (it > 2 && mx * s < 0.002) break;
    }
    const Hf = mul3(mul3(C, G), Hn);
    // ¿Es de fiar? Suficientes puntos de acuerdo y repartidos por el cuadro
    let inl = 0, x0 = 1e9, x1 = -1e9, y0 = 1e9, y1 = -1e9, se = 0;
    for (let i = 0; i < n; i++) {
      const p = m[i]; p.good = r2[i] < Math.max(0.36, c * c);
      if (p.good) { inl += p.edge ? 0.5 : 1; se += r2[i]; x0 = Math.min(x0, p.x); x1 = Math.max(x1, p.x); y0 = Math.min(y0, p.y); y1 = Math.max(y1, p.y); }
    }
    const ok = inl >= 8 && inl >= visible * 0.22 && (x1 - x0) + (y1 - y0) > (this.w + this.h) * 0.09;
    this.rms = Math.sqrt(se / Math.max(1, inl));
    if (ok) {
      const T = total(), wide = x1 - x0 > this.w * 0.6 && y1 - y0 > this.h * 0.6, r = this.physical(T), k = wide ? 0.25 : 0.03;
      this.side[0] += (r[2] - this.side[0]) * k; this.side[1] += (r[3] - this.side[1]) * k;
      if (wide) {                                             // cuánta perspectiva produce cada giro → focal
        const X = T[2] / T[8], Y = T[5] / T[8]; this.fxx = this.fxx * 0.997 + X * X + Y * Y; this.fxy = this.fxy * 0.997 - (T[6] * X + T[7] * Y) / T[8];
        this.f = Math.max(1.3, Math.min(3, Math.sqrt(this.fxx / Math.max(1e-6, this.fxy))));
      }
    }
    return { ok, n: inl, H: ok ? Hf : H0 };
  }

  prune() {
    const Hi = inv3(this.H);
    for (const p of this.points) {
      if (!p.seen) continue;
      if (p.good) {
        p.n++; p.bad = Math.max(0, p.bad - 1); p.score = Math.min(40, p.n) + p.zncc * 10 + (p.edge ? 0 : 30) + (p.sure ? 60 : 0); p.weight = Math.min(1, 0.35 + p.n * 0.08);
        if (p.n < 10) {                           // recién agregado: se afina su posición con lo observado
          let mx = p.x, my = p.y;
          if (p.edge) {
            const H = this.H, w = H[6] * p.X + H[7] * p.Y + H[8], ux = (H[0] * p.X + H[1] * p.Y + H[2]) / w, uy = (H[3] * p.X + H[4] * p.Y + H[5]) / w, e = (mx - ux) * p.nx + (my - uy) * p.ny;
            mx = ux + e * p.nx; my = uy + e * p.ny;
          }
          const q = Hi[6] * mx + Hi[7] * my + Hi[8], X = (Hi[0] * mx + Hi[1] * my + Hi[2]) / q, Y = (Hi[3] * mx + Hi[4] * my + Hi[5]) / q;
          p.X += (X - p.X) / (p.n + 1); p.Y += (Y - p.Y) / (p.n + 1);
        }
      } else p.bad += p.n < 4 ? 3 : 1;
    }
    this.points = this.points.filter((p) => p.bad < 14);
    if (this.points.length > MAX_POINTS) { this.points.sort((a, b) => b.score - a.score); this.points.length = MAX_POINTS; }
  }

  // Agrega la mejor esquina de cada celda que aún no tiene un punto
  addPoints() {
    const { w, h, gw, gh, occ, H } = this, D = this.cur[0].d;
    occ.fill(0);
    for (const p of this.points) {
      const q = H[6] * p.X + H[7] * p.Y + H[8], x = (H[0] * p.X + H[1] * p.Y + H[2]) / q, y = (H[3] * p.X + H[4] * p.Y + H[5]) / q;
      if (q > 0.2 && x >= 0 && y >= 0 && x < w && y < h) occ[((y / CELL) | 0) * gw + ((x / CELL) | 0)] = 1;
    }
    const Hi = inv3(H), m = R + 4;
    for (let gy = 0; gy < gh; gy++) for (let gx = 0; gx < gw; gx++) {
      if (occ[gy * gw + gx]) continue;
      let best = 26, bx = -1, by = -1, eBest = 260, ex = -1, ey = -1;
      for (let y = Math.max(m, gy * CELL); y < Math.min(h - m, (gy + 1) * CELL); y += 2) for (let x = Math.max(m, gx * CELL); x < Math.min(w - m, (gx + 1) * CELL); x += 2) {
        let a = 0, b = 0, c = 0;
        for (let j = -3; j <= 3; j++) for (let i = -3, o = (y + j) * w + x - 3; i <= 3; i++, o++) {
          const dx = D[o + 1] - D[o - 1], dy = D[o + w] - D[o - w]; a += dx * dx; b += dx * dy; c += dy * dy;
        }
        const rt = Math.sqrt((a - c) * (a - c) + 4 * b * b), e = (a + c - rt) / (2 * 49), e1 = (a + c + rt) / (2 * 49); // valores propios
        if (e > best && !this.isBlocked(x, y)) { best = e; bx = x; by = y; }
        if (e1 > eBest && bx < 0 && !this.isBlocked(x, y)) { eBest = e1; ex = x; ey = y; }
      }
      // Sin esquina en la celda: sirve un borde recto (marco, repisa), que solo mide de través
      const edge = bx < 0; if (edge) { bx = ex; by = ey; }
      if (bx < 0) continue;
      const q = Hi[6] * bx + Hi[7] * by + Hi[8];
      const p = {
        X: (Hi[0] * bx + Hi[1] * by + Hi[2]) / q, Y: (Hi[3] * bx + Hi[4] * by + Hi[5]) / q,
        kx: bx, ky: by, Hk: H, Hki: null, edge, nx: 0, ny: 0, t: [this.template(0, bx, by, edge), this.template(1, bx, by, edge)],
        x: bx, y: by, n: 0, bad: 0, score: 0, weight: 0.35, w: 0.35, zncc: 1, seen: false, good: false, sure: this.empty,
      };
      if (p.t[0]) this.points.push(p);
    }
    for (const p of this.points) if (!p.Hki) p.Hki = inv3(p.Hk);
  }

  template(k, bx, by, edge) {
    const L = this.cur[k], W = L.w, D = L.d, sc = 1 / (1 << k), off = k ? (sc - 1) / 2 : 0, X = bx * sc + off, Y = by * sc + off;
    if (X < R + 2 || Y < R + 2 || X > W - R - 3 || Y > L.h - R - 3) return null;
    const at = (x, y) => { const xi = x | 0, yi = y | 0, fx = x - xi, fy = y - yi, o = yi * W + xi; return (D[o] * (1 - fx) + D[o + 1] * fx) * (1 - fy) + (D[o + W] * (1 - fx) + D[o + W + 1] * fx) * fy; };
    const v = new Float32Array(NN), gx = new Float32Array(NN), gy = new Float32Array(NN);
    let mean = 0, a = 0, b = 0, c = 0;
    for (let j = -R, i = 0; j <= R; j++) for (let ii = -R; ii <= R; ii++, i++) {
      v[i] = at(X + ii, Y + j); mean += v[i];
      gx[i] = (at(X + ii + 1, Y + j) - at(X + ii - 1, Y + j)) / 2; gy[i] = (at(X + ii, Y + j + 1) - at(X + ii, Y + j - 1)) / 2;
      a += gx[i] * gx[i]; b += gx[i] * gy[i]; c += gy[i] * gy[i];
    }
    mean /= NN; let e = 0;
    for (let i = 0; i < NN; i++) { v[i] -= mean; e += v[i] * v[i]; }
    if (e < 20) return null;
    if (edge) {                                               // solo la dirección perpendicular al borde
      const l = (a + c + Math.sqrt((a - c) * (a - c) + 4 * b * b)) / 2; let nx = b, ny = l - a;
      if (Math.abs(nx) + Math.abs(ny) < 1e-6 * l) { nx = a >= c ? 1 : 0; ny = 1 - nx; }
      const q = Math.hypot(nx, ny); nx /= q; ny /= q;
      return { v, gx, gy, e, nx, ny, i0: nx * nx / l, i1: nx * ny / l, i2: ny * ny / l };
    }
    const det = a * c - b * b; if (det < 1e-3 * (a + c) * (a + c)) return null;
    return { v, gx, gy, e, nx: 0, ny: 0, i0: c / det, i1: -b / det, i2: a / det };
  }
}

// Sistema 8x8 (matriz ampliada 8x9) por eliminación con pivoteo
function solve8(A) {
  for (let i = 0; i < 8; i++) {
    let p = i; for (let r = i + 1; r < 8; r++) if (Math.abs(A[r * 9 + i]) > Math.abs(A[p * 9 + i])) p = r;
    if (Math.abs(A[p * 9 + i]) < 1e-12) return null;
    if (p !== i) for (let c = i; c < 9; c++) { const t = A[i * 9 + c]; A[i * 9 + c] = A[p * 9 + c]; A[p * 9 + c] = t; }
    for (let r = 0; r < 8; r++) {
      if (r === i) continue;
      const f = A[r * 9 + i] / A[i * 9 + i]; if (!f) continue;
      for (let c = i; c < 9; c++) A[r * 9 + c] -= f * A[i * 9 + c];
    }
  }
  const x = new Float64Array(8); for (let i = 0; i < 8; i++) x[i] = A[i * 9 + 8] / A[i * 9 + i];
  return x;
}
