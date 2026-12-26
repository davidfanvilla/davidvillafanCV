// Modelo del fondo en pequeño (CPU). Lleva la cuenta de qué partes del fondo real ya se vieron, con qué
// rapidez aprender cada punto, cuánto cambió la luz y qué falta por ver detrás de la persona.
// La versión a resolución completa vive en la GPU y sigue exactamente estas decisiones.
//
// Coordenadas: "cuadro" = imagen pequeña de la cámara (w x h px); "lienzo" = el mundo quieto, más grande
// que el cuadro. H lleva lienzo → cuadro. JavaScript puro, se puede probar en Node.

import { inv3, mul3 } from "./track.js?v=9";

export const CELL = 8;                      // celdas de luz: 8 px
const SEEN = 0.88;                          // confianza a partir de la cual un punto cuenta como visto

// Distancia (px) desde cada píxel hasta la persona (mask > thr)
export function distanceTo(mask, thr, d, w, h, cap = 60) {
  const S2 = 1.4142;
  for (let i = 0; i < d.length; i++) d[i] = mask[i] > thr ? 0 : cap;
  for (let y = 0; y < h; y++) for (let x = 0, i = y * w; x < w; x++, i++) {
    let v = d[i]; if (v === 0) continue;
    if (x > 0 && d[i - 1] + 1 < v) v = d[i - 1] + 1;
    if (y > 0) { const u = i - w; if (d[u] + 1 < v) v = d[u] + 1; if (x > 0 && d[u - 1] + S2 < v) v = d[u - 1] + S2; if (x < w - 1 && d[u + 1] + S2 < v) v = d[u + 1] + S2; }
    d[i] = v;
  }
  for (let y = h - 1; y >= 0; y--) for (let x = w - 1, i = y * w + x; x >= 0; x--, i--) {
    let v = d[i]; if (v === 0) continue;
    if (x < w - 1 && d[i + 1] + 1 < v) v = d[i + 1] + 1;
    if (y < h - 1) { const u = i + w; if (d[u] + 1 < v) v = d[u] + 1; if (x > 0 && d[u - 1] + S2 < v) v = d[u - 1] + S2; if (x < w - 1 && d[u + 1] + S2 < v) v = d[u + 1] + S2; }
    d[i] = v;
  }
}

export class Backdrop {
  // win: ventana del lienzo { x, y, w, h } en px del cuadro pequeño
  constructor(w, h, win) {
    this.w = w; this.h = h; this.win = win;
    this.tw = Math.round(win.w); this.th = Math.round(win.h);
    const n = this.tw * this.th;
    this.rgb = new Float32Array(n * 3); this.conf = new Float32Array(n); this.rate = new Uint8Array(n); this.lum = new Float32Array(n);
    this.odd = new Uint8Array(n);           // cuántos cuadros seguidos lleva sin parecerse a lo guardado
    this.clean = new Uint8Array(n);         // 1 = se vio sin nadie en cuadro: es la referencia, no se vuelve a tocar cerca de la persona
    this.gw = Math.ceil(w / CELL); this.gh = Math.ceil(h / CELL);
    const g = this.gw * this.gh;
    this.gain = new Float32Array(g * 3).fill(1); this.soft = new Float32Array(g * 3).fill(128);
    this.sum = new Float32Array(g * 3); this.ref = new Float32Array(g * 3); this.cnt = new Float32Array(g); this.far = new Float32Array(g); this.sq = new Float32Array(g);
    this.col = new Float32Array(g * 3); this.colN = new Float32Array(g);
    this.flow = new Float32Array(g * 2);    // cuánto se aparta cada zona del movimiento general (px)
    // 1 = aquí se enseña el relleno. Se queda así aunque luego se vea lo real: si no, al balancearte se irían
    // destapando franjas cortadas con tu forma. Lo real entra de una vez, cuando ya se vio bastante
    this.filled = new Uint8Array(n); this.made = new Float32Array(n * 3);   // made: color del relleno
    this.show = new Uint8Array(n * 2);      // para la GPU, 0..255 y con transición: [lo real, el relleno]
    this.clear = new Uint8Array(n);         // a qué distancia de la persona se vio cada punto (pegado a ella puede ser su cabello o sus lentes)
    this.lut = new Float32Array(256);
    this.reset();
  }
  reset() {
    this.rgb.fill(0); this.conf.fill(0); this.lum.fill(0); this.odd.fill(0); this.show.fill(0); this.clean.fill(0); this.filled.fill(0); this.clear.fill(0); this.rate.fill(0); this.gain.fill(1);
    this.curve = 0; this.lut.fill(1); this.flow.fill(0); this.bent = false;
    this.seenView = 0; this.seenBody = 0; this.missing = 0; this.mismatch = 0; this.empty = 0; this.box = null; this.turn = 0; this.got = 0; this.got0 = 0; this.fresh = false;
  }

  // Lienzo (texel de este modelo) → cuadro, en coordenadas continuas (centro de píxel en +0.5)
  texelToFrame(H) {
    const { win, tw, th } = this;
    return mul3(mul3(new Float64Array([1, 0, 0.5, 0, 1, 0.5, 0, 0, 1]), H), new Float64Array([win.w / tw, 0, win.x - 0.5, 0, win.h / th, win.y - 0.5, 0, 0, 1]));
  }
  viewBox(M, pad = 0) {
    const I = inv3(M), { w, h, tw, th } = this; let x0 = 1e9, y0 = 1e9, x1 = -1e9, y1 = -1e9;
    for (const [x, y] of [[-pad * w, -pad * h], [w * (1 + pad), -pad * h], [-pad * w, h * (1 + pad)], [w * (1 + pad), h * (1 + pad)]]) {
      const q = I[6] * x + I[7] * y + I[8], u = (I[0] * x + I[1] * y + I[2]) / q, v = (I[3] * x + I[4] * y + I[5]) / q;
      x0 = Math.min(x0, u); x1 = Math.max(x1, u); y0 = Math.min(y0, v); y1 = Math.max(y1, v);
    }
    return { x0: Math.max(0, Math.floor(x0)), y0: Math.max(0, Math.floor(y0)), x1: Math.min(tw, Math.ceil(x1)), y1: Math.min(th, Math.ceil(y1)) };
  }

  // px: RGBA del cuadro · gray: su brillo, algo suavizado · dist: distancia a la persona · learn: ¿aprender este
  // cuadro? · speed: px/cuadro · still: la cámara está quieta
  update(px, gray, dist, H, { learn = true, speed = 0, nobody = false, still = false } = {}) {
    const { w, h, tw, rgb, conf, clean, filled, show, lut, lum, odd, flow, clear: room, rate, gw, gh, gain, sum, ref, cnt, far, sq, col, colN } = this;
    const M = this.texelToFrame(H), B = this.box = this.viewBox(M), m0 = M[0], m3 = M[3], m6 = M[6];
    this.empty = nobody ? this.empty + 1 : 0;
    if (learn && !still) this.solveFlow(gray, dist, M);
    const bent = this.bent, D = this._f ??= new Float32Array(2);
    const bend = (x, y) => {                                 // posición real en el cuadro de un punto del lienzo
      const cx = Math.max(0, Math.min(gw - 1.001, x / CELL - 0.5)), cy = Math.max(0, Math.min(gh - 1.001, y / CELL - 0.5)), a = cx | 0, b = cy | 0, fx = cx - a, fy = cy - b, o = (b * gw + a) * 2, q = o + gw * 2;
      D[0] = x + (flow[o] * (1 - fx) + flow[o + 2] * fx) * (1 - fy) + (flow[q] * (1 - fx) + flow[q + 2] * fx) * fy;
      D[1] = y + (flow[o + 1] * (1 - fx) + flow[o + 3] * fx) * (1 - fy) + (flow[q + 1] * (1 - fx) + flow[q + 3] * fx) * fy;
    };

    // 1) Luz: comparar lo que se ve con lo guardado, lejos de la persona (cerca puede haber sombra suya)
    sum.fill(0); ref.fill(0); cnt.fill(0); far.fill(0); sq.fill(0); col.fill(0); colN.fill(0);
    for (let j = B.y0; j < B.y1; j += 2) for (let i = B.x0; i < B.x1; i += 2) {
      const u = i + 0.5, v = j + 0.5, q = m6 * u + M[7] * v + M[8]; let x = (m0 * u + M[1] * v + M[2]) / q, y = (m3 * u + M[4] * v + M[5]) / q;
      if (bent) { bend(x, y); x = D[0]; y = D[1]; }
      if (x < 0 || y < 0 || x >= w || y >= h) continue;
      const f = (y | 0) * w + (x | 0), t = j * tw + i, c = ((y / CELL) | 0) * gw + ((x / CELL) | 0), k = conf[t];
      if (k > SEEN) {
        col[c * 3] += rgb[t * 3]; col[c * 3 + 1] += rgb[t * 3 + 1]; col[c * 3 + 2] += rgb[t * 3 + 2]; colN[c]++;
        if (dist[f] > 14) { for (let a = 0; a < 3; a++) { sum[c * 3 + a] += px[f * 4 + a]; ref[c * 3 + a] += rgb[t * 3 + a]; } cnt[c]++; far[c] += dist[f]; const y = rgb[t * 3] * 0.299 + rgb[t * 3 + 1] * 0.587 + rgb[t * 3 + 2] * 0.114; sq[c] += y * y; }
      } else if (dist[f] > 8) { const z = px[f * 4] / gain[c * 3] * 0.299 + px[f * 4 + 1] / gain[c * 3 + 1] * 0.587 + px[f * 4 + 2] / gain[c * 3 + 2] * 0.114, lk = lut[Math.min(255, z | 0)]; for (let a = 0; a < 3; a++) col[c * 3 + a] += px[f * 4 + a] / gain[c * 3 + a] * lk; colN[c]++; }
    }
    this.solveGain(nobody);
    this.solveSoft();

    // 2) Aprender
    const settled = this.empty > 8, steady = Math.max(0, Math.min(1, 1 - (speed - 1.2) / 3));
    const rNew = 0.6, rOld = still ? 0.16 : 0.12 * steady;
    let view = 0, viewSeen = 0, body = 0, bodySeen = 0, hole = 0, known = 0, off = 0;
    // Lo ya visto se repasa una fila sí y otra no, alternando en cada cuadro: la mitad de trabajo
    rate.fill(0); this.turn ^= 1;
    for (let j = B.y0; j < B.y1; j++) {
      const mine = ((j ^ this.turn) & 1) === 0, v = j + 0.5, a0 = M[1] * v + M[2], a1 = M[4] * v + M[5], a2 = M[7] * v + M[8];
      for (let i = B.x0, t = j * tw + i; i < B.x1; i++, t++) {
        const k = conf[t], seen = k > SEEN; if (seen && !mine) continue;
        const u = i + 0.5, q = m6 * u + a2; let x = (m0 * u + a0) / q, y = (m3 * u + a1) / q;
        if (bent) { bend(x, y); x = D[0]; y = D[1]; }
        if (x < 0 || y < 0 || x >= w || y >= h) continue;
        const xi = x | 0, yi = y | 0, f = yi * w + xi, d = dist[f];
        if (mine) { view++; if (seen) viewSeen++; }
        if (d < 6) { if (mine) { body++; if (seen) bodySeen++; else if (!filled[t]) hole++; } continue; }
        if (!learn) continue;
        const c = (((yi / CELL) | 0) * gw + ((xi / CELL) | 0)) * 3, p = f * 4, o = t * 3;
        let r = px[p] / gain[c], g = px[p + 1] / gain[c + 1], b = px[p + 2] / gain[c + 2];
        const lk = lut[Math.min(255, (r * 0.299 + g * 0.587 + b * 0.114) | 0)]; r *= lk; g *= lk; b *= lk;
        let a = rNew;
        if (seen) {
          // Lo guardado manda y solo se afina con lo que coincide (promediar lo que no, lo emborrona). Si algo
          // cambió puede ser alguien que pasa, o tú entrando: se guarda solo si se queda ahí un buen rato
          const e = Math.max(Math.abs(r - rgb[o]), Math.abs(g - rgb[o + 1]), Math.abs(b - rgb[o + 2])), same = e < 22;
          known++; if (e > 40) off++;
          const guard = clean[t] && !nobody ? Math.max(0, Math.min(1, (d - 28) / 40)) : 1;   // aquí puede caer su sombra
          if (same || guard < 1) odd[t] = 0; else if (odd[t] < 255) odd[t]++;
          // Pegado a ti casi siempre es algo tuyo (lentes, mano): vale más lo que se vio de lejos
          const wait = nobody ? 22 : d > room[t] + 6 ? 8 : d < 28 && room[t] >= 28 ? 255 : 45, swap = !same && odd[t] > wait;
          a = same ? rOld * guard * Math.min(1, (22 - e) / 12) : swap ? rNew : 0; if (swap) room[t] = 0;
        }
        if (settled && seen) clean[t] = 1;
        if (d < 9) a *= (d - 6) / 3;
        const z = Math.min(255, Math.round(a * 255)); if (!z) continue;
        a = z / 255; rate[t] = z; if (d > room[t]) room[t] = d;
        const kn = k * (1 - a) + a, wo = k * (1 - a) / kn, wn = a / kn;
        rgb[o] = rgb[o] * wo + r * wn; rgb[o + 1] = rgb[o + 1] * wo + g * wn; rgb[o + 2] = rgb[o + 2] * wo + b * wn; conf[t] = kn;
        const gx = Math.max(0, Math.min(w - 1.001, x - 0.5)), gy = Math.max(0, Math.min(h - 1.001, y - 0.5)), ix = gx | 0, iy = gy | 0, hx = gx - ix, hy = gy - iy, s = iy * w + ix;
        lum[t] = lum[t] * wo + ((gray[s] * (1 - hx) + gray[s + 1] * hx) * (1 - hy) + (gray[s + w] * (1 - hx) + gray[s + w + 1] * hx) * hy) * lk / (gain[c] * 0.299 + gain[c + 1] * 0.587 + gain[c + 2] * 0.114) * wn;
      }
    }
    let fake = 0, late = 0;                                  // cuánto de lo rellenado ya se vio de verdad
    for (let j = B.y0; j < B.y1; j++) for (let t = j * tw + B.x0, e = j * tw + B.x1; t < e; t++) {
      const f = filled[t], k = conf[t] > SEEN, o = t * 2, a = show[o], b = show[o + 1]; if (f) { fake++; if (k) late++; }
      if (f) { if (a) show[o] = Math.max(0, a - 16); if (b < 255) show[o + 1] = Math.min(255, b + 16); }
      else { if (k && a < 255) show[o] = b ? Math.min(255, a + 16) : 255; if (b) show[o + 1] = Math.max(0, b - 16); }
    }
    this.got = fake > 40 ? late / fake : 0;
    if (this.fresh) { this.got0 = this.got; this.fresh = false; }   // lo que se tapó a propósito no cuenta como visto después
    this.seenView = view ? viewSeen / view : 0;
    this.seenBody = body > 40 ? bodySeen / body : this.seenView;
    this.missing = body > 40 ? hole / body : 0;            // sin ver y sin relleno
    this.mismatch = known > w * h * 0.04 ? off / known : 0; // cuánto de lo guardado ya no coincide
    return B;
  }

  // Al mover el teléfono, lo cercano se corre más que lo lejano y ningún movimiento de cámara lo explica todo.
  // Se mide en cada zona visible cuánto falta por mover y se prolonga con suavidad por detrás de la persona:
  // así las líneas del fondo guardado encajan con las que se ven alrededor.
  solveFlow(gray, dist, M) {
    const { w, h, gw, gh, tw, th, lum, conf, gain, flow } = this, n = gw * gh, I = inv3(M), A = this._A ??= new Float32Array(n * 9), off = this._o ??= new Float32Array(n), T = this._T ??= new Float32Array(n * 5), d = this._n ??= new Float32Array(n * 2);
    const SMOOTH = 500, ZERO = 12;
    d.set(flow);
    for (let it = 0; it < 2; it++) {
      A.fill(0);
      for (let y = 3; y < h - 3; y += 2) for (let x = 3; x < w - 3; x += 2) {
        if (dist[y * w + x] < 9) continue;
        const u0 = x + 0.5, v0 = y + 0.5, q = I[6] * u0 + I[7] * v0 + I[8], u = (I[0] * u0 + I[1] * v0 + I[2]) / q - 0.5, v = (I[3] * u0 + I[4] * v0 + I[5]) / q - 0.5, iu = Math.floor(u), iv = Math.floor(v);
        if (iu < 0 || iv < 0 || iu >= tw - 1 || iv >= th - 1) continue;
        const t = iv * tw + iu; if (conf[t] < SEEN || conf[t + 1] < SEEN || conf[t + tw] < SEEN || conf[t + tw + 1] < SEEN) continue;
        const fu = u - iu, fv = v - iv, c = ((y / CELL) | 0) * gw + ((x / CELL) | 0), X = x + d[c * 2], Y = y + d[c * 2 + 1];
        if (X < 2 || Y < 2 || X > w - 3 || Y > h - 3) continue;
        const ix = X | 0, iy = Y | 0; if (dist[iy * w + ix] < 7) continue;
        const fx = X - ix, fy = Y - iy, s = iy * w + ix, k00 = (1 - fx) * (1 - fy), k10 = fx * (1 - fy), k01 = (1 - fx) * fy, k11 = fx * fy;
        const P = ((lum[t] * (1 - fu) + lum[t + 1] * fu) * (1 - fv) + (lum[t + tw] * (1 - fu) + lum[t + tw + 1] * fu) * fv) * (gain[c * 3] * 0.299 + gain[c * 3 + 1] * 0.587 + gain[c * 3 + 2] * 0.114);
        const v00 = gray[s], v10 = gray[s + 1], v01 = gray[s + w], v11 = gray[s + w + 1];
        const gx = ((v10 - gray[s - 1]) * k00 + (gray[s + 2] - v00) * k10 + (v11 - gray[s + w - 1]) * k01 + (gray[s + w + 2] - v01) * k11) / 2;
        const gy = ((v01 - gray[s - w]) * k00 + (v11 - gray[s - w + 1]) * k10 + (gray[s + 2 * w] - v00) * k01 + (gray[s + 2 * w + 1] - v10) * k11) / 2;
        const e = v00 * k00 + v10 * k10 + v01 * k01 + v11 * k11 - P, r = (e - off[c]) / 14, k = 1 / (1 + r * r), a = c * 9;
        A[a] += k * gx * gx; A[a + 1] += k * gx * gy; A[a + 2] += k * gy * gy; A[a + 3] += k * gx * e; A[a + 4] += k * gy * e; A[a + 5] += k * gx; A[a + 6] += k * gy; A[a + 7] += k * e; A[a + 8] += k;
      }
      for (let c = 0; c < n; c++) {                           // sin el brillo medio de cada celda (sombras, luz)
        const a = c * 9, k = A[a + 8]; if (k < 3) { T[c * 5] = T[c * 5 + 1] = T[c * 5 + 2] = T[c * 5 + 3] = T[c * 5 + 4] = 0; off[c] *= 0.9; continue; }
        const mx = A[a + 5] / k, my = A[a + 6] / k, me = A[a + 7] / k, xx = A[a] - mx * A[a + 5], xy = A[a + 1] - mx * A[a + 6], yy = A[a + 2] - my * A[a + 6], bx = A[a + 3] - mx * A[a + 7], by = A[a + 4] - my * A[a + 7];
        off[c] = me; T[c * 5] = xx; T[c * 5 + 1] = xy; T[c * 5 + 2] = yy; T[c * 5 + 3] = xx * d[c * 2] + xy * d[c * 2 + 1] - bx; T[c * 5 + 4] = xy * d[c * 2] + yy * d[c * 2 + 1] - by;
      }
      for (let sweep = 0; sweep < 24; sweep++) for (let i = 0; i < n; i++) {
        const c = sweep & 1 ? n - 1 - i : i, x = c % gw, y = (c / gw) | 0, t = c * 5; let sx = T[t + 3], sy = T[t + 4], k = ZERO;
        if (x > 0) { sx += SMOOTH * d[c * 2 - 2]; sy += SMOOTH * d[c * 2 - 1]; k += SMOOTH; } if (x < gw - 1) { sx += SMOOTH * d[c * 2 + 2]; sy += SMOOTH * d[c * 2 + 3]; k += SMOOTH; }
        if (y > 0) { sx += SMOOTH * d[(c - gw) * 2]; sy += SMOOTH * d[(c - gw) * 2 + 1]; k += SMOOTH; } if (y < gh - 1) { sx += SMOOTH * d[(c + gw) * 2]; sy += SMOOTH * d[(c + gw) * 2 + 1]; k += SMOOTH; }
        const a = T[t] + k, b = T[t + 1], e = T[t + 2] + k, z = a * e - b * b; d[c * 2] = (e * sx - b * sy) / z; d[c * 2 + 1] = (a * sy - b * sx) / z;
      }
    }
    let top = 0; for (let i = 0; i < n * 2; i++) { flow[i] += (Math.max(-10, Math.min(10, d[i])) - flow[i]) * 0.6; top = Math.max(top, Math.abs(flow[i])); }
    this.bent = top > 0.02;
  }

  // Cuánto cambió la luz: la cámara ajusta sola la exposición cuando entras. Es un factor por zona y color,
  // más una curva (al subir la exposición los tonos oscuros cambian más que los claros).
  solveGain(nobody) {
    const { gw, gh, sum, ref, cnt, far, sq, gain } = this, n = gw * gh, val = this._v ??= new Float32Array(n * 3), wt = this._w ??= new Float32Array(n);
    const Q = this._q ??= new Float32Array(n), X = this._x ??= new Float32Array(n), rel = this._r ??= new Float32Array(n);
    let list = [], farCells = 0;
    for (let c = 0; c < n; c++) {
      const F = ref[c * 3] * 0.299 + ref[c * 3 + 1] * 0.587 + ref[c * 3 + 2] * 0.114, L = sum[c * 3] * 0.299 + sum[c * 3 + 1] * 0.587 + sum[c * 3 + 2] * 0.114, k = cnt[c];
      rel[c] = 0; if (k < 4 || F < k * 12) continue;
      // Una celda lisa mide bien la luz; una con mucho detalle cambia con cualquier fracción de píxel
      const mean = F / k, s = Math.sqrt(Math.max(0, sq[c] / k - mean * mean)) / mean;
      rel[c] = Math.min(1, k / 12) * Math.min(1, 0.000144 / (0.000016 + 0.0064 * s * s));
      X[c] = Math.log(mean / 128); Q[c] = Math.log(L / F); list.push(c); if (far[c] > k * 40) farCells++;
    }
    if (list.length < 3) return;                             // casi no hay fondo para medir: se mantiene la última
    if (farCells >= 12) list = list.filter((c) => far[c] > cnt[c] * 40);
    // El valor bueno es aquel en que más celdas coinciden. La persona da sombra, no luz: si hay dos grupos
    // parecidos, el más claro
    const BIN = 0.005, NB = 400, den = this._d ??= new Float32Array(NB), sm = this._s ??= new Float32Array(NB);
    const mode = (b) => {
      den.fill(0); sm.fill(0);
      for (const c of list) { const z = Math.round((Q[c] - b * X[c]) / BIN) + NB / 2; if (z > 0 && z < NB) den[z] += rel[c]; }
      let top = 0; for (let i = 3; i < NB - 3; i++) { sm[i] = (den[i - 3] + den[i + 3]) * 0.1 + (den[i - 2] + den[i + 2]) * 0.4 + (den[i - 1] + den[i + 1]) * 0.8 + den[i]; top = Math.max(top, sm[i]); }
      let i = NB - 4; const need = top * (nobody ? 0.99 : 0.6); while (i > 3 && !(sm[i] >= need && sm[i] >= sm[i - 1])) i--;
      let m = (i - NB / 2) * BIN;
      for (let k = 0; k < 4; k++) { let a = 0, w = 0; for (const c of list) { const v = Q[c] - b * X[c]; if (Math.abs(v - m) < 0.02) { a += v * rel[c]; w += rel[c]; } } if (w) m = a / w; }
      return m;
    };
    let b = this.curve, m = mode(b);
    for (let it = 0; it < 2; it++) {
      let sx = 0, sy = 0, sxx = 0, sxy = 0, w = 1e-6;
      for (const c of list) if (Math.abs(Q[c] - b * X[c] - m) < 0.05) { const k = rel[c]; sx += k * X[c]; sy += k * Q[c]; sxx += k * X[c] * X[c]; sxy += k * X[c] * Q[c]; w += k; }
      b = Math.max(-0.35, Math.min(0.35, (sxy - sx * sy / w) / (sxx - sx * sx / w + 1))); m = mode(b);
    }
    this.curve += (b - this.curve) * 0.25; b = this.curve; this.level = m;
    const lo = nobody ? -0.25 : -0.04, hi = nobody ? 0.25 : 0.10, base = Math.exp(m);
    const pass = (accept) => {
      for (let c = 0; c < n; c++) {
        const e = Q[c] - b * X[c]; wt[c] = rel[c] && accept(c, e) ? rel[c] : 0; if (!wt[c]) { val[c * 3] = val[c * 3 + 1] = val[c * 3 + 2] = 0; continue; }
        const k = Math.exp(-b * X[c]);
        for (let a = 0; a < 3; a++) { const r = ref[c * 3 + a], v = r > cnt[c] * 12 ? sum[c * 3 + a] / r * k : base; val[c * 3 + a] = Math.min(base * 1.3, Math.max(base * 0.75, v)) * wt[c]; }
      }
      blurGrid(val, wt, gw, gh); blurGrid(val, wt, gw, gh); pushPull(val, wt, gw, gh);
    };
    pass((c, e) => e - m > lo && e - m < hi);
    if (!nobody) {                                           // segunda vuelta: que concuerde con las vecinas
      const near = this._p ??= new Float32Array(n); for (let c = 0; c < n; c++) near[c] = Math.log(val[c * 3] * 0.299 + val[c * 3 + 1] * 0.587 + val[c * 3 + 2] * 0.114);
      pass((c, e) => e - near[c] > -0.025 && e - near[c] < 0.06 && e - m > -0.08);
    }
    for (let i = 0; i < n * 3; i++) gain[i] += (Math.min(3, Math.max(0.33, val[i])) - gain[i]) * 0.6;
    // Tablas para aplicar y quitar la curva
    for (let i = 0; i < 256; i++) this.lut[i] = Math.pow(Math.max(i, 5) / 128, -b / (1 + b));
  }

  // Color aproximado de lo que aún no se ve (solo mientras llega el relleno detallado)
  solveSoft() {
    const { gw, gh, col, colN, soft } = this, n = gw * gh, wt = this._w2 ??= new Float32Array(n);
    for (let c = 0; c < n; c++) { const k = colN[c]; wt[c] = Math.min(1, k / 8); for (let a = 0; a < 3; a++) col[c * 3 + a] = k ? col[c * 3 + a] / k * wt[c] : 0; }
    pushPull(col, wt, gw, gh); soft.set(col);
  }

  // Lo que necesita el relleno: un recorte del lienzo alrededor de lo que se ve ahora. Lo que ya se rellenó
  // se deja como está (si no, cambiaría cada vez que te mueves), salvo que se pida rehacerlo todo.
  // want: 1 = falta y está en el cuadro, 2 = falta en la franja de alrededor (por si se mueve el teléfono)
  fillJob(H, redo = false) {
    const M = this.texelToFrame(H), { x0, y0, x1, y1 } = this.viewBox(M, 0.06), w = x1 - x0, h = y1 - y0, { tw, rgb, conf, filled, made, clear } = this;
    if (w < 24 || h < 24) return null;
    const out = new Float32Array(w * h * 3), known = new Uint8Array(w * h), want = new Uint8Array(w * h), room = new Uint8Array(w * h); let miss = 0;
    for (let j = 0; j < h; j++) for (let i = 0; i < w; i++) {
      const t = (y0 + j) * tw + x0 + i, o = j * w + i, old = filled[t] && !redo, real = conf[t] > SEEN && !old;
      if (real || old) {
        const c = real ? rgb : made; known[o] = 1; out[o * 3] = c[t * 3]; out[o * 3 + 1] = c[t * 3 + 1]; out[o * 3 + 2] = c[t * 3 + 2];
        if (real) room[o] = clear[t];
        continue;
      }
      const u = x0 + i + 0.5, v = y0 + j + 0.5, q = M[6] * u + M[7] * v + M[8], x = (M[0] * u + M[1] * v + M[2]) / q / this.w, y = (M[3] * u + M[4] * v + M[5]) / q / this.h;
      if (x > 0 && y > 0 && x < 1 && y < 1) { want[o] = 1; miss++; } else if (x > -0.06 && y > -0.06 && x < 1.06 && y < 1.06) want[o] = 2;
    }
    return { x0, y0, w, h, rgb: out, known, want, clear: room, miss };
  }

  // Guarda lo que devolvió el relleno. off: textura de desplazamientos · tones: textura de tonos (RGBA, 0..1)
  applyFill({ redo, x0, y0, w, h, x, y, tone, cover }, off, tones) {
    const { tw, rgb, conf, filled, made } = this; off.fill(0);
    for (let j = 0; j < h; j++) for (let i = 0; i < w; i++) {
      const o = j * w + i, t = (y0 + j) * tw + x0 + i, k = conf[t] > SEEN;
      if (cover[o]) filled[t] = 1; else if (redo && k) filled[t] = 0;
      if (x[o] < 0) continue;
      const s = ((y0 + y[o]) * tw + x0 + x[o]) * 3;
      off[t * 4] = x[o] - i; off[t * 4 + 1] = y[o] - j; off[t * 4 + 2] = 1;
      for (let a = 0; a < 3; a++) { tones[t * 4 + a] = tone[o * 3 + a] / 255; if (cover[o]) made[t * 3 + a] = rgb[s + a] + tone[o * 3 + a]; }
    }
    if (redo || !this.got0) this.fresh = true;
  }

  // Ya se vio todo: el relleno sobra
  uncover() { const { conf, filled } = this; for (let t = 0; t < filled.length; t++) if (conf[t] > SEEN) filled[t] = 0; this.got = this.got0 = 0; }

  // Cambia el origen del lienzo: X' = T·X (la GPU hace lo mismo con su copia, usando lo que devuelve)
  rebase(T) {
    const { win, tw, th } = this, A = new Float64Array([win.w / tw, 0, win.x - 0.5, 0, win.h / th, win.y - 0.5, 0, 0, 1]), M = mul3(inv3(A), mul3(inv3(T), A));
    const rgb = new Float32Array(this.rgb.length), conf = new Float32Array(this.conf.length), clean = new Uint8Array(this.clean.length), filled = new Uint8Array(clean.length), clear = new Uint8Array(clean.length), made = new Float32Array(rgb.length), lum = new Float32Array(conf.length), odd = new Uint8Array(conf.length), show = new Uint8Array(conf.length * 2);
    for (let j = 0; j < th; j++) for (let i = 0; i < tw; i++) {
      const u = i + 0.5, v = j + 0.5, q = M[6] * u + M[7] * v + M[8], x = Math.floor((M[0] * u + M[1] * v + M[2]) / q), y = Math.floor((M[3] * u + M[4] * v + M[5]) / q);
      if (x < 0 || y < 0 || x >= tw || y >= th) continue;
      const s = y * tw + x, t = j * tw + i; conf[t] = this.conf[s]; clean[t] = this.clean[s]; filled[t] = this.filled[s]; clear[t] = this.clear[s]; lum[t] = this.lum[s]; odd[t] = this.odd[s]; show[t * 2] = this.show[s * 2]; show[t * 2 + 1] = this.show[s * 2 + 1];
      for (let a = 0; a < 3; a++) { rgb[t * 3 + a] = this.rgb[s * 3 + a]; made[t * 3 + a] = this.made[s * 3 + a]; }
    }
    Object.assign(this, { rgb, conf, clean, filled, clear, made, lum, odd, show });
    return M;                              // texel nuevo → texel anterior
  }
}

// ---------- Rejillas pequeñas (valores premultiplicados por su peso) ----------
function blurGrid(v, w, gw, gh) {
  const a = new Float32Array(v.length), b = new Float32Array(w.length), K = [1, 2, 1];
  for (let y = 0; y < gh; y++) for (let x = 0; x < gw; x++) {
    let r = 0, g = 0, bl = 0, s = 0, n = 0;
    for (let j = -1; j <= 1; j++) for (let i = -1; i <= 1; i++) {
      const X = x + i, Y = y + j; if (X < 0 || Y < 0 || X >= gw || Y >= gh) continue;
      const c = Y * gw + X, k = K[i + 1] * K[j + 1]; r += v[c * 3] * k; g += v[c * 3 + 1] * k; bl += v[c * 3 + 2] * k; s += w[c] * k; n += k;
    }
    const o = y * gw + x; a[o * 3] = r / n; a[o * 3 + 1] = g / n; a[o * 3 + 2] = bl / n; b[o] = s / n;
  }
  v.set(a); w.set(b);
}
// Rellena los huecos con una transición suave desde los bordes. Al salir, v ya no está premultiplicado.
function pushPull(v, w, gw, gh) {
  const L = [{ v, w, gw, gh }];
  while (L[0].gw > 1 || L[0].gh > 1) {
    const f = L[0], cw = Math.ceil(f.gw / 2), ch = Math.ceil(f.gh / 2), cv = new Float32Array(cw * ch * 3), cc = new Float32Array(cw * ch);
    for (let y = 0; y < f.gh; y++) for (let x = 0; x < f.gw; x++) {
      const s = y * f.gw + x, d = (y >> 1) * cw + (x >> 1); cc[d] += f.w[s]; cv[d * 3] += f.v[s * 3]; cv[d * 3 + 1] += f.v[s * 3 + 1]; cv[d * 3 + 2] += f.v[s * 3 + 2];
    }
    for (let i = 0; i < cc.length; i++) if (cc[i] > 1) { const k = 1 / cc[i]; cv[i * 3] *= k; cv[i * 3 + 1] *= k; cv[i * 3 + 2] *= k; cc[i] = 1; }
    L.unshift({ v: cv, w: cc, gw: cw, gh: ch });
  }
  const top = L[0]; if (top.w[0] > 0) for (let a = 0; a < 3; a++) top.v[a] /= top.w[0];
  for (let l = 1; l < L.length; l++) {
    const c = L[l - 1], f = L[l];
    for (let y = 0; y < f.gh; y++) for (let x = 0; x < f.gw; x++) {
      const i = y * f.gw + x, k = 1 - Math.min(1, f.w[i]); if (k <= 0) continue;
      const cx = Math.max(0, Math.min(c.gw - 1, x / 2 - 0.25)), cy = Math.max(0, Math.min(c.gh - 1, y / 2 - 0.25)), x0 = cx | 0, y0 = cy | 0, x1 = Math.min(c.gw - 1, x0 + 1), y1 = Math.min(c.gh - 1, y0 + 1), fx = cx - x0, fy = cy - y0;
      for (let a = 0; a < 3; a++) {
        const p = (c.v[(y0 * c.gw + x0) * 3 + a] * (1 - fx) + c.v[(y0 * c.gw + x1) * 3 + a] * fx) * (1 - fy) + (c.v[(y1 * c.gw + x0) * 3 + a] * (1 - fx) + c.v[(y1 * c.gw + x1) * 3 + a] * fx) * fy;
        f.v[i * 3 + a] += p * k;
      }
    }
  }
}
