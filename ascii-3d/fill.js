// Relleno del fondo que la cámara nunca vio: en vez de desenfocar, continúa el cuarto con trozos grandes
// y reales de la misma imagen. Cada punto del hueco elige uno de unos 80 corrimientos posibles ("copia lo
// que hay 40 px a la izquierda") y las costuras entre trozos se ponen donde menos se notan (corte de grafo).
// Así las líneas, sillas o ventanas continúan enteras y no queda un borde con la forma del cuerpo.
//
// Devuelve, para cada píxel del hueco, de qué punto copiarlo: la GPU toma los píxeles del fondo a resolución
// completa y el resultado queda nítido. Corre en un Web Worker (ver el final); es JavaScript puro y se puede
// probar en Node.

const NONE = -1;
const TOP = 220;                   // diferencia máxima: más que esto ya es "no se parece"
const INF = 1e7;
const STEP = [[-1, 0], [1, 0], [0, -1], [0, 1]], BACK = [1, 0, 3, 2];

// rgb: Float32Array (3 por píxel, 0..255) · known: 1 = ya tiene contenido · want: 1 = hay que rellenar
// clear: a qué distancia de la persona se vio cada punto (0 = no copiar de ahí). Sin él, se copia de todo lo conocido
export function inpaint(rgb, known, want, W, H, clear = null) {
  const from = clear ? sources(rgb, known, clear, W, H) : known;
  // 1) A la mitad de tamaño: qué corrimientos usar y dónde van las costuras
  const big = level({ w: W, h: H, rgb, known, want, from }), small = level(shrink(big));
  if (!big.nodes.length || !small.nodes.length) return null;
  const shifts = candidates(small); if (!shifts.length) return null;
  const a = cutSeams(small, shifts, null, 3); if (!a) return null;

  // 2) A tamaño completo: afinar cada corrimiento un píxel y volver a trazar las costuras cerca de las de antes
  const used = [...new Set(a)].filter((l) => l >= 0), id = new Map(used.map((l, i) => [l, i]));
  const start = new Int16Array(big.nodes.length).fill(NONE);
  for (let k = 0; k < start.length; k++) {
    const x = Math.min(small.w - 1, big.px[k] >> 1), y = Math.min(small.h - 1, big.py[k] >> 1); let n = -1;
    for (let r = 0; r < 4 && n < 0; r++) for (let j = -r; j <= r && n < 0; j++) for (let i = -r; i <= r; i++) { const X = x + i, Y = y + j; if (X < 0 || Y < 0 || X >= small.w || Y >= small.h) continue; const c = small.node[Y * small.w + X]; if (c >= 0 && a[c] >= 0) { n = c; break; } }
    if (n >= 0) start[k] = id.get(a[n]);
  }
  const fine = refine(big, used.map((l) => [shifts[l][0] * 2, shifts[l][1] * 2]), start), b = cutSeams(big, fine, start, 1); if (!b) return null;
  const x = new Int16Array(W * H).fill(NONE), y = new Int16Array(W * H);
  for (let k = 0; k < b.length; k++) if (b[k] >= 0) { x[big.nodes[k]] = big.px[k] + fine[b[k]][0]; y[big.nodes[k]] = big.py[k] + fine[b[k]][1]; }
  const tone = matchTones(rgb, known, want, x, y, W, H);
  // Se encima un par de píxeles sobre lo conocido: así la unión se difumina en vez de verse como un corte
  for (let r = 0; r < 2; r++) {
    const add = [];
    for (let j = 0; j < H; j++) for (let i = 0; i < W; i++) {
      const o = j * W + i; if (x[o] !== NONE || !known[o]) continue;
      for (let q = 0; q < 4; q++) { const X = i + STEP[q][0], Y = j + STEP[q][1], p = Y * W + X; if (X < 0 || Y < 0 || X >= W || Y >= H || x[p] === NONE) continue; if (fits(big, i, j, x[p] - X, y[p] - Y)) { add.push(o, p, i + x[p] - X, j + y[p] - Y); break; } }
    }
    for (let k = 0; k < add.length; k += 4) { const [o, p, sx, sy] = [add[k], add[k + 1], add[k + 2], add[k + 3]]; x[o] = sx; y[o] = sy; for (let c = 0; c < 3; c++) tone[o * 3 + c] = tone[p * 3 + c]; }
  }
  return { x, y, tone };
}

// De dónde se puede copiar. Lo que se vio pegado a la persona puede ser su cabello, sus lentes o lo que lleva en la
// mano: de ahí solo sirve lo liso (la pared)
function sources(rgb, known, clear, w, h) {
  const en = detail(rgb, known, w, h), out = new Uint8Array(w * h); let all = 0, n = 0;
  for (let i = 0; i < out.length; i++) if (known[i] && clear[i]) { all++; if (clear[i] >= 26 || en[i] < 3) { out[i] = 1; n++; } }
  if (n < all * 0.15) for (let i = 0; i < out.length; i++) out[i] = known[i] && clear[i] ? 1 : 0;
  return out;
}

// Prepara una escala: rasgos para comparar (color y bordes), nodos del hueco y lo conocido que los rodea
function level({ w, h, rgb, known, want, from }) {
  const n = w * h, F = new Float32Array(n * 5), lum = new Float32Array(n), src = new Uint8Array(n), node = new Int32Array(n).fill(-1), nodes = [];
  for (let i = 0; i < n; i++) { const r = rgb[i * 3], g = rgb[i * 3 + 1], b = rgb[i * 3 + 2]; F[i * 5] = r * 0.5; F[i * 5 + 1] = g * 0.5; F[i * 5 + 2] = b * 0.5; lum[i] = r * 0.3 + g * 0.59 + b * 0.11; }
  for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {
    const i = y * w + x;
    if (!known[i]) { if (want[i]) { node[i] = nodes.length; nodes.push(i); } continue; }
    const a = x > 0 && known[i - 1] ? i - 1 : i, b = x < w - 1 && known[i + 1] ? i + 1 : i, c = y > 0 && known[i - w] ? i - w : i, d = y < h - 1 && known[i + w] ? i + w : i;
    F[i * 5 + 3] = (lum[b] - lum[a]) / Math.max(1, b - a) * 2.4; F[i * 5 + 4] = (lum[d] - lum[c]) / Math.max(1, (d - c) / w) * 2.4;
    src[i] = from[i] && x > 0 && y > 0 && x < w - 1 && y < h - 1 ? 1 : 0;
  }
  const m = nodes.length, px = new Int16Array(m), py = new Int16Array(m), nb = new Int32Array(m * 4).fill(-1), cp = [], ck = [], cw = [];
  for (let k = 0; k < m; k++) {
    const x = px[k] = nodes[k] % w, y = py[k] = (nodes[k] / w) | 0;
    for (let q = 0; q < 4; q++) { const X = x + STEP[q][0], Y = y + STEP[q][1]; if (X >= 0 && Y >= 0 && X < w && Y < h) nb[k * 4 + q] = node[Y * w + X]; }
    for (let j = -2; j <= 2; j++) for (let i = -2; i <= 2; i++) { const X = x + i, Y = y + j; if (X < 0 || Y < 0 || X >= w || Y >= h || !known[Y * w + X]) continue; cp.push(Y * w + X); ck.push(k); cw.push(i * i + j * j <= 1 ? 1 : 0.35); }
  }
  // Nivel de detalle: en una pared lisa no hay que inventar objetos
  const en = detail(rgb, known, w, h), ref = Float32Array.from(en), hole = new Uint8Array(n); for (const i of nodes) hole[i] = 1;
  seedRows(ref, known, hole, w, h, 1);
  return { w, h, rgb, known, want, from, F, lum, src, node, nodes, px, py, nb, cp, ck, cw, en, ref };
}
const differ = (F, a, b) => { a *= 5; b *= 5; const v = Math.abs(F[a] - F[b]) + Math.abs(F[a + 1] - F[b + 1]) + Math.abs(F[a + 2] - F[b + 2]) + Math.abs(F[a + 3] - F[b + 3]) + Math.abs(F[a + 4] - F[b + 4]); return v < TOP ? v : TOP; };
const fits = (L, x, y, dx, dy) => { const X = x + dx, Y = y + dy; return X >= 0 && Y >= 0 && X < L.w && Y < L.h && L.src[Y * L.w + X] === 1; };

// ---------- Corrimientos que vale la pena probar ----------
function candidates(L) {
  const { w, h, F, px, py, cp, ck, cw } = L, out = [], had = new Set();
  const add = (dx, dy) => { const k = dx * 4096 + dy; if (had.has(k) || Math.abs(dx) + Math.abs(dy) < 2) return; had.add(k); out.push([dx, dy]); };
  // a) Los que continúan lo que rodea al hueco. Se eligen de uno en uno: cada vez, el que explica más borde
  //    de lo que aún falta por explicar
  const all = [], edge = cp.map((_, c) => c).filter((c) => cw[c] === 1), every = Math.max(1, Math.round(edge.length / 260)), B = edge.filter((_, i) => i % every === 0), nb = B.length, my = Math.round(h * 0.22);
  for (let dy = -my; dy <= my; dy++) for (let dx = 4 - w; dx < w - 3; dx += dy ? 2 : 1) {
    const e = new Uint8Array(nb); let good = 0;
    for (let q = 0; q < nb; q++) {
      const c = B[q], p = cp[c], k = ck[c]; let v = TOP;
      if (fits(L, px[k], py[k], dx, dy) && fits(L, p % w, (p / w) | 0, dx, dy)) { v = Math.min(TOP, differ(F, p, p + dy * w + dx) + Math.abs(dy) * 120 / h); if (v < 60) good++; }
      e[q] = v;
    }
    if (good > 2) all.push([dx, dy, e]);
  }
  const best = new Float32Array(nb).fill(TOP);
  for (let t = 0; t < 45; t++) {
    let top = TOP * 0.3, at = -1;
    for (let a = 0; a < all.length; a++) { const e = all[a][2]; let g = 0; for (let q = 0; q < nb; q++) { const d = best[q] - e[q]; if (d > 0) g += d; } if (g > top) { top = g; at = a; } }
    if (at < 0) break;
    const [dx, dy, e] = all[at]; add(dx, dy); for (let q = 0; q < nb; q++) best[q] = Math.min(best[q], e[q]);
  }
  // b) Los que más se repiten en el cuarto (sillas, ventanas, losetas): cada trozo busca a su gemelo
  repeats(L, add);
  // c) De todos los tamaños, para que siempre haya de dónde copiar
  for (let k = 1; k <= 9; k++) for (const s of [-1, 1]) add(s * Math.round(w * k / 10), 0);
  if (L.nodes.some((_, k) => !out.some(([dx, dy]) => fits(L, px[k], py[k], dx, dy)))) for (let j = 1; j <= 9; j++) for (let i = -4; i <= 4; i += 2) for (const s of [-1, 1]) add(Math.round(w * i / 10), s * Math.round(h * j / 10));
  return out;
}
function repeats(L, add) {
  const w = L.w >> 1, h = L.h >> 1, n = w * h, C = new Float32Array(n), gx = new Float32Array(n), gy = new Float32Array(n), ok = new Uint8Array(n);
  for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) { let v = 0, k = 0; for (let j = 0; j < 2; j++) for (let i = 0; i < 2; i++) { const t = (y * 2 + j) * L.w + x * 2 + i; if (L.src[t]) { v += L.lum[t]; k++; } } if (k > 2) { ok[y * w + x] = 1; C[y * w + x] = v / k; } }
  for (let y = 1; y < h - 1; y++) for (let x = 1; x < w - 1; x++) { const i = y * w + x; if (!ok[i]) continue; if (ok[i - 1] && ok[i + 1]) gx[i] = C[i + 1] - C[i - 1]; if (ok[i - w] && ok[i + w]) gy[i] = C[i + w] - C[i - w]; }
  const best = new Float32Array(n).fill(Infinity), bx = new Int16Array(n), by = new Int16Array(n), min = (w / 12) ** 2, ry = Math.round(h * 0.2), E = new Float32Array(n), V = new Uint8Array(n), R = new Float32Array(n), K = new Uint8Array(n);
  for (let dy = -ry; dy <= ry; dy++) for (let dx = 0; dx < w * 0.8; dx++) {
    if (dx * dx + dy * dy < min || (!dx && dy < 0)) continue;
    E.fill(0); V.fill(0); R.fill(0); K.fill(0);
    for (let y = Math.max(0, -dy); y < Math.min(h, h - dy); y++) for (let x = 0; x < w - dx; x++) { const i = y * w + x, j = i + dy * w + dx; if (ok[i] && ok[j]) { V[i] = 1; E[i] = Math.abs(C[i] - C[j]) * 0.5 + Math.abs(gx[i] - gx[j]) + Math.abs(gy[i] - gy[j]); } }
    for (let y = 0; y < h; y++) for (let x = 2; x < w - 2; x++) { const i = y * w + x; K[i] = V[i - 2] + V[i - 1] + V[i] + V[i + 1] + V[i + 2]; R[i] = E[i - 2] + E[i - 1] + E[i] + E[i + 1] + E[i + 2]; }
    for (let y = 2; y < h - 2; y++) for (let x = 2; x < w - 2; x++) {
      const i = y * w + x; if (K[i - 2 * w] + K[i - w] + K[i] + K[i + w] + K[i + 2 * w] < 25) continue;
      const e = R[i - 2 * w] + R[i - w] + R[i] + R[i + w] + R[i + 2 * w] + Math.abs(dy) * 2, j = i + dy * w + dx;
      if (e < best[i]) { best[i] = e; bx[i] = dx; by[i] = dy; } if (e < best[j]) { best[j] = e; bx[j] = -dx; by[j] = -dy; }
    }
  }
  const HW = 2 * w + 1, HH = 2 * h + 1, hist = new Float32Array(HW * HH), sm = new Float32Array(HW * HH);
  for (let i = 0; i < n; i++) if (best[i] < Infinity) hist[(by[i] + h) * HW + bx[i] + w] += Math.min(1, (Math.abs(gx[i]) + Math.abs(gy[i])) / 12 + 0.15) * Math.exp(-best[i] / 300);
  for (let y = 1; y < HH - 1; y++) for (let x = 1; x < HW - 1; x++) { let v = 0; for (let j = -1; j <= 1; j++) for (let i = -1; i <= 1; i++) v += hist[(y + j) * HW + x + i] * (i || j ? 0.5 : 1); sm[y * HW + x] = v; }
  for (let t = 0; t < 30; t++) {
    let top = 0, at = -1; for (let i = 0; i < sm.length; i++) if (sm[i] > top) { top = sm[i]; at = i; } if (at < 0) break;
    const X = at % HW, Y = (at / HW) | 0; add((X - w) * 2, (Y - h) * 2);
    for (let j = Math.max(0, Y - 2); j <= Math.min(HH - 1, Y + 2); j++) for (let i = Math.max(0, X - 2); i <= Math.min(HW - 1, X + 2); i++) sm[j * HW + i] = 0;
  }
}

// Al pasar a tamaño completo cada corrimiento puede quedar un píxel desviado: se elige el que mejor empata
function refine(L, shifts, lab) {
  const { w, F, nodes, px, py, nb, cp, ck } = L, m = nodes.length, by = shifts.map(() => []), rim = shifts.map(() => []), out = shifts.map((s) => s.slice());
  for (let c = 0; c < cp.length; c++) if (lab[ck[c]] >= 0) by[lab[ck[c]]].push(cp[c]);
  for (let k = 0; k < m; k++) if (lab[k] >= 0) for (let q = 0; q < 4; q++) { const r = nb[k * 4 + q]; if (r >= 0 && lab[r] >= 0 && lab[r] !== lab[k]) rim[lab[k]].push(r); }
  for (let round = 0; round < 2; round++) for (let l = 0; l < shifts.length; l++) {
    let best = Infinity, pick = out[l];
    for (let j = -1; j <= 1; j++) for (let i = -1; i <= 1; i++) {
      const dx = shifts[l][0] + i, dy = shifts[l][1] + j, o = dy * w + dx; let e = (i || j ? 1 : 0) * 20;
      for (const p of by[l]) e += fits(L, p % w, (p / w) | 0, dx, dy) ? differ(F, p, p + o) : TOP * 0.5;
      if (round) for (const r of rim[l]) { const s = out[lab[r]]; if (fits(L, px[r], py[r], dx, dy) && fits(L, px[r], py[r], s[0], s[1])) e += differ(F, nodes[r] + o, nodes[r] + s[1] * w + s[0]); }
      if (e < best) { best = e; pick = [dx, dy]; }
    }
    out[l] = pick;
  }
  return out;
}

// ---------- Costuras: corte de grafo (expansión alfa) ----------
// start: de qué trozo parte cada nodo; entonces cada trozo solo puede crecer unos píxeles alrededor de donde ya está
function cutSeams(L, shifts, start, rounds) {
  const { w, h, F, nodes, px, py, nb, cp, ck, cw, en, ref } = L, m = nodes.length, K = shifts.length, un = new Float32Array(m * K).fill(INF), ok = new Uint8Array(m * K), off = shifts.map(([dx, dy]) => dy * w + dx);
  const near = start && shifts.map((_, l) => {              // zona permitida de cada trozo
    const a = new Uint8Array(m); let front = []; for (let k = 0; k < m; k++) if (start[k] === l) { a[k] = 1; front.push(k); }
    for (let r = 0; r < 5; r++) { const next = []; for (const k of front) for (let q = 0; q < 4; q++) { const j = nb[k * 4 + q]; if (j >= 0 && !a[j]) { a[j] = 1; next.push(j); } } front = next; }
    return a;
  });
  for (let l = 0; l < K; l++) {
    // Copiar de la misma altura: la mesa sigue derecha y las sillas quedan en el piso. De otra altura, solo si hace falta
    const [dx, dy] = shifts[l], o = off[l], tall = 24 * (1 - Math.exp(-Math.abs(dy) / h * 12));
    for (let k = 0; k < m; k++) if (fits(L, px[k], py[k], dx, dy)) { ok[k * K + l] = 1; if (!near || near[l][k]) un[k * K + l] = tall + Math.max(0, en[nodes[k] + o] - ref[nodes[k]] - 4); }
    for (let c = 0; c < cp.length; c++) { const i = ck[c] * K + l, p = cp[c]; if (un[i] < INF) un[i] += cw[c] * (fits(L, p % w, (p / w) | 0, dx, dy) ? differ(F, p, p + o) : TOP); }
  }
  // Partida: lo que mejor encaja en cada punto, o lo que ya había
  const lab = new Int16Array(m).fill(NONE); let some = false;
  for (let k = 0; k < m; k++) { let b = INF; if (start && start[k] >= 0 && un[k * K + start[k]] < INF) lab[k] = start[k]; else for (let l = 0; l < K; l++) if (un[k * K + l] < b) { b = un[k * K + l]; lab[k] = l; } if (lab[k] >= 0) some = true; }
  if (!some) return null;
  // Cuánto se nota la costura entre los nodos k y r si uno usa el trozo a y el otro el b
  const seam = (k, r, a, b) => (a === b ? 0 : 6 + (ok[k * K + a] && ok[k * K + b] ? differ(F, nodes[k] + off[a], nodes[k] + off[b]) : TOP) + (ok[r * K + a] && ok[r * K + b] ? differ(F, nodes[r] + off[a], nodes[r] + off[b]) : TOP));
  const cap = new Float32Array(m * 4), tr = new Float32Array(m), dist = new Int32Array(m), cur = new Uint8Array(m), queue = new Int32Array(m), path = new Int32Array(m + 1), EPS = 1e-3;
  // ¿Qué nodos conviene pasar al trozo "al"? Es un corte mínimo: se resuelve con flujo máximo
  const expand = (al) => {
    cap.fill(0); let any = false;
    for (let k = 0; k < m; k++) { const l = lab[k], u = un[k * K + al]; tr[k] = l < 0 || l === al ? 0 : u >= INF ? INF : u - un[k * K + l]; if (u < INF && l >= 0 && l !== al) any = true; }
    if (!any) return 0;
    for (let k = 0; k < m; k++) if (lab[k] >= 0) for (let q = 1; q < 4; q += 2) {
      const r = nb[k * 4 + q]; if (r < 0 || lab[r] < 0) continue; const a = lab[k], b = lab[r]; if (a === al && b === al) continue;
      if (tr[k] >= INF / 2 && tr[r] >= INF / 2) continue;
      const A = seam(k, r, a, b), B = seam(k, r, a, al), C = seam(k, r, al, b); tr[k] += C - A; tr[r] -= C; if (B + C > A) cap[k * 4 + q] += B + C - A;
    }
    for (;;) {                                               // tr > 0: cuesta cambiar · tr < 0: conviene cambiar
      dist.fill(-1); let a = 0, z = 0, reach = false; for (let k = 0; k < m; k++) if (lab[k] >= 0 && tr[k] < -EPS) { dist[k] = 0; queue[z++] = k; }
      while (a < z) { const v = queue[a++]; if (tr[v] > EPS) reach = true; for (let q = 0; q < 4; q++) { const r = nb[v * 4 + q]; if (r >= 0 && dist[r] < 0 && cap[r * 4 + BACK[q]] > EPS) { dist[r] = dist[v] + 1; queue[z++] = r; } } }
      if (!reach) break;
      cur.fill(0);
      for (let i = 0; i < z; i++) { const s = queue[i]; while (tr[s] > EPS && dist[s] > 0) {
        let n = 0, v = s, end = false; path[0] = s;
        for (;;) {
          if (tr[v] < -EPS) { end = true; break; }
          let go = -1; for (; cur[v] < 4; cur[v]++) { const r = nb[v * 4 + cur[v]]; if (r >= 0 && dist[r] === dist[v] - 1 && cap[v * 4 + cur[v]] > EPS) { go = r; break; } }
          if (go >= 0) path[++n] = v = go; else { dist[v] = -2; if (!n) break; v = path[--n]; cur[v]++; }
        }
        if (!end) break;
        let f = Math.min(tr[s], -tr[v]); for (let j = 0; j < n; j++) f = Math.min(f, cap[path[j] * 4 + cur[path[j]]]);
        for (let j = 0; j < n; j++) { const p = path[j], q = cur[p]; cap[p * 4 + q] -= f; cap[path[j + 1] * 4 + BACK[q]] += f; }
        tr[s] -= f; tr[v] += f;
      } }
    }
    let moved = 0; for (let k = 0; k < m; k++) if (dist[k] >= 0 && lab[k] !== al && un[k * K + al] < INF) { lab[k] = al; moved++; }
    return moved;
  };
  for (let t = 0; t < rounds; t++) { let moved = 0; for (let l = 0; l < K; l++) moved += expand(l); if (moved < m * 0.005) break; }
  return lab;
}

// Iguala el tono de cada trozo copiado con lo que tiene al lado (Poisson: conserva el detalle de la
// copia y reparte la diferencia). Si la diferencia es grande es un borde de verdad y se respeta:
// así el color de un objeto no se derrama sobre la pared.
function matchTones(img, known, want, X, Y, w, h) {
  const n = w * h, hole = [], idx = new Int32Array(n).fill(-1), TH = 26;
  for (let i = 0; i < n; i++) if (want[i] && !known[i] && X[i] !== NONE) { idx[i] = hole.length; hole.push(i); }
  const m = hole.length, nb = new Int32Array(m * 4).fill(-1), df = new Float32Array(m * 12), t = new Float32Array(m * 3);
  const at = (i) => (idx[i] >= 0 ? Y[i] * w + X[i] : i);                      // de dónde sale el color de i
  const step = [[-1, 0], [1, 0], [0, -1], [0, 1]];
  for (let k = 0; k < m; k++) {
    const i = hole[k], x = i % w, y = (i / w) | 0, a = at(i);
    for (let q = 0; q < 4; q++) {
      const xx = x + step[q][0], yy = y + step[q][1]; if (xx < 0 || yy < 0 || xx >= w || yy >= h) continue;
      const j = yy * w + xx; if (idx[j] < 0 && !known[j]) continue;
      const b = at(j), d = yy === y ? step[q][0] : step[q][1] * w;
      // Lo que cada trozo "esperaba" ver al otro lado de la costura, contra lo que hay
      let best = Infinity, use = -1;
      const p1 = a + d, p2 = b - d;
      const ok1 = p1 >= 0 && p1 < n && known[p1], ok2 = p2 >= 0 && p2 < n && known[p2];
      if (ok1) { const e = Math.abs(img[p1 * 3] - img[b * 3]) + Math.abs(img[p1 * 3 + 1] - img[b * 3 + 1]) + Math.abs(img[p1 * 3 + 2] - img[b * 3 + 2]); if (e < best) { best = e; use = 0; } }
      if (ok2) { const e = Math.abs(img[p2 * 3] - img[a * 3]) + Math.abs(img[p2 * 3 + 1] - img[a * 3 + 1]) + Math.abs(img[p2 * 3 + 2] - img[a * 3 + 2]); if (e < best) { best = e; use = 1; } }
      if (use < 0 || best > TH * 3) continue;
      // diferencia de tono (j menos i) que hay que repartir
      const e = (k * 4 + q) * 3; let lo = 1e9, hi = -1e9;
      for (let c = 0; c < 3; c++) { const v = use ? img[p2 * 3 + c] - img[a * 3 + c] : img[b * 3 + c] - img[p1 * 3 + c]; df[e + c] = v; lo = Math.min(lo, v); hi = Math.max(hi, v); }
      if (hi - lo > 14) continue;                              // cambia el color, no solo la luz: es otra cosa
      nb[k * 4 + q] = j;
    }
  }
  for (let it = 0; it < 160; it++) for (let kk = 0; kk < m; kk++) {
    const k = it & 1 ? m - 1 - kk : kk; let c0 = 0, c1 = 0, c2 = 0, s = 0;
    for (let q = 0; q < 4; q++) {
      const j = nb[k * 4 + q]; if (j < 0) continue;
      const e = (k * 4 + q) * 3, z = idx[j]; s++;
      c0 += (z >= 0 ? t[z * 3] : 0) + df[e]; c1 += (z >= 0 ? t[z * 3 + 1] : 0) + df[e + 1]; c2 += (z >= 0 ? t[z * 3 + 2] : 0) + df[e + 2];
    }
    if (!s) continue;
    s += 0.003;                                              // evita que el tono se vaya desviando lejos del borde
    const o = k * 3, W = 1.7; t[o] += W * (c0 / s - t[o]); t[o + 1] += W * (c1 / s - t[o + 1]); t[o + 2] += W * (c2 / s - t[o + 2]);
  }
  const out = new Float32Array(n * 3), L = 34;
  for (let k = 0; k < m; k++) for (let c = 0; c < 3; c++) out[hole[k] * 3 + c] = Math.max(-L, Math.min(L, t[k * 3 + c]));
  return out;
}

// Primera aproximación: unir cada fila de lado a lado (las líneas horizontales del cuarto continúan)
function seedRows(img, known, isHole, w, h, ch = 3) {
  const conf = new Float32Array(w * h), tmp = new Float32Array(w * h * ch);
  for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {
    const i = y * w + x; if (!isHole[i]) continue;
    let l = x, r = x, u = y; while (l >= 0 && !known[y * w + l]) l--; while (r < w && !known[y * w + r]) r++; while (u >= 0 && !known[u * w + x]) u--;
    let a = 0; const add = (j, d, k) => { const q = k / (d * d); a += q; for (let c = 0; c < ch; c++) tmp[i * ch + c] += img[j * ch + c] * q; };
    if (l >= 0) add(y * w + l, x - l, 1); if (r < w) add(y * w + r, r - x, 1); if (u >= 0) add(u * w + x, y - u, 0.35);
    conf[i] = a;
  }
  const mean = new Float64Array(ch); let m = 0;
  for (let i = 0; i < w * h; i++) if (known[i]) { for (let c = 0; c < ch; c++) mean[c] += img[i * ch + c]; m++; }
  for (let i = 0; i < w * h; i++) if (isHole[i]) for (let c = 0; c < ch; c++) img[i * ch + c] = conf[i] > 0 ? tmp[i * ch + c] / conf[i] : mean[c] / Math.max(1, m);
}

// Nivel de detalle: desviación del brillo en un vecindario de 5x5 (solo donde se conoce el fondo)
function detail(img, known, w, h) {
  const o = new Float32Array(w * h);
  for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {
    if (!known[y * w + x]) continue;
    let s = 0, q = 0, n = 0;
    for (let j = Math.max(0, y - 2); j <= Math.min(h - 1, y + 2); j++) for (let i = Math.max(0, x - 2); i <= Math.min(w - 1, x + 2); i++) {
      const t = j * w + i; if (!known[t]) continue;
      const v = img[t * 3] * 0.3 + img[t * 3 + 1] * 0.59 + img[t * 3 + 2] * 0.11; s += v; q += v * v; n++;
    }
    o[y * w + x] = Math.sqrt(Math.max(0, q / n - (s / n) * (s / n)));
  }
  return o;
}

function shrink(L) {
  const w = L.w >> 1, h = L.h >> 1, rgb = new Float32Array(w * h * 3), known = new Uint8Array(w * h), want = new Uint8Array(w * h), from = new Uint8Array(w * h);
  for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {
    let r = 0, g = 0, b = 0, k = 0, q = 0, f = 0;
    for (let j = 0; j < 2; j++) for (let i = 0; i < 2; i++) {
      const s = (2 * y + j) * L.w + 2 * x + i; q |= L.want[s]; f += L.from[s];
      if (L.known[s]) { r += L.rgb[s * 3]; g += L.rgb[s * 3 + 1]; b += L.rgb[s * 3 + 2]; k++; }
    }
    const o = y * w + x; want[o] = q; from[o] = f >= 3 ? 1 : 0;
    if (k >= 3) { known[o] = 1; rgb[o * 3] = r / k; rgb[o * 3 + 1] = g / k; rgb[o * 3 + 2] = b / k; }
  }
  return { w, h, rgb, known, want, from };
}
// ---------- Web Worker ----------
if (typeof WorkerGlobalScope !== "undefined" && self instanceof WorkerGlobalScope) {
  self.onmessage = ({ data }) => {
    const { id, x0, y0, w, h, rgb, known, want, clear } = data;
    const r = inpaint(rgb, known, want, w, h, clear);
    self.postMessage({ id, x0, y0, w, h, x: r && r.x, y: r && r.y, tone: r && r.tone });
  };
}
