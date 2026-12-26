// Cuerpo ASCII 3D — segmentación de persona con MediaPipe + render WebGL (three.js).
// El fondo es el video real de la cámara; el cuerpo se convierte en letras 3D de verdad
// (extruidas, con bisel, luz, reflejos y sombras) que luego se deshacen y te vuelven transparente.
//
// Cómo se logra la transparencia: la cámara va guardando el fondo real (lienzo). track.js lo mantiene
// alineado aunque muevas el teléfono, backdrop.js decide qué aprender y corrige la luz, y fill.js
// completa con trozos reales lo que nunca se vio. Al final tu cuerpo se cambia por ese fondo.
import * as THREE from "three";
import { RoomEnvironment } from "three/addons/environments/RoomEnvironment.js";
import { CameraTracker, inv3, mul3 } from "./track.js?v=9";
import { Backdrop, distanceTo, CELL } from "./backdrop.js?v=9";
import { FilesetResolver, ImageSegmenter } from "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14/vision_bundle.mjs";

const WASM_URL = "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14/wasm";
const MODEL_URL = "https://storage.googleapis.com/mediapipe-models/image_segmenter/selfie_segmenter/float16/latest/selfie_segmenter.tflite";

// Mismo conjunto de caracteres que el sketch original
const CHAR_POOL = [" ", ".", "-", "=", "+", "π", "ℏ", "ψ", "λ", "Ω", "Σ", "∞", "∇", "42", "137", "e", "c", "G", "X", "Z", "Q", "M", "CIA", "MK", "UFO"];
const SLOTS = 20;            // caracteres activos (como asciiChars en el original)
const SHUFFLE_MS = 250;      // ≈ cada 15 frames a 60 fps
const SEG_SIZE = 256;        // resolución de entrada para la segmentación (lado mayor)
const PLATE_SIZE = 1280;     // resolución del fondo guardado (lado mayor de lo que se ve)
const MARGIN = 0.28;         // el lienzo es más grande que la pantalla: sitio para cuando mueves el teléfono
const MAX_GLYPHS = 3600;     // tope de letras 3D en pantalla (rendimiento en teléfonos)
const WARMUP_FRAMES = 15;    // cuadros sin aprender el fondo al arrancar (el modelo aún no ve bien)
const HOLD_MS = 3000;        // el cuerpo completo en código antes de empezar a deshacerse
const FADE_WIN = 0.22;       // cuánto tarda en irse cada letra (fracción del total)
const BODY_FADE = 0.7;       // el cuerpo ya es del todo transparente en esta fracción del total
const WAIT_MS = 12000;       // cuánto se espera a que salgas del cuadro antes de seguir de todos modos
const NEAR = 96;             // hasta qué distancia del cuerpo (px de la imagen pequeña) se busca su sombra
const READY = 0.97;          // fracción del fondo detrás de ti que hay que haber visto

const PALETTES = {
  cyan:   { body: "#4fe3f5", glow: "#19f6ff" },
  matrix: { body: "#3ff58a", glow: "#00ff66" },
  fire:   { body: "#ffb347", glow: "#ff7a00" },
  mono:   { body: "#e8ecf5", glow: "#9fb3ff" },
};

// ---------- DOM ----------
const $ = (id) => document.getElementById(id);
const video = $("video"), stage = $("stage");
const guide = { box: $("guide"), text: $("guideText"), bar: $("guideBar"), skip: $("skip") };
const ui = { bg: $("bgInfo"), dur: $("dur"), cell: $("cell"), depth: $("depth"), spin: $("spin"), palette: $("palette"), finish: $("finish"), fps: $("fps") };

// Canvas pequeño (CPU): entrada para la segmentación y para leer el brillo
const seg = document.createElement("canvas");
const segCtx = seg.getContext("2d", { willReadFrequently: true });
// Cuadro completo de la cámara, congelado en el mismo instante que se segmenta
const frameCanvas = document.createElement("canvas");
const frameCtx = frameCanvas.getContext("2d");
// Reducción en pasos a la mitad: la imagen pequeña queda limpia (sin dientes) y el seguimiento es preciso
const halfA = document.createElement("canvas"), halfB = document.createElement("canvas");
const ctxA = halfA.getContext("2d"), ctxB = halfB.getContext("2d");
// Muestra 1:1 para medir el grano de la cámara
const grain = document.createElement("canvas"); grain.width = grain.height = 48;
const grainCtx = grain.getContext("2d", { willReadFrequently: true });

// ---------- Estado ----------
let segmenter, stream, facing = "user";
let W = 0, H = 0, DPR = 1, cell = 12, cols = 0, rows = 0;
let crop = { x: 0, y: 0, w: 1, h: 1 };
let mask = new Float32Array(0);          // máscara suavizada (temporal)
let hold = new Float32Array(0);          // por dónde anduvo el cuerpo hace un instante
let distNow = new Float32Array(0), distHold = new Float32Array(0); // distancia al cuerpo (px)
let gray = new Float32Array(0), blocked = new Uint8Array(0);
let maskData = new Uint8Array(0);        // R: cuerpo, G: zona a borrar, A: cercanía al cuerpo
let cellIdx = new Int32Array(0);         // celda -> índice en la máscara
let slots = new Uint8Array(SLOTS);       // índices a CHAR_POOL
let lastShuffle = 0, lastVideoTime = -1, framesSeen = 0;
let person = false, nobody = false;      // ¿hay alguien en el cuadro? (entre una y otra: entrando o saliendo)
let pivotX = 0, pivotY = 0;
let px = new Uint8ClampedArray(0);       // píxeles del cuadro pequeño
let tracker, backdrop, plateKey = "", noise = 2.2, badFrames = 0;
// Desintegración: el código aparece, espera a tener el fondo y luego se deshace hasta desaparecer
let dissolveStart = 0, bodySince = 0, goneSince = 0, skipWait = false;
let rndA = new Float32Array(0), rndB = new Float32Array(0), rndC = new Float32Array(0);
let kCell = new Float32Array(0);
// Relleno de lo que nunca se vio (en un hilo aparte)
let filler = null, fillBusy = false, fillEpoch = 0, fillLast = 0, synthFrames = 0;

// ---------- WebGL ----------
let renderer, halfFloat = false;
const quadScene = new THREE.Scene(), quadCam = new THREE.OrthographicCamera(-1, 1, 1, -1, 0, 1);
const quad = new THREE.Mesh(new THREE.PlaneGeometry(2, 2));
quad.frustumCulled = false;
quadScene.add(quad);
let videoTex, maskTex, rateTex, showTex, gainTex, softTex, offTex, toneTex;
let plateRT, synthRT, PW = 0, PH = 0;    // fondo real guardado · relleno de lo no visto
// Escena 3D de las letras
const scene3 = new THREE.Scene();
const camera3 = new THREE.PerspectiveCamera(30, 1, 10, 40000);
const group = new THREE.Group();
scene3.add(group);
let glyphMeshes = [], glyphInfo = [], glyphMat, keyLight, rimLight, shadowPlane;
const _m = new THREE.Matrix4(), _p = new THREE.Vector3(), _q = new THREE.Quaternion(), _s = new THREE.Vector3(), _e = new THREE.Euler();
const _c = new THREE.Color(), baseColor = new THREE.Color();

// ---------- Shaders ----------
const VERT = /* glsl */`varying vec2 vUv; void main() { vUv = uv; gl_Position = vec4(position.xy, 0.0, 1.0); }`;
// s = pantalla (0..1, y hacia abajo) · p = lienzo (0..1, y hacia abajo). Los render targets van con y hacia arriba.
const COMMON = /* glsl */`
  varying vec2 vUv;
  uniform vec4 uCrop;     // recorte del video (normalizado)
  uniform float uMirror;
  vec2 flipY(vec2 s) { return vec2(s.x, 1.0 - s.y); }
  vec2 videoUV(vec2 s) { float x = uMirror > 0.5 ? 1.0 - s.x : s.x; return vec2(uCrop.x + x * uCrop.z, uCrop.y + s.y * uCrop.w); }
  vec2 project(mat3 m, vec2 v) { vec3 q = m * vec3(v, 1.0); return q.xy / q.z; }
  // La cámara cambia la exposición sola: factor por zona (gain) y curva (los oscuros cambian más que los claros)
  uniform float uCurve;
  vec3 curve(vec3 c, float e) { return c * pow(max(dot(c, vec3(0.299, 0.587, 0.114)), 0.02) / 0.502, e); }
  float inside(vec2 v) { return step(0.0, v.x) * step(0.0, v.y) * step(v.x, 1.0) * step(v.y, 1.0); }
  float max3(vec3 v) { return max(v.x, max(v.y, v.z)); }
  float hash(vec2 p) { p = fract(p * vec2(123.34, 456.21)); p += dot(p, p + 45.32); return fract(p.x * p.y); }
  float vnoise(vec2 p) {
    vec2 i = floor(p), f = fract(p); f = f * f * (3.0 - 2.0 * f);
    return mix(mix(hash(i), hash(i + vec2(1, 0)), f.x), mix(hash(i + vec2(0, 1)), hash(i + vec2(1, 1)), f.x), f.y);
  }
  // Muestreo Catmull-Rom: mover el fondo unas fracciones de píxel sin que pierda nitidez
  vec4 sharp(sampler2D t, vec2 uv, vec2 size) {
    vec2 sp = uv * size, tc = floor(sp - 0.5) + 0.5, f = sp - tc;
    vec2 w0 = f * (-0.5 + f * (1.0 - 0.5 * f)), w1 = 1.0 + f * f * (-2.5 + 1.5 * f), w2 = f * (0.5 + f * (2.0 - 1.5 * f)), w3 = f * f * (-0.5 + 0.5 * f);
    vec2 w12 = w1 + w2, a = (tc - 1.0) / size, b = (tc + w2 / w12) / size, c = (tc + 2.0) / size;
    float k1 = w12.x * w0.y, k2 = w0.x * w12.y, k3 = w12.x * w12.y, k4 = w3.x * w12.y, k5 = w12.x * w3.y;
    return (texture2D(t, vec2(b.x, a.y)) * k1 + texture2D(t, vec2(a.x, b.y)) * k2 + texture2D(t, b) * k3
          + texture2D(t, vec2(c.x, b.y)) * k4 + texture2D(t, vec2(b.x, c.y)) * k5) / (k1 + k2 + k3 + k4 + k5);
  }
`;
const U = (o) => Object.fromEntries(Object.entries(o).map(([k, value]) => [k, { value }]));
const sharedU = () => U({ uCrop: new THREE.Vector4(0, 0, 1, 1), uMirror: 1, uCurve: 0 });
const over = {                            // mezcla "encima" con color ya multiplicado por su alfa
  blending: THREE.CustomBlending, blendEquation: THREE.AddEquation,
  blendSrc: THREE.OneFactor, blendDst: THREE.OneMinusSrcAlphaFactor,
  blendSrcAlpha: THREE.OneFactor, blendDstAlpha: THREE.OneMinusSrcAlphaFactor,
  depthTest: false, depthWrite: false,
};
const plain = { blending: THREE.NoBlending, depthTest: false, depthWrite: false };

// 1) Guardar el fondo: cada punto del lienzo busca dónde está ahora en la cámara y se aprende con la
//    rapidez que decidió backdrop.js.  rgb = color * confianza; a = confianza (cuánto se ha visto).
const learnMat = new THREE.ShaderMaterial({
  vertexShader: VERT, ...over,
  fragmentShader: COMMON + /* glsl */`
    uniform sampler2D uVideo, uRate, uGain, uSoft; uniform mat3 uP2F; uniform vec2 uVideoPx, uCellK;
    void main() {
      vec2 p = flipY(vUv); float r = texture2D(uRate, p).r;
      vec2 s = project(uP2F, p);
      s += vec2(texture2D(uGain, s * uCellK).a, texture2D(uSoft, s * uCellK).a);   // lo que falta por mover en esta zona
      if (r < 0.002 || inside(s) < 0.5) discard;
      vec3 live = clamp(sharp(uVideo, videoUV(s), uVideoPx).rgb, 0.0, 1.0) / texture2D(uGain, s * uCellK).rgb;
      live = curve(live, -uCurve / (1.0 + uCurve));
      gl_FragColor = vec4(live * r, r);
    }`,
  uniforms: { ...sharedU(), ...U({ uVideo: null, uRate: null, uGain: null, uSoft: null, uP2F: new THREE.Matrix3(), uVideoPx: new THREE.Vector2(1, 1), uCellK: new THREE.Vector2(1, 1) }) },
});

// 2) Relleno: cada punto que nunca se vio copia, a resolución completa, el trozo de fondo real que
//    eligió fill.js (con el tono igualado). Se mezclan los 4 vecinos para que no haya escalones.
const synthMat = new THREE.ShaderMaterial({
  vertexShader: VERT, ...over,
  fragmentShader: COMMON + /* glsl */`
    uniform sampler2D uPlate, uOff, uTone; uniform vec2 uGrid; uniform float uMix;
    void main() {
      vec2 p = flipY(vUv), g = p * uGrid - 0.5, b = floor(g), f = g - b; vec4 acc = vec4(0.0);
      for (int j = 0; j < 2; j++) for (int i = 0; i < 2; i++) {
        vec2 o = vec2(float(i), float(j)), c = (b + o + 0.5) / uGrid; vec4 d = texture2D(uOff, c);
        if (d.z < 0.5) continue;
        vec4 P = texture2D(uPlate, flipY(p + d.xy / uGrid)); if (P.a < 0.3) continue;
        float w = (i == 1 ? f.x : 1.0 - f.x) * (j == 1 ? f.y : 1.0 - f.y) + 1e-4;
        acc += vec4(P.rgb / P.a + texture2D(uTone, c).rgb, 1.0) * w;
      }
      if (acc.a < 1e-4) discard;
      gl_FragColor = vec4(clamp(acc.rgb / acc.a, 0.0, 1.0), 1.0) * uMix;
    }`,
  uniforms: { ...sharedU(), ...U({ uPlate: null, uOff: null, uTone: null, uGrid: new THREE.Vector2(1, 1), uMix: 1 }) },
});

// Mover el lienzo cuando la cámara se aleja de donde empezó
const moveMat = new THREE.ShaderMaterial({
  vertexShader: VERT, ...plain,
  fragmentShader: COMMON + /* glsl */`
    uniform sampler2D uSrc; uniform mat3 uMove;
    void main() { vec2 p = project(uMove, flipY(vUv)); gl_FragColor = inside(p) > 0.5 ? texture2D(uSrc, flipY(p)) : vec4(0.0); }`,
  uniforms: { ...sharedU(), ...U({ uSrc: null, uMove: new THREE.Matrix3() }) },
});

// 3) Pantalla: la cámara en vivo y, donde está tu cuerpo, el fondo real que hay detrás.
const compMat = new THREE.ShaderMaterial({
  vertexShader: VERT, ...plain, toneMapped: false,
  fragmentShader: COMMON + /* glsl */`
    uniform sampler2D uVideo, uMask, uPlate, uSynth, uSoft, uGain, uShow;
    uniform mat3 uF2P; uniform vec2 uPlatePx, uVideoPx, uCellK, uScreen, uTexel;
    uniform float uTime, uFade, uSil, uGlass, uHasPlate, uNoise;
    void main() {
      vec2 s = flipY(vUv);
      vec4 m = texture2D(uMask, s);                 // r: cuerpo, g: zona a borrar, a: cercanía
      vec3 live = texture2D(uVideo, videoUV(s)).rgb;
      vec3 col = live * (1.0 - m.r * 0.82 * uSil);  // el cuerpo se oscurece bajo las letras
      float fade = uFade * uHasPlate;
      if (fade > 0.0 && m.g + m.a > 0.0) {
        vec4 G = texture2D(uGain, s * uCellK), S = texture2D(uSoft, s * uCellK); vec2 bend = vec2(G.a, S.a); vec3 gain = G.rgb;
        vec2 p = project(uF2P, s - bend);
        // Modo cristal: la luz se dobla un poco al atravesarte
        vec2 n = vec2(vnoise(s * vec2(36.0, 24.0) + uTime * 0.8), vnoise(s * vec2(29.0, 31.0) - uTime * 0.6)) - 0.5;
        p += n * 0.02 * uGlass * fade * m.g;
        vec4 P = sharp(uPlate, flipY(p), uPlatePx); vec4 Y = texture2D(uSynth, flipY(p));
        // ¿Aquí va lo que se vio de verdad (seen) o el relleno (made)? El paso de uno a otro se difumina
        vec2 K = (texture2D(uShow, p).rg * 2.0 + texture2D(uShow, p + vec2(uTexel.x, 0.0)).rg + texture2D(uShow, p - vec2(uTexel.x, 0.0)).rg + texture2D(uShow, p + vec2(0.0, uTexel.y)).rg + texture2D(uShow, p - vec2(0.0, uTexel.y)).rg) / 6.0 * inside(p);
        float seen = smoothstep(0.5, 0.97, K.r), made = smoothstep(0.03, 0.5, K.g);
        vec3 real = curve(P.rgb / max(P.a, 1e-3), uCurve) * gain, guess = curve(S.rgb * (1.0 - Y.a) + Y.rgb, uCurve) * gain;
        // Zona a cambiar: el cuerpo; alrededor, si el fondo de ahí es conocido, una franja ancha que se va
        // perdiendo poco a poco (así no hay un borde con tu forma); y cerca, todo lo que no coincida con el
        // fondo: cabello suelto, lentes, algo en la mano. El relleno se queda fijo aunque te balancees.
        float diff = smoothstep(0.035, 0.08, max3(abs(live - real)));
        float zone = max(max(m.g, made * smoothstep(0.35, 0.55, m.a)), seen * max(smoothstep(0.50, 0.86, m.a), smoothstep(0.42, 0.58, m.a) * diff));
        // Tu sombra en la pared también te delata: oscurece los tres colores por igual, y así se reconoce
        if (seen > 0.0 && zone < 1.0) {
          vec3 a = live, b = real;
          for (int i = 0; i < 4; i++) {
            vec2 o = vec2(i < 2 ? -1.0 : 1.0, i == 0 || i == 2 ? -1.0 : 1.0) * 4.0 / uScreen; vec4 Q = texture2D(uPlate, flipY(project(uF2P, s + o - bend)));
            a += texture2D(uVideo, videoUV(s + o)).rgb; b += curve(Q.rgb / max(Q.a, 1e-3), uCurve) * gain;
          }
          vec3 q = a / max(b, 0.05); float k = dot(q, vec3(1.0 / 3.0));
          float shade = smoothstep(0.012, 0.04, 1.0 - k) * smoothstep(0.35, 0.5, k) * (1.0 - smoothstep(0.07, 0.15, max3(abs(q - k)) / k));
          zone = max(zone, seen * smoothstep(0.0, 0.25, m.a) * shade);
        }
        vec3 bg = mix(guess, real, seen);
        vec2 v = floor(videoUV(s) * uVideoPx); float t = floor(uTime * 30.0);
        float g = hash(v + t) + hash(v + vec2(1.0, 0.0) + t) + hash(v + vec2(0.0, 1.0) + t) + hash(v + vec2(1.0) + t) - 2.0;
        bg += g * uNoise;                           // mismo grano que la cámara: el parche no se ve congelado
        float rim = clamp(4.0 * m.g * (1.0 - m.g), 0.0, 1.0);
        bg += vec3(0.9, 0.97, 1.0) * rim * uGlass * 0.10;
        col = mix(col, bg, zone * fade);
      }
      gl_FragColor = vec4(col, 1.0);
    }`,
  uniforms: {
    ...sharedU(), ...U({ uVideo: null, uMask: null, uPlate: null, uSynth: null, uSoft: null, uGain: null, uShow: null, uTexel: new THREE.Vector2(1, 1), uF2P: new THREE.Matrix3(),
      uPlatePx: new THREE.Vector2(1, 1), uVideoPx: new THREE.Vector2(1, 1), uCellK: new THREE.Vector2(1, 1), uScreen: new THREE.Vector2(1, 1), uTime: 0, uFade: 0, uSil: 1, uGlass: 0, uHasPlate: 0, uNoise: 0.01 }),
  },
});
const videoMats = [learnMat, compMat];

function pass(material, target) {
  quad.material = material;
  renderer.setRenderTarget(target);
  renderer.render(quadScene, quadCam);
}
const makeRT = (w, h, type) => new THREE.WebGLRenderTarget(w, h, {
  type, minFilter: THREE.LinearFilter, magFilter: THREE.LinearFilter, depthBuffer: false, generateMipmaps: false,
});

// ---------- Letras 3D ----------
async function buildGlyphs() {
  const data = await (await fetch("glyphs.json")).json();
  // Metal pulido con un poco de brillo propio: refleja el entorno y tiene cantos de luz
  glyphMat = new THREE.MeshStandardMaterial({ color: 0xffffff, metalness: 0.85, roughness: 0.2, emissive: 0x000000, emissiveIntensity: 0.1, envMapIntensity: 0.8 });
  glyphInfo = data.tokens.map((tok) => ({ w: tok.w, h: tok.h }));
  glyphMeshes = data.tokens.map((tok) => {
    if (!tok.cmds.length) return null;
    const sp = new THREE.ShapePath();
    for (const c of tok.cmds) {
      if (c[0] === "M") sp.moveTo(c[1], c[2]);
      else if (c[0] === "L") sp.lineTo(c[1], c[2]);
      else if (c[0] === "Q") sp.quadraticCurveTo(c[1], c[2], c[3], c[4]);
      else if (c[0] === "C") sp.bezierCurveTo(c[1], c[2], c[3], c[4], c[5], c[6]);
    }
    // Extruidas con bisel: tienen caras laterales y cantos que atrapan la luz
    const geo = new THREE.ExtrudeGeometry(sp.toShapes(), { depth: 0.42, bevelEnabled: true, bevelThickness: 0.06, bevelSize: 0.035, bevelSegments: 1, curveSegments: 3 });
    geo.translate(0, 0, -0.21);
    const mesh = new THREE.InstancedMesh(geo, glyphMat, MAX_GLYPHS);
    mesh.instanceMatrix.setUsage(THREE.DynamicDrawUsage);
    mesh.setColorAt(0, _c.set(1, 1, 1));
    mesh.instanceColor.setUsage(THREE.DynamicDrawUsage);
    mesh.count = 0;
    mesh.castShadow = true;
    mesh.receiveShadow = true;   // las letras se hacen sombra entre ellas
    mesh.frustumCulled = false;
    group.add(mesh);
    return mesh;
  });
}

function setupScene3() {
  const pmrem = new THREE.PMREMGenerator(renderer);
  scene3.environment = pmrem.fromScene(new RoomEnvironment(), 0.04).texture;
  scene3.add(new THREE.HemisphereLight(0xffffff, 0x0d1418, 0.05));
  keyLight = new THREE.DirectionalLight(0xffffff, 3.0);
  keyLight.castShadow = true;
  keyLight.shadow.mapSize.set(1024, 1024);
  keyLight.shadow.bias = -0.0004;
  keyLight.shadow.normalBias = 1.5;
  scene3.add(keyLight, keyLight.target);
  // Luz de contorno del color de la paleta, desde atrás: marca los cantos y separa las capas
  rimLight = new THREE.DirectionalLight(0xffffff, 3.0);
  scene3.add(rimLight, rimLight.target);
  // Recibe solo la sombra de las letras (el resto es transparente)
  shadowPlane = new THREE.Mesh(new THREE.PlaneGeometry(1, 1), new THREE.ShadowMaterial({ opacity: 0.38 }));
  shadowPlane.receiveShadow = true;
  scene3.add(shadowPlane);
}

function setPalette(name) {
  const p = PALETTES[name];
  baseColor.set(p.body);
  glyphMat.emissive.set(p.glow);
  if (rimLight) rimLight.color.set(p.glow);
  document.documentElement.style.setProperty("--accent", p.glow);
}

function shuffle() {
  for (let i = 0; i < SLOTS; i++) slots[i] = (Math.random() * CHAR_POOL.length) | 0;
}

// ---------- Layout ----------
function layout() {
  DPR = Math.min(window.devicePixelRatio || 1, 1.5);
  W = window.innerWidth; H = window.innerHeight;
  renderer.setPixelRatio(DPR);
  renderer.setSize(W, H, false);

  // Recorte "cover" del video para llenar la pantalla sin deformar. En píxeles enteros: con el
  // teléfono apoyado, el fondo guardado es una copia exacta del video
  const vw = video.videoWidth || 640, vh = video.videoHeight || 480;
  const s = Math.max(W / vw, H / vh);
  crop.w = Math.min(vw, Math.round(W / s)); crop.h = Math.min(vh, Math.round(H / s));
  crop.x = (vw - crop.w) >> 1; crop.y = (vh - crop.h) >> 1;
  for (const m of videoMats) {
    m.uniforms.uCrop.value.set(crop.x / vw, crop.y / vh, crop.w / vw, crop.h / vh);
    m.uniforms.uVideoPx.value.set(vw, vh);
  }

  // Imagen pequeña (segmentación, seguimiento y brillo) con el mismo aspecto que la pantalla
  const k = SEG_SIZE / Math.max(crop.w, crop.h);
  seg.width = Math.max(32, Math.round(crop.w * k)); seg.height = Math.max(32, Math.round(crop.h * k));
  halfA.width = crop.w >> 1; halfA.height = crop.h >> 1; halfB.width = crop.w >> 2; halfB.height = crop.h >> 2;
  const n = seg.width * seg.height;
  mask = new Float32Array(n); hold = new Float32Array(n); distNow = new Float32Array(n); distHold = new Float32Array(n);
  gray = new Float32Array(n); blocked = new Uint8Array(n);
  maskData = new Uint8Array(n * 4);
  maskTex?.dispose();
  maskTex = dataTex(maskData, seg.width, seg.height, THREE.RGBAFormat, THREE.UnsignedByteType, true);
  // Otro recorte u otra cámara: el fondo guardado ya no sirve y se empieza de nuevo
  const key = [facing, vw, vh, crop.w, crop.h].join();
  if (key !== plateKey) { plateKey = key; framesSeen = 0; layoutPlate(); restart(); }

  // Cámara 3D: el plano z = 0 coincide píxel a píxel con la pantalla
  camera3.aspect = W / H;
  camera3.position.set(0, 0, (H / 2) / Math.tan(THREE.MathUtils.degToRad(camera3.fov / 2)));
  camera3.near = 10; camera3.far = camera3.position.z * 4;
  camera3.updateProjectionMatrix();
  const D = camera3.position.z;
  keyLight.position.set(-W * 0.35, H * 0.55, D * 0.6);
  rimLight.position.set(W * 0.6, H * 0.25, -D * 0.6);
  const sc = keyLight.shadow.camera;
  sc.left = -W * 0.8; sc.right = W * 0.8; sc.top = H * 0.8; sc.bottom = -H * 0.8; sc.near = 1; sc.far = D * 3;
  sc.updateProjectionMatrix();
  shadowPlane.scale.set(W * 2, H * 2, 1);

  pivotX = W / 2; pivotY = H / 2;
  layoutGrid();
}

const dataTex = (data, w, h, format, type, linear) => {
  const t = new THREE.DataTexture(data, w, h, format, type);
  t.minFilter = t.magFilter = linear ? THREE.LinearFilter : THREE.NearestFilter;
  t.needsUpdate = true;
  return t;
};

// Lienzo del fondo: más grande que la pantalla y en la GPU, a la resolución del video
function layoutPlate() {
  const k = Math.min(1, PLATE_SIZE / Math.max(crop.w, crop.h)), fw = crop.w * k, fh = crop.h * k, sw = seg.width, sh = seg.height;
  const mx = Math.ceil(fw * MARGIN), my = Math.ceil(fh * MARGIN);
  PW = Math.ceil(fw) + 2 * mx; PH = Math.ceil(fh) + 2 * my;
  tracker = new CameraTracker(sw, sh);
  backdrop = new Backdrop(sw, sh, { x: -mx * sw / fw, y: -my * sh / fh, w: PW * sw / fw, h: PH * sh / fh });
  const { tw, th, gw, gh } = backdrop;
  [plateRT, synthRT, rateTex, showTex, gainTex, softTex, offTex, toneTex].forEach((t) => t?.dispose());
  plateRT = makeRT(PW, PH, halfFloat ? THREE.HalfFloatType : THREE.UnsignedByteType);
  synthRT = makeRT(PW, PH, THREE.UnsignedByteType);
  rateTex = dataTex(backdrop.rate, tw, th, THREE.RedFormat, THREE.UnsignedByteType, true);
  showTex = dataTex(backdrop.show, tw, th, THREE.RGFormat, THREE.UnsignedByteType, true);
  gainTex = dataTex(new Uint16Array(gw * gh * 4), gw, gh, THREE.RGBAFormat, THREE.HalfFloatType, true);
  softTex = dataTex(new Uint16Array(gw * gh * 4), gw, gh, THREE.RGBAFormat, THREE.HalfFloatType, true);
  offTex = dataTex(new Float32Array(tw * th * 4), tw, th, THREE.RGBAFormat, THREE.FloatType, false);
  toneTex = dataTex(new Float32Array(tw * th * 4), tw, th, THREE.RGBAFormat, THREE.FloatType, false);
  synthMat.uniforms.uGrid.value.set(tw, th); compMat.uniforms.uTexel.value.set(1 / tw, 1 / th);
  compMat.uniforms.uPlatePx.value.set(PW, PH); compMat.uniforms.uScreen.value.set(crop.w, crop.h);
  for (const m of videoMats) m.uniforms.uCellK.value.set(sw / (gw * CELL), sh / (gh * CELL));
  clearPlate();
}

// Olvida el fondo guardado y empieza de cero
function clearPlate() {
  tracker.reset(); backdrop.reset();
  renderer.setClearColor(0x000000, 0);
  for (const rt of [plateRT, synthRT]) { rt.scissorTest = false; renderer.setRenderTarget(rt); renderer.clear(); }
  renderer.setRenderTarget(null);
  badFrames = 0; fillEpoch++; fillBusy = false; synthFrames = 0;
}

function layoutGrid() {
  // En pantallas grandes se limita la densidad: que alcancen las letras aunque llenes el 80 % de la imagen
  const minCell = Math.ceil(Math.sqrt((W * H) * 0.8 / MAX_GLYPHS));
  cell = Math.max(+ui.cell.value, minCell);
  cols = Math.ceil(W / cell); rows = Math.ceil(H / cell);
  const n = cols * rows;
  cellIdx = new Int32Array(n);
  for (let gy = 0; gy < rows; gy++) {
    const sy = Math.min(seg.height - 1, (((gy + 0.5) * cell) / H * seg.height) | 0);
    for (let gx = 0; gx < cols; gx++) {
      const sx = Math.min(seg.width - 1, (((gx + 0.5) * cell) / W * seg.width) | 0);
      cellIdx[gy * cols + gx] = sy * seg.width + sx;
    }
  }
  kCell = new Float32Array(n);
  // Cuándo se va cada letra: al azar y en todo el cuerpo a la vez (sin ningún orden que parezca un barrido)
  rndA = new Float32Array(n); rndB = new Float32Array(n); rndC = new Float32Array(n);
  for (let gy = 0; gy < rows; gy++) for (let gx = 0; gx < cols; gx++) {
    const i = gy * cols + gx;
    rndA[i] = 0.1 + Math.random() * 0.9;
    rndB[i] = Math.random() - 0.5;
    rndC[i] = Math.random() - 0.5;
  }
}

function dissolveProgress(now) {
  if (!dissolveStart) return 0;
  const dur = +ui.dur.value * 1000;
  return Math.max(0, (now - dissolveStart - HOLD_MS) / dur) * (1 + FADE_WIN);
}

// ---------- Cámara ----------
async function startCamera() {
  if (!navigator.mediaDevices?.getUserMedia) throw new Error("La cámara requiere abrir la página con https://");
  if (stream) stream.getTracks().forEach((t) => t.stop());
  stream = await navigator.mediaDevices.getUserMedia({
    audio: false,
    video: { facingMode: facing, width: { ideal: 1280 }, height: { ideal: 720 }, frameRate: { ideal: 30 } },
  });
  video.srcObject = stream;
  await video.play();
  if (!video.videoWidth) await new Promise((r) => video.addEventListener("loadedmetadata", r, { once: true }));
  if (renderer) layout();
}

async function loadModel() {
  const fileset = await FilesetResolver.forVisionTasks(WASM_URL);
  const opts = (delegate) => ({
    baseOptions: { modelAssetPath: MODEL_URL, delegate },
    runningMode: "VIDEO",
    outputCategoryMask: false,
    outputConfidenceMasks: true,
  });
  try { segmenter = await ImageSegmenter.createFromOptions(fileset, opts("GPU")); }
  catch (e) { console.warn("GPU no disponible, usando CPU", e); segmenter = await ImageSegmenter.createFromOptions(fileset, opts("CPU")); }
}

function initRenderer() {
  renderer = new THREE.WebGLRenderer({ canvas: stage, antialias: true, preserveDrawingBuffer: true, powerPreference: "high-performance" });
  renderer.autoClear = false;
  renderer.toneMapping = THREE.ACESFilmicToneMapping;
  renderer.toneMappingExposure = 1.05;
  renderer.shadowMap.enabled = true;
  renderer.shadowMap.type = THREE.PCFShadowMap;
  halfFloat = renderer.extensions.has("EXT_color_buffer_half_float") || renderer.extensions.has("EXT_color_buffer_float");
  // Copia del cuadro que se analizó: así lo que se ve y la máscara son exactamente el mismo
  // instante (con un VideoTexture el video va un poco adelantado y se asoman los bordes)
  videoTex = new THREE.CanvasTexture(frameCanvas);
  videoTex.colorSpace = THREE.NoColorSpace;   // se trabaja con los valores tal cual vienen de la cámara
  videoTex.flipY = false;
  videoTex.minFilter = videoTex.magFilter = THREE.LinearFilter;
  videoTex.generateMipmaps = false;
  setupScene3();
}

// ---------- Fondo guardado ----------
const setMat = (u, m) => u.value.set(m[0], m[1], m[2], m[3], m[4], m[5], m[6], m[7], m[8]);
const diag = (x, y) => new Float64Array([x, 0, 0, 0, y, 0, 0, 0, 1]);
function uploadGrid(tex, src, k, flow, axis, size) {          // rgb: luz o color · a: corrimiento de la zona (fracción del cuadro)
  const d = tex.image.data, half = THREE.DataUtils.toHalfFloat;
  for (let i = 0, j = 0, f = axis; i < src.length; i += 3, j += 4, f += 2) { d[j] = half(src[i] * k); d[j + 1] = half(src[i + 1] * k); d[j + 2] = half(src[i + 2] * k); d[j + 3] = half(flow[f] / size); }
  tex.needsUpdate = true;
}

// Un cuadro nuevo de la cámara: ubicarlo en el lienzo, medir la luz y guardar lo que se ve del fondo
function updatePlate() {
  tracker.update(gray, blocked, nobody);
  // Se perdió la referencia o la escena es otra (te llevaste el teléfono a otro lado): empezar de nuevo
  badFrames = backdrop.mismatch > 0.55 ? badFrames + 1 : 0;
  if (tracker.lost > 45 || badFrames > 40) { clearPlate(); tracker.update(gray, blocked, nobody); }
  recenter();
  const H = tracker.out, learn = framesSeen > WARMUP_FRAMES && tracker.ok;
  const box = backdrop.update(px, tracker.image, distNow, H, { learn, speed: tracker.speed, nobody, still: tracker.locked });
  const { tw, th } = backdrop, P2F = mul3(diag(1 / seg.width, 1 / seg.height), mul3(backdrop.texelToFrame(H), diag(tw, th)));
  setMat(learnMat.uniforms.uP2F, P2F); setMat(compMat.uniforms.uF2P, inv3(P2F));
  uploadGrid(gainTex, backdrop.gain, 1, backdrop.flow, 0, seg.width); uploadGrid(softTex, backdrop.soft, 1 / 255, backdrop.flow, 1, seg.height);
  for (const m of videoMats) m.uniforms.uCurve.value = backdrop.curve;
  showTex.image.data = backdrop.show; showTex.needsUpdate = true;
  if (learn) {
    rateTex.needsUpdate = true;
    learnMat.uniforms.uVideo.value = videoTex; learnMat.uniforms.uRate.value = rateTex; learnMat.uniforms.uGain.value = gainTex; learnMat.uniforms.uSoft.value = softTex;
    const kx = PW / tw, ky = PH / th;                      // solo la parte del lienzo que se ve ahora
    plateRT.scissorTest = true;
    plateRT.scissor.set(Math.floor(box.x0 * kx), Math.floor(PH - box.y1 * ky), Math.ceil((box.x1 - box.x0) * kx) + 1, Math.ceil((box.y1 - box.y0) * ky) + 1);
    pass(learnMat, plateRT);
  }
  if (synthFrames > 0) drawFill(--synthFrames ? 0.2 : 1);  // el relleno entra con una transición, sin saltos
  renderer.setRenderTarget(null);
}
function drawFill(mix) {
  synthMat.uniforms.uPlate.value = plateRT.texture; synthMat.uniforms.uOff.value = offTex; synthMat.uniforms.uTone.value = toneTex;
  synthMat.uniforms.uMix.value = mix;
  pass(synthMat, synthRT);
}
function finishFill() { if (synthFrames > 0) { synthFrames = 0; drawFill(1); renderer.setRenderTarget(null); } }

// Si la vista se sale del lienzo, se mueve el lienzo (todo lo ya visto se conserva)
function recenter() {
  const { win, w, h } = backdrop, I = inv3(tracker.out), c = [[0, 0], [w, 0], [w, h], [0, h]].map(([x, y]) => { const q = I[6] * x + I[7] * y + I[8]; return [(I[0] * x + I[1] * y + I[2]) / q, (I[3] * x + I[4] * y + I[5]) / q]; });
  if (c.every(([x, y]) => x > win.x && y > win.y && x < win.x + win.w && y < win.y + win.h)) return;
  let area = 0; for (let i = 0; i < 4; i++) { const a = c[i], b = c[(i + 1) % 4]; area += (a[0] * b[1] - b[0] * a[1]) / 2; }
  const k = Math.sqrt(Math.abs(area) / (w * h)), tilt = Math.abs(Math.atan2(c[1][1] - c[0][1], c[1][0] - c[0][0]));
  let T = tracker.out;                                     // giro o zoom grandes: la vista actual es el nuevo origen
  if (k > 0.85 && k < 1.18 && tilt < 0.2) {                // solo desplazamiento: en píxeles enteros, sin pérdida
    const ux = win.w / PW, uy = win.h / PH, dx = (c[0][0] + c[1][0] + c[2][0] + c[3][0]) / 4 - w / 2, dy = (c[0][1] + c[1][1] + c[2][1] + c[3][1]) / 4 - h / 2;
    T = new Float64Array([1, 0, -Math.round(dx / ux) * ux, 0, 1, -Math.round(dy / uy) * uy, 0, 0, 1]);
  }
  finishFill(); tracker.rebase(T);
  const { tw, th } = backdrop, M = backdrop.rebase(T);
  setMat(moveMat.uniforms.uMove, mul3(diag(1 / tw, 1 / th), mul3(M, diag(tw, th))));
  const move = (rt) => { const to = makeRT(PW, PH, rt.texture.type); moveMat.uniforms.uSrc.value = rt.texture; pass(moveMat, to); rt.dispose(); return to; };
  plateRT = move(plateRT); synthRT = move(synthRT);
  fillEpoch++; fillBusy = false;                           // lo que venga calculado ya no corresponde
}

// ---------- Relleno de lo que nunca se vio ----------
function startFiller() {
  if (filler) return;
  try {
    filler = new Worker(new URL("./fill.js?v=9", import.meta.url), { type: "module" });
    filler.onerror = (e) => { console.warn("Relleno no disponible", e.message); filler = null; };
    filler.onmessage = ({ data }) => {
      if (data.id !== fillEpoch) return;
      fillBusy = false;
      if (!data.x) { backdrop.got0 = backdrop.got; return; }   // no había de dónde copiar
      finishFill();                                        // si el anterior seguía entrando, se termina primero
      backdrop.applyFill(data, offTex.image.data, toneTex.image.data);
      offTex.needsUpdate = toneTex.needsUpdate = true; synthFrames = 18;
    };
  } catch (e) { console.warn("Relleno no disponible", e); filler = null; }
}
function requestFill(now) {
  if (!filler || fillBusy || !dissolveStart || framesSeen <= WARMUP_FRAMES + 20 || now - fillLast < 700) return;
  // Falta rellenar algo detrás del cuerpo, o ya se vio de verdad parte de lo rellenado y conviene rehacerlo: con
  // cualquier cosa nueva mientras tu cuerpo todavía lo tapa, y cuando ya se ve el fondo solo si cambia mucho
  const part = dissolveProgress(now) / (1 + FADE_WIN), more = backdrop.got - backdrop.got0;
  const redo = more > (part < 0.45 ? 0.01 : part < 0.9 ? 0.05 : 0.25) || (backdrop.got > 0.97 && more > 0.01);
  if (backdrop.missing < 0.004 && !redo) return;
  const job = backdrop.fillJob(tracker.out, redo); fillLast = now;
  if (!job || job.miss < 20) { if (redo) backdrop.uncover(); return; }
  fillBusy = true;
  filler.postMessage({ id: fillEpoch, redo, ...job }, [job.rgb.buffer, job.known.buffer, job.want.buffer, job.clear.buffer]);
}

// Grano de la cámara: se mide en un trozo liso del fondo para que lo reemplazado se vea igual de "vivo"
function measureNoise() {
  const sw = seg.width, sh = seg.height, N = grain.width;
  for (let t = 0; t < 5; t++) {
    const x = (Math.random() * sw) | 0, y = (Math.random() * sh) | 0; if (distNow[y * sw + x] < 12) continue;
    const vx = crop.x + Math.min(crop.w - N, (x / sw) * crop.w), vy = crop.y + Math.min(crop.h - N, (y / sh) * crop.h);
    grainCtx.drawImage(frameCanvas, vx | 0, vy | 0, N, N, 0, 0, N, N);
    const d = grainCtx.getImageData(0, 0, N, N).data, L = (i, j) => { const o = (j * N + i) * 4; return d[o] * 0.299 + d[o + 1] * 0.587 + d[o + 2] * 0.114; };
    let q = 0;
    for (let j = 1; j < N - 1; j += 2) for (let i = 1; i < N - 1; i += 2) q += Math.abs(4 * L(i, j) - 2 * (L(i - 1, j) + L(i + 1, j) + L(i, j - 1) + L(i, j + 1)) + L(i - 1, j - 1) + L(i + 1, j - 1) + L(i - 1, j + 1) + L(i + 1, j + 1));
    const e = Math.min(8, q * 1.2533 / (6 * ((N - 2) / 2) ** 2));
    noise += (e - noise) * (e < noise ? 0.5 : 0.06);
    return;
  }
}

// ---------- Cuándo empezar: primero hay que conseguir el fondo real ----------
const waitTime = () => (backdrop.seenBody > 0.85 ? WAIT_MS / 3 : WAIT_MS);
function updateEffect(now) {
  if (person) { goneSince = 0; if (!bodySince) bodySince = now; } else if (!goneSince) goneSince = now;
  if (goneSince && now - goneSince > 700) {
    bodySince = 0;                                         // te fuiste antes de que empezara: se espera a que vuelvas
    if (dissolveStart && now < dissolveStart + HOLD_MS) dissolveStart = 0;
  }
  const waited = bodySince ? now - bodySince : 0;
  if (dissolveStart || waited < 600 || framesSeen <= WARMUP_FRAMES) return;
  // Si ya llevas un rato viéndote en código no hace falta esperar otros 3 segundos
  if (backdrop.seenBody >= READY || skipWait || waited > waitTime()) dissolveStart = now - Math.min(HOLD_MS - 1000, waited);
}

function updateGuide(now) {
  const show = !dissolveStart && framesSeen > WARMUP_FRAMES;
  if (guide.box.hidden === show) guide.box.hidden = !show;
  if (!show) return;
  const someone = bodySince > 0, seen = someone ? backdrop.seenBody : backdrop.seenView, ready = seen >= READY;
  const text = !someone ? (ready ? "✓ Fondo guardado. Ya puedes entrar." : "Guardando el fondo…")
    : "Sal del cuadro un momento o mueve el teléfono hacia los lados: así guardo lo que hay detrás de ti.";
  if (guide.text.textContent !== text) guide.text.textContent = text;
  guide.box.classList.toggle("ok", !someone && ready);
  guide.bar.style.width = Math.min(100, Math.round(seen / READY * 100)) + "%";
  if (guide.skip.hidden === someone) guide.skip.hidden = !someone;
  if (someone) {
    const label = `Seguir así (${Math.max(0, Math.ceil((waitTime() - (now - bodySince)) / 1000))})`;
    if (guide.skip.textContent !== label) guide.skip.textContent = label;
  }
}

// ---------- Bucle principal ----------
let fpsFrames = 0, fpsT = performance.now(), guideT = 0, wantShot = false;

function frame(now) {
  requestAnimationFrame(frame);
  if (video.readyState < 2) return;
  const mirror = facing === "user";
  const sw = seg.width, sh = seg.height;
  const prog = dissolveProgress(now), part = prog / (1 + FADE_WIN);   // 0 → 1 en lo que dura el efecto
  const finished = part >= 1;
  // Tu cuerpo se vuelve transparente entero y parejo, como un vidrio que se aclara
  const f0 = Math.min(1, part / BODY_FADE), bodyFade = f0 * f0 * (3 - 2 * f0);
  for (const m of videoMats) m.uniforms.uMirror.value = mirror ? 1 : 0;

  // 1) Cuadro nuevo de la cámara: segmentar, ubicar la cámara y actualizar el fondo
  const newFrame = video.currentTime !== lastVideoTime;
  if (newFrame) {
    lastVideoTime = video.currentTime;
    framesSeen++;
    if (frameCanvas.width !== video.videoWidth || frameCanvas.height !== video.videoHeight) {
      frameCanvas.width = video.videoWidth; frameCanvas.height = video.videoHeight;
      videoTex.dispose();   // nuevo tamaño: la textura se vuelve a crear en la GPU
    }
    frameCtx.drawImage(video, 0, 0);
    videoTex.needsUpdate = true;
    // Reducir a la mitad cuantas veces haga falta y luego al tamaño final
    let from = halfA;
    ctxA.save();
    if (mirror) { ctxA.translate(halfA.width, 0); ctxA.scale(-1, 1); }
    ctxA.drawImage(frameCanvas, crop.x, crop.y, crop.w, crop.h, 0, 0, halfA.width, halfA.height);
    ctxA.restore();
    if (halfB.width >= sw) { ctxB.drawImage(halfA, 0, 0, halfB.width, halfB.height); from = halfB; }
    segCtx.drawImage(from, 0, 0, sw, sh);
    px = segCtx.getImageData(0, 0, sw, sh).data;

    segmenter.segmentForVideo(seg, now, (res) => {
      const m = res.confidenceMasks && res.confidenceMasks[0];
      if (!m) return;
      const data = m.getAsFloat32Array();
      // Sube al instante y baja despacio: la máscara no se queda atrás cuando te mueves
      for (let i = 0; i < data.length; i++) {
        const v = data[i];
        mask[i] = v > mask[i] ? v : mask[i] * 0.55 + v * 0.45;
      }
    });

    let mid = 0, sure = 0;
    for (let i = 0, j = 0; i < mask.length; i++, j += 4) {
      const v = mask[i], u = hold[i] * 0.94;
      if (v > 0.5) { mid++; if (v > 0.9) sure++; }
      hold[i] = v > u ? v : u;
      gray[i] = px[j] * 0.299 + px[j + 1] * 0.587 + px[j + 2] * 0.114;
    }
    // El modelo casi siempre ve "algo" pequeño en los muebles: se decide por cuánto ocupa y qué tan seguro está
    person = mid > mask.length * 0.025 && sure > mask.length * 0.005;
    nobody = mid < mask.length * 0.02 && sure < mask.length * 0.001;
    if (nobody) { distNow.fill(99); for (let i = 0; i < distHold.length; i++) distHold[i] = Math.min(NEAR, distHold[i] + 6); }   // lo que quede son falsos positivos
    else { distanceTo(mask, 0.35, distNow, sw, sh); distanceTo(hold, 0.35, distHold, sw, sh, NEAR); }
    for (let i = 0, j = 0; i < mask.length; i++, j += 4) {
      const d = distNow[i], z = d <= 3 ? 1 : d >= 6 ? 0 : (6 - d) / 3;
      blocked[i] = d < 5 ? 1 : 0;
      maskData[j] = nobody ? 0 : mask[i] * 255;
      maskData[j + 1] = z * z * (3 - 2 * z) * 255;
      maskData[j + 3] = Math.max(0, 1 - distHold[i] / NEAR) * 255;
    }
    maskTex.needsUpdate = true;
    updatePlate();
    updateEffect(now);
    requestFill(now);
    if (framesSeen % 30 === 20) measureNoise();
  }
  if (px.length !== sw * sh * 4) return;

  // Cada letra se va por su cuenta (0 intacta → 1 desaparecida)
  for (let i = 0; i < kCell.length; i++) kCell[i] = prog <= rndA[i] ? 0 : Math.min(1, (prog - rndA[i]) / FADE_WIN);

  if (now - lastShuffle > SHUFFLE_MS) { shuffle(); lastShuffle = now; }

  // 2) Letras 3D
  const t = now / 1000;
  const spin = +ui.spin.value / 100;
  const dk = +ui.depth.value / 100;
  const relief = dk * cell * 9;              // lo brillante sale hacia ti
  const thick = cell * (0.25 + dk * 1.1);    // grosor de cada letra
  const half = cell / 2;
  const counts = new Int32Array(glyphMeshes.length);
  let total = 0, sumX = 0, sumY = 0;

  for (let gy = 0; gy < rows && total < MAX_GLYPHS && !nobody; gy++) {
    const y0 = gy * cell + half;
    const ripple = Math.sin(t * 2.2 + gy * 0.22) * cell * 0.5 * dk;
    for (let gx = 0; gx < cols; gx++) {
      const ci = gy * cols + gx;
      const mi = cellIdx[ci];
      const conf = mask[mi];
      if (conf < 0.5) continue;
      const k = kCell[ci];
      if (k >= 1) continue;
      const p = mi * 4;
      const lum = (px[p] * 0.299 + px[p + 1] * 0.587 + px[p + 2] * 0.114) / 255;
      const g = slots[Math.min(SLOTS - 1, (lum * SLOTS) | 0)];
      const mesh = glyphMeshes[g];
      if (!mesh) continue; // espacio
      const x0 = gx * cell + half;
      sumX += x0; sumY += y0;

      // Ceniza: flota hacia arriba y hacia ti, se dispersa y da vueltas sobre sí misma
      const k2 = k * k;
      const lx = x0 - pivotX + rndB[ci] * k2 * cell * 10 + Math.sin(t * 3 + ci) * k * cell;
      const ly = -(y0 - pivotY) + k2 * cell * 9;
      const lz = (lum - 0.35) * relief + ripple + k2 * relief * 0.7;
      _p.set(lx, ly, lz);
      _e.set(
        k2 * rndB[ci] * 7 + Math.sin(t * 0.9 + ci * 0.13) * 0.12 * spin,
        k2 * rndC[ci] * 7 + Math.sin(t * 1.3 + ci * 0.37) * 0.35 * spin,
        k * rndC[ci] * 2,
      );
      _q.setFromEuler(_e);
      const info = glyphInfo[g];
      const fit = Math.min(1, 1.25 / Math.max(info.w, 0.01)); // "UFO" o "137" caben en su celda
      const sc = cell * 0.82 * fit * (1 - k * 0.75);
      _s.set(sc, sc, (thick / 0.42) * (1 - k * 0.6)); // la geometría mide 0.42 de grosor
      _m.compose(_p, _q, _s);
      const idx = counts[g]++;
      mesh.setMatrixAt(idx, _m);
      const b = (0.5 + 0.5 * lum) * Math.min(1, (conf - 0.5) * 3 + 0.35);
      mesh.setColorAt(idx, _c.copy(baseColor).multiplyScalar(b));
      total++;
    }
  }
  for (let g = 0; g < glyphMeshes.length; g++) {
    const mesh = glyphMeshes[g];
    if (!mesh) continue;
    mesh.count = counts[g];
    if (counts[g]) { mesh.instanceMatrix.needsUpdate = true; mesh.instanceColor.needsUpdate = true; }
  }
  if (total > 0) { pivotX += (sumX / total - pivotX) * 0.15; pivotY += (sumY / total - pivotY) * 0.15; }
  // Todo el cuerpo gira suave alrededor de su centro (se ven los costados de las letras)
  group.position.set(pivotX - W / 2, H / 2 - pivotY, 0);
  group.rotation.set(Math.sin(t * 0.43) * 0.25 * spin, Math.sin(t * 0.7) * 0.5 * spin, 0);
  // La sombra cae justo detrás de las letras y se va junto con el cuerpo: así no queda ninguna mancha
  shadowPlane.position.set(0, 0, -relief * 0.45 - cell);
  shadowPlane.material.opacity = 0.32 * (1 - bodyFade);
  shadowPlane.visible = bodyFade < 1;
  // La luz principal se mueve un poco: los reflejos corren por las letras
  keyLight.position.x = -W * 0.35 + Math.sin(t * 0.5) * W * 0.15;
  keyLight.target.position.set(pivotX - W / 2, H / 2 - pivotY, 0);
  rimLight.target.position.copy(keyLight.target.position);

  // 3) Pantalla: la cámara (con el fondo real donde estás tú) y encima las letras 3D
  const u = compMat.uniforms;
  u.uVideo.value = videoTex; u.uMask.value = maskTex; u.uPlate.value = plateRT.texture; u.uSynth.value = synthRT.texture;
  u.uSoft.value = softTex; u.uGain.value = gainTex; u.uShow.value = showTex;
  u.uTime.value = t; u.uFade.value = bodyFade; u.uSil.value = finished ? 0 : 1;
  u.uGlass.value = ui.finish.value === "glass" ? 1 : 0;
  u.uHasPlate.value = framesSeen > WARMUP_FRAMES ? 1 : 0;
  u.uNoise.value = noise / 255 / 0.577;
  renderer.setRenderTarget(null);
  renderer.setClearColor(0x000000, 1);
  renderer.clear();
  quad.material = compMat;
  renderer.render(quadScene, quadCam);
  if (total > 0) {
    renderer.clearDepth();
    renderer.render(scene3, camera3);
  }
  if (wantShot) { wantShot = false; savePhoto(); }

  if (finished) $("again").hidden = false;
  fpsFrames++;
  if (now - guideT > 150) { guideT = now; updateGuide(now); }
  if (now - fpsT > 500) {
    const fps = Math.round(fpsFrames * 1000 / (now - fpsT));
    ui.fps.textContent = finished ? `${fps} fps · el código y tu cuerpo se deshicieron` : `${fps} fps · ${total} letras 3D`;
    const pct = Math.min(100, Math.round(backdrop.seenBody * 100));
    ui.bg.textContent = `Fondo real detrás de ti: ${pct}% visto` + (pct >= READY * 100 ? " ✓" : "");
    ui.bg.classList.toggle("ok", pct >= READY * 100);
    fpsFrames = 0; fpsT = now;
  }
}

// ---------- UI ----------
$("start").addEventListener("click", async () => {
  const btn = $("start"), status = $("status");
  btn.disabled = true;
  try {
    status.textContent = "Cargando modelo y letras 3D…";
    shuffle();
    try { initRenderer(); }
    catch (e) { throw new Error("Tu navegador no soporta WebGL, necesario para las letras 3D."); }
    startFiller();
    await Promise.all([loadModel(), startCamera(), buildGlyphs()]);
    setPalette(ui.palette.value);
    layout();
    $("intro").hidden = true; $("panel").hidden = false;
    // En teléfonos el panel arranca cerrado para no tapar la imagen
    if (window.matchMedia("(max-width: 760px), (pointer: coarse)").matches) $("panel").classList.add("collapsed");
    requestAnimationFrame(frame);
  } catch (e) {
    console.error(e);
    btn.disabled = false;
    status.textContent = e && e.name === "NotAllowedError"
      ? "Necesito permiso para usar la cámara. Revisa los permisos del navegador."
      : "No se pudo iniciar: " + (e.message || e);
  }
});

ui.cell.addEventListener("input", () => renderer && layoutGrid());
function restart() { dissolveStart = 0; bodySince = 0; goneSince = 0; skipWait = false; $("again").hidden = true; }
$("again").addEventListener("click", restart);
$("relearn").addEventListener("click", () => { if (tracker) { clearPlate(); restart(); } });
guide.skip.addEventListener("click", () => { skipWait = true; });
ui.palette.addEventListener("change", () => glyphMat && setPalette(ui.palette.value));
$("togglePanel").addEventListener("click", () => $("panel").classList.toggle("collapsed"));
$("flip").addEventListener("click", async () => { facing = facing === "user" ? "environment" : "user"; try { await startCamera(); } catch (e) { console.error(e); } });
$("full").addEventListener("click", () => {
  if (document.fullscreenElement) document.exitFullscreen();
  else document.documentElement.requestFullscreen?.();
});
// --- Grabación de video (del mismo canvas que ves, sin volver a procesar nada) ---
let recorder, recChunks = [], recStart = 0, recTimer;
function pickMime() {
  const opts = ["video/mp4;codecs=avc1", "video/webm;codecs=vp9", "video/webm;codecs=vp8", "video/webm"];
  return opts.find((m) => window.MediaRecorder?.isTypeSupported(m)) || "";
}
function stopRec() {
  if (recorder && recorder.state !== "inactive") recorder.stop();
}
$("rec").addEventListener("click", () => {
  const btn = $("rec");
  if (recorder && recorder.state === "recording") { stopRec(); return; }
  if (!window.MediaRecorder || !stage.captureStream) {
    ui.fps.textContent = "Tu navegador no puede grabar video";
    return;
  }
  const mime = pickMime();
  try {
    recorder = new MediaRecorder(stage.captureStream(30), mime ? { mimeType: mime, videoBitsPerSecond: 8e6 } : undefined);
  } catch (e) {
    console.error(e);
    ui.fps.textContent = "No se pudo iniciar la grabación";
    return;
  }
  recChunks = [];
  recorder.ondataavailable = (e) => { if (e.data.size) recChunks.push(e.data); };
  recorder.onstop = () => {
    clearInterval(recTimer);
    btn.textContent = "● Grabar";
    btn.classList.remove("recording");
    $("recDot").hidden = true;
    const type = recorder.mimeType || mime || "video/webm";
    const blob = new Blob(recChunks, { type });
    recChunks = [];
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.download = "cuerpo-ascii-3d." + (type.includes("mp4") ? "mp4" : "webm");
    a.href = url;
    a.click();
    setTimeout(() => URL.revokeObjectURL(url), 10000);
  };
  recorder.start(1000);
  recStart = performance.now();
  btn.textContent = "■ Detener";
  btn.classList.add("recording");
  $("recDot").hidden = false;
  recTimer = setInterval(() => {
    const sec = Math.floor((performance.now() - recStart) / 1000);
    $("recTime").textContent = `${(sec / 60) | 0}:${String(sec % 60).padStart(2, "0")}`;
  }, 250);
});
window.addEventListener("pagehide", stopRec);

function savePhoto() {
  const a = document.createElement("a");
  a.download = "cuerpo-ascii-3d.png";
  a.href = stage.toDataURL("image/png");
  a.click();
}
$("shot").addEventListener("click", () => { wantShot = true; });
let resizeT;
window.addEventListener("resize", () => {
  if (recorder && recorder.state === "recording") return; // redimensionar cortaría la grabación
  clearTimeout(resizeT);
  resizeT = setTimeout(() => video.videoWidth && renderer && layout(), 120);
});
