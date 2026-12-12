// Cuerpo ASCII 3D — segmentación de persona con MediaPipe + render WebGL (three.js).
// El fondo es el video real de la cámara; el cuerpo se convierte en letras 3D de verdad
// (extruidas, con bisel, luz, reflejos y sombras) que luego se deshacen y te vuelven invisible.
import * as THREE from "three";
import { RoomEnvironment } from "three/addons/environments/RoomEnvironment.js";
import { FilesetResolver, ImageSegmenter } from "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14/vision_bundle.mjs";

const WASM_URL = "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14/wasm";
const MODEL_URL = "https://storage.googleapis.com/mediapipe-models/image_segmenter/selfie_segmenter/float16/latest/selfie_segmenter.tflite";

// Mismo conjunto de caracteres que el sketch original
const CHAR_POOL = [" ", ".", "-", "=", "+", "π", "ℏ", "ψ", "λ", "Ω", "Σ", "∞", "∇", "42", "137", "e", "c", "G", "X", "Z", "Q", "M", "CIA", "MK", "UFO"];
const SLOTS = 20;            // caracteres activos (como asciiChars en el original)
const SHUFFLE_MS = 250;      // ≈ cada 15 frames a 60 fps
const SEG_SIZE = 256;        // resolución de entrada para la segmentación (lado mayor)
const PLATE_SIZE = 1024;     // resolución del fondo aprendido (lado mayor)
const MAX_GLYPHS = 3000;     // tope de letras 3D en pantalla (rendimiento en teléfonos)
const WARMUP_FRAMES = 15;    // frames sin aprender el fondo al arrancar (el modelo aún no ve bien)

const PALETTES = {
  cyan:   { body: "#4fe3f5", glow: "#19f6ff" },
  matrix: { body: "#3ff58a", glow: "#00ff66" },
  fire:   { body: "#ffb347", glow: "#ff7a00" },
  mono:   { body: "#e8ecf5", glow: "#9fb3ff" },
};

// ---------- DOM ----------
const $ = (id) => document.getElementById(id);
const video = $("video"), stage = $("stage");
const ui = { bg: $("bgInfo"), dur: $("dur"), cell: $("cell"), depth: $("depth"), spin: $("spin"), palette: $("palette"), finish: $("finish"), fps: $("fps") };

// Canvas pequeño (CPU): entrada para la segmentación y para leer el brillo
const seg = document.createElement("canvas");
const segCtx = seg.getContext("2d", { willReadFrequently: true });
// Cuadro completo de la cámara, congelado en el mismo instante que se segmenta
const frameCanvas = document.createElement("canvas");
const frameCtx = frameCanvas.getContext("2d");

// ---------- Estado ----------
let segmenter, stream, facing = "user";
let W = 0, H = 0, DPR = 1, cell = 12, cols = 0, rows = 0;
let crop = { x: 0, y: 0, w: 1, h: 1 };
let mask = new Float32Array(0);          // máscara suavizada (temporal)
let m1 = new Float32Array(0), m2 = new Float32Array(0), m3 = new Float32Array(0); // dilataciones
let maskData = new Uint8Array(0);        // R: cuerpo, G: zona a borrar, B: zona de fondo limpio
let cellIdx = new Int32Array(0);         // celda -> índice en la máscara
let slots = new Uint8Array(SLOTS);       // índices a CHAR_POOL
let lastShuffle = 0, lastVideoTime = -1, framesSeen = 0, maskMax = 0, emptyFrames = 0;
let pivotX = 0, pivotY = 0;
let px = new Uint8ClampedArray(0);       // píxeles del frame pequeño (brillo)
// Desintegración: el código aparece, se sostiene y luego se deshace hasta desaparecer
const HOLD_MS = 3000;
const FADE_WIN = 0.18;
let dissolveStart = 0;
let rndA = new Float32Array(0), rndB = new Float32Array(0), rndC = new Float32Array(0);
let kCell = new Float32Array(0), kData = new Uint8Array(0);
// Exposición: la cámara cambia el brillo sola; el fondo aprendido se guarda "normalizado"
// y se corrige al mostrarlo, para que la zona donde estabas no se vea más clara u oscura.
const G = new THREE.Vector3(1, 1, 1);
let statsTick = 0;

// ---------- WebGL ----------
let renderer, halfFloat = false;
const quadScene = new THREE.Scene(), quadCam = new THREE.OrthographicCamera(-1, 1, 1, -1, 0, 1);
const quad = new THREE.Mesh(new THREE.PlaneGeometry(2, 2));
quad.frustumCulled = false;
quadScene.add(quad);
let videoTex, maskTex, kTex;
let plateRT, fillRT, statsLiveRT, statsPlateRT, statsCovRT, downRTs = [], upRTs = [];
let coverage = 0;                        // fracción de la pantalla cuyo fondo real ya se vio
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
// s = coordenadas de pantalla (0..1, y hacia abajo). Los render targets se guardan con y hacia arriba.
const COMMON = /* glsl */`
  varying vec2 vUv;
  uniform vec4 uCrop;     // recorte del video (normalizado)
  uniform float uMirror;
  vec2 screenS() { return vec2(vUv.x, 1.0 - vUv.y); }
  vec2 rtUV(vec2 s) { return vec2(s.x, 1.0 - s.y); }
  vec2 videoUV(vec2 s) { float x = uMirror > 0.5 ? 1.0 - s.x : s.x; return vec2(uCrop.x + x * uCrop.z, uCrop.y + s.y * uCrop.w); }
  float hash(vec2 p) { p = fract(p * vec2(123.34, 456.21)); p += dot(p, p + 45.32); return fract(p.x * p.y); }
  float vnoise(vec2 p) {
    vec2 i = floor(p), f = fract(p); f = f * f * (3.0 - 2.0 * f);
    return mix(mix(hash(i), hash(i + vec2(1, 0)), f.x), mix(hash(i + vec2(0, 1)), hash(i + vec2(1, 1)), f.x), f.y);
  }
`;
const sharedU = () => ({ uCrop: { value: new THREE.Vector4(0, 0, 1, 1) }, uMirror: { value: 1 } });

// 1) Aprender el fondo: suma (premultiplicada) del video donde NO hay persona.
//    rgb = color * cobertura; a = cobertura (cuánto de ese píxel ya se vio).
const learnMat = new THREE.ShaderMaterial({
  vertexShader: VERT,
  fragmentShader: COMMON + /* glsl */`
    uniform sampler2D uVideo, uMask; uniform vec3 uInvG; uniform float uRate;
    void main() {
      vec2 s = screenS();
      float a = texture2D(uMask, s).b * uRate;
      vec3 live = texture2D(uVideo, videoUV(s)).rgb;
      gl_FragColor = vec4(live * uInvG * a, a);
    }`,
  uniforms: { ...sharedU(), uVideo: { value: null }, uMask: { value: null }, uInvG: { value: new THREE.Vector3(1, 1, 1) }, uRate: { value: 0.45 } },
  blending: THREE.CustomBlending, blendEquation: THREE.AddEquation,
  blendSrc: THREE.OneFactor, blendDst: THREE.OneMinusSrcAlphaFactor,
  blendSrcAlpha: THREE.OneFactor, blendDstAlpha: THREE.OneMinusSrcAlphaFactor,
  depthTest: false, depthWrite: false,
});

// 2) Rellenar lo que nunca se vio (detrás del cuerpo) con una pirámide "push-pull":
//    se promedia hacia abajo lo conocido y se devuelve hacia arriba solo donde falta.
const downMat = new THREE.ShaderMaterial({
  vertexShader: VERT,
  fragmentShader: /* glsl */`
    varying vec2 vUv; uniform sampler2D uSrc;
    void main() {
      vec4 c = texture2D(uSrc, vUv);               // filtro lineal = promedio 2x2
      float w = min(1.0, c.a * 4.0);               // confianza saturada
      gl_FragColor = c.a > 1e-4 ? vec4(c.rgb / c.a * w, w) : vec4(0.0);
    }`,
  uniforms: { uSrc: { value: null } }, depthTest: false, depthWrite: false, blending: THREE.NoBlending,
});
const pullMat = new THREE.ShaderMaterial({
  vertexShader: VERT,
  fragmentShader: /* glsl */`
    varying vec2 vUv; uniform sampler2D uFine, uCoarse; uniform float uNormCoarse; uniform vec2 uCoarseTexel;
    vec4 tap(vec2 uv) {
      vec4 c = texture2D(uCoarse, uv);
      return uNormCoarse > 0.5 ? (c.a > 1e-4 ? vec4(c.rgb / c.a, 1.0) : vec4(0.0)) : c;
    }
    void main() {
      vec4 f = texture2D(uFine, vUv);
      // 4 muestras desplazadas: subir de nivel sin dejar cuadros
      vec2 o = uCoarseTexel * 0.5;
      vec4 c = 0.25 * (tap(vUv + vec2(-o.x, -o.y)) + tap(vUv + vec2(o.x, -o.y)) + tap(vUv + vec2(-o.x, o.y)) + tap(vUv + vec2(o.x, o.y)));
      gl_FragColor = f + (1.0 - f.a) * c;
    }`,
  uniforms: { uFine: { value: null }, uCoarse: { value: null }, uNormCoarse: { value: 0 }, uCoarseTexel: { value: new THREE.Vector2() } },
  depthTest: false, depthWrite: false, blending: THREE.NoBlending,
});

// 3) Medir exposición: mismo conjunto de píxeles (fondo visible y ya aprendido) en vivo y en el fondo guardado.
const statsMat = new THREE.ShaderMaterial({
  vertexShader: VERT,
  fragmentShader: COMMON + /* glsl */`
    uniform sampler2D uVideo, uMask, uPlate; uniform float uMode;
    void main() {
      vec2 s = screenS();
      vec4 P = texture2D(uPlate, rtUV(s));
      float w = texture2D(uMask, s).b * step(0.85, P.a);
      if (uMode > 1.5) { gl_FragColor = vec4(step(0.85, P.a)); return; }  // cobertura
      vec3 v = uMode < 0.5 ? texture2D(uVideo, videoUV(s)).rgb : P.rgb / max(P.a, 1e-3);
      gl_FragColor = vec4(v * w * 0.5, w);
    }`,
  uniforms: { ...sharedU(), uVideo: { value: null }, uMask: { value: null }, uPlate: { value: null }, uMode: { value: 0 } },
  depthTest: false, depthWrite: false, blending: THREE.NoBlending,
});

// 4) Composición final en pantalla: video real + fondo aprendido donde estaba tu cuerpo.
const compMat = new THREE.ShaderMaterial({
  vertexShader: VERT,
  fragmentShader: COMMON + /* glsl */`
    uniform sampler2D uVideo, uMask, uFill, uK;
    uniform vec2 uGridScale, uRes; uniform vec3 uG, uGlow;
    uniform float uTime, uSilOn, uGlass, uHasFill;
    void main() {
      vec2 s = screenS();
      vec4 m = texture2D(uMask, s);                 // r: cuerpo, g: zona a borrar
      float k = texture2D(uK, s * uGridScale).r;    // 0 = intacto, 1 = ya se deshizo
      float a = m.g * k * uHasFill;
      // Frente de desintegración: el aire "se dobla" como cristal y luego queda limpio
      float front = 4.0 * k * (1.0 - k) * m.g;
      float glass = uGlass * a;
      float bend = front + glass;
      vec2 n = vec2(vnoise(s * vec2(36.0, 24.0) + uTime * 0.8), vnoise(s * vec2(29.0, 31.0) - uTime * 0.6)) - 0.5;
      vec2 off = n * bend * 0.02;
      vec3 live = texture2D(uVideo, videoUV(s)).rgb;
      vec4 F = texture2D(uFill, rtUV(s + off));
      vec3 bg = F.rgb / max(F.a, 1e-3) * uG;
      // Grano de cámara para que el parche tenga la misma textura que el video
      bg += (hash(s * uRes + fract(uTime * 7.0)) - 0.5) * 0.03;
      vec3 col = mix(live, bg, a);
      // Modo cristal: un borde de luz muy tenue, como el contorno de un vidrio
      float rim = clamp(4.0 * m.g * (1.0 - m.g), 0.0, 1.0);
      col += vec3(0.9, 0.97, 1.0) * rim * glass * 0.10;
      col += uGlow * front * 0.08;                   // destello tenue donde se está deshaciendo
      // Oscurece el cuerpo bajo las letras; se aclara en cuanto cada letra empieza a irse
      col *= 1.0 - m.r * (1.0 - smoothstep(0.0, 0.3, k)) * 0.82 * uSilOn;
      gl_FragColor = vec4(col, 1.0);
    }`,
  uniforms: {
    ...sharedU(), uVideo: { value: null }, uMask: { value: null }, uFill: { value: null }, uK: { value: null },
    uGridScale: { value: new THREE.Vector2(1, 1) }, uRes: { value: new THREE.Vector2(1, 1) }, uG: { value: G },
    uGlow: { value: new THREE.Color() }, uTime: { value: 0 }, uSilOn: { value: 1 }, uGlass: { value: 0 }, uHasFill: { value: 0 },
  },
  depthTest: false, depthWrite: false, toneMapped: false,
});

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
  compMat.uniforms.uGlow.value.set(p.glow);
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

  // Recorte "cover" del video para llenar la pantalla sin deformar
  const vw = video.videoWidth || 640, vh = video.videoHeight || 480;
  const s = Math.max(W / vw, H / vh);
  crop.w = W / s; crop.h = H / s;
  crop.x = (vw - crop.w) / 2; crop.y = (vh - crop.h) / 2;
  for (const m of [learnMat, statsMat, compMat]) {
    m.uniforms.uCrop.value.set(crop.x / vw, crop.y / vh, crop.w / vw, crop.h / vh);
  }

  // Segmentación con el mismo aspecto que la pantalla
  if (W >= H) { seg.width = SEG_SIZE; seg.height = Math.max(32, Math.round(SEG_SIZE * H / W)); }
  else { seg.height = SEG_SIZE; seg.width = Math.max(32, Math.round(SEG_SIZE * W / H)); }
  const n = seg.width * seg.height;
  mask = new Float32Array(n); m1 = new Float32Array(n); m2 = new Float32Array(n); m3 = new Float32Array(n);
  maskData = new Uint8Array(n * 4);
  maskTex?.dispose();
  maskTex = new THREE.DataTexture(maskData, seg.width, seg.height, THREE.RGBAFormat);
  maskTex.minFilter = maskTex.magFilter = THREE.LinearFilter;
  maskTex.needsUpdate = true;

  // Fondo aprendido a alta resolución (en la GPU)
  const longSide = Math.min(PLATE_SIZE, Math.round(Math.max(crop.w, crop.h)));
  const pk = longSide / Math.max(W, H);
  const pw = Math.max(16, Math.round(W * pk)), ph = Math.max(16, Math.round(H * pk));
  const type = halfFloat ? THREE.HalfFloatType : THREE.UnsignedByteType;
  [plateRT, fillRT, statsLiveRT, statsPlateRT, statsCovRT, ...downRTs, ...upRTs].forEach((rt) => rt?.dispose());
  plateRT = makeRT(pw, ph, type);
  fillRT = makeRT(pw, ph, type);
  downRTs = []; upRTs = [];
  for (let w = pw, h = ph; w > 2 && h > 2;) {
    w = Math.max(1, w >> 1); h = Math.max(1, h >> 1);
    downRTs.push(makeRT(w, h, type));
    upRTs.push(makeRT(w, h, type));
  }
  statsLiveRT = makeRT(32, 18, THREE.UnsignedByteType);
  statsPlateRT = makeRT(32, 18, THREE.UnsignedByteType);
  statsCovRT = makeRT(32, 18, THREE.UnsignedByteType);
  coverage = 0;
  renderer.setRenderTarget(plateRT); renderer.setClearColor(0x000000, 0); renderer.clear();
  renderer.setRenderTarget(null);
  G.set(1, 1, 1); framesSeen = 0;
  compMat.uniforms.uRes.value.set(W * DPR, H * DPR);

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

function layoutGrid() {
  // En pantallas grandes se limita la densidad para no pasar de MAX_GLYPHS letras 3D
  const minCell = Math.ceil(Math.sqrt((W * H) / (MAX_GLYPHS * 2)));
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
  kData = new Uint8Array(n * 4);
  kTex?.dispose();
  kTex = new THREE.DataTexture(kData, cols, rows, THREE.RGBAFormat);
  kTex.minFilter = kTex.magFilter = THREE.LinearFilter;
  kTex.needsUpdate = true;
  compMat.uniforms.uGridScale.value.set(W / (cols * cell), H / (rows * cell));
  // Umbral de desintegración por celda: ruido + de arriba hacia abajo (como ceniza)
  rndA = new Float32Array(n); rndB = new Float32Array(n); rndC = new Float32Array(n);
  for (let gy = 0; gy < rows; gy++) for (let gx = 0; gx < cols; gx++) {
    const i = gy * cols + gx;
    rndA[i] = Math.random() * 0.6 + (gy / rows) * 0.4;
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
    video: { facingMode: facing, width: { ideal: 1280 }, height: { ideal: 720 }, frameRate: { ideal: 60 } },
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

// ---------- Fondo aprendido (GPU) ----------
function updatePlate() {
  // Exposición antes de aprender este frame (compara vivo vs. guardado en el fondo visible)
  if (framesSeen > WARMUP_FRAMES && (statsTick++ % 4) === 0) measureExposure();
  learnMat.uniforms.uVideo.value = videoTex;
  learnMat.uniforms.uMask.value = maskTex;
  learnMat.uniforms.uInvG.value.set(1 / G.x, 1 / G.y, 1 / G.z);
  // Sin nadie en cuadro (varios frames seguidos) se aprende casi de golpe: es el momento de
  // capturar el fondo limpio. Con alguien, despacio: si el detector tarda un instante en verte
  // al entrar, tu figura no se queda grabada en el fondo.
  emptyFrames = maskMax < 0.2 ? emptyFrames + 1 : 0;
  learnMat.uniforms.uRate.value = emptyFrames > 8 ? 0.9 : 0.3;
  if (framesSeen > WARMUP_FRAMES) pass(learnMat, plateRT);

  // Push: promedios cada vez más pequeños de lo que sí se conoce
  let src = plateRT;
  for (const rt of downRTs) {
    downMat.uniforms.uSrc.value = src.texture;
    pass(downMat, rt);
    src = rt;
  }
  // Pull: desde el más pequeño hacia arriba, rellenando solo los huecos
  const last = downRTs.length - 1;
  for (let i = last - 1; i >= 0; i--) {
    const coarse = i === last - 1 ? downRTs[last] : upRTs[i + 1];
    pullMat.uniforms.uFine.value = downRTs[i].texture;
    pullMat.uniforms.uCoarse.value = coarse.texture;
    pullMat.uniforms.uNormCoarse.value = i === last - 1 ? 1 : 0;
    pullMat.uniforms.uCoarseTexel.value.set(1 / coarse.width, 1 / coarse.height);
    pass(pullMat, upRTs[i]);
  }
  pullMat.uniforms.uFine.value = plateRT.texture;
  pullMat.uniforms.uCoarse.value = (last >= 1 ? upRTs[0] : downRTs[0]).texture;
  pullMat.uniforms.uNormCoarse.value = last >= 1 ? 0 : 1;
  pullMat.uniforms.uCoarseTexel.value.set(1 / downRTs[0].width, 1 / downRTs[0].height);
  pass(pullMat, fillRT);
  renderer.setRenderTarget(null);
}

const statsBufA = new Uint8Array(32 * 18 * 4), statsBufB = new Uint8Array(32 * 18 * 4), statsBufC = new Uint8Array(32 * 18 * 4);
function measureExposure() {
  statsMat.uniforms.uVideo.value = videoTex;
  statsMat.uniforms.uMask.value = maskTex;
  statsMat.uniforms.uPlate.value = plateRT.texture;
  statsMat.uniforms.uMode.value = 0; pass(statsMat, statsLiveRT);
  statsMat.uniforms.uMode.value = 1; pass(statsMat, statsPlateRT);
  renderer.readRenderTargetPixels(statsLiveRT, 0, 0, 32, 18, statsBufA);
  renderer.readRenderTargetPixels(statsPlateRT, 0, 0, 32, 18, statsBufB);
  statsMat.uniforms.uMode.value = 2; pass(statsMat, statsCovRT);
  renderer.readRenderTargetPixels(statsCovRT, 0, 0, 32, 18, statsBufC);
  let cov = 0;
  for (let i = 0; i < statsBufC.length; i += 4) cov += statsBufC[i];
  coverage = cov / (255 * 32 * 18);
  let lr = 0, lg = 0, lb = 0, pr = 0, pg = 0, pb = 0, wsum = 0;
  for (let i = 0; i < statsBufA.length; i += 4) {
    lr += statsBufA[i]; lg += statsBufA[i + 1]; lb += statsBufA[i + 2]; wsum += statsBufA[i + 3];
    pr += statsBufB[i]; pg += statsBufB[i + 1]; pb += statsBufB[i + 2];
  }
  if (wsum < 255 * 40 || pr < 500 || pg < 500 || pb < 500) return; // muy poco fondo visible para medir
  // live ≈ fondo * G  →  G = live / fondo. Zona muerta y suavizado: sin parpadeos ni deriva
  const upd = (cur, target) => {
    const t = Math.min(2.5, Math.max(0.4, target));
    return Math.abs(t / cur - 1) < 0.012 ? cur : cur + (t - cur) * 0.35;
  };
  G.set(upd(G.x, lr / pr), upd(G.y, lg / pg), upd(G.z, lb / pb));
}

// ---------- Bucle principal ----------
let fpsFrames = 0, fpsT = performance.now(), wantShot = false;

function frame(now) {
  requestAnimationFrame(frame);
  if (video.readyState < 2) return;
  const mirror = facing === "user";
  const sw = seg.width, sh = seg.height;
  const prog = dissolveProgress(now);
  const finished = prog >= 1 + FADE_WIN;
  for (const m of [learnMat, statsMat, compMat]) m.uniforms.uMirror.value = mirror ? 1 : 0;

  // 1) Frame pequeño de la cámara + segmentación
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
    segCtx.save();
    if (mirror) { segCtx.translate(sw, 0); segCtx.scale(-1, 1); }
    segCtx.drawImage(frameCanvas, crop.x, crop.y, crop.w, crop.h, 0, 0, sw, sh);
    segCtx.restore();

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

    // m1: borde justo · m2: un poco más amplio (fondo limpio) · m3: amplio (zona a borrar)
    dilate(mask, m1, sw, sh); dilate(m1, m2, sw, sh); dilate(m2, m3, sw, sh);
    let mx = 0;
    for (let i = 0, j = 0; i < mask.length; i++, j += 4) {
      const v = mask[i];
      if (v > mx) mx = v;
      const u = Math.min(1, Math.max(0, (m3[i] - 0.12) / 0.5));
      maskData[j] = v * 255;
      maskData[j + 1] = u * u * (3 - 2 * u) * 255;
      maskData[j + 2] = Math.max(0, 1 - m2[i] * 4) * 255;
      maskData[j + 3] = 255;
    }
    maskMax = mx;
    maskTex.needsUpdate = true;
    px = segCtx.getImageData(0, 0, sw, sh).data;
    updatePlate();
  }
  if (px.length !== sw * sh * 4) return;

  // Progreso de desintegración por celda (0 intacto → 1 desaparecido)
  for (let i = 0, j = 0; i < kCell.length; i++, j += 4) {
    const k = prog <= rndA[i] ? 0 : Math.min(1, (prog - rndA[i]) / FADE_WIN);
    kCell[i] = k; kData[j] = k * 255;
  }
  kTex.needsUpdate = true;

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

  for (let gy = 0; gy < rows && total < MAX_GLYPHS; gy++) {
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
  if (!dissolveStart && total > 80) dissolveStart = now;
  if (total > 0) { pivotX += (sumX / total - pivotX) * 0.15; pivotY += (sumY / total - pivotY) * 0.15; }
  // Todo el cuerpo gira suave alrededor de su centro (se ven los costados de las letras)
  group.position.set(pivotX - W / 2, H / 2 - pivotY, 0);
  group.rotation.set(Math.sin(t * 0.43) * 0.25 * spin, Math.sin(t * 0.7) * 0.5 * spin, 0);
  // La sombra cae justo detrás de las letras y se apaga mientras se deshacen:
  // así no quedan manchas oscuras que delaten tu figura
  shadowPlane.position.set(0, 0, -relief * 0.45 - cell);
  shadowPlane.material.opacity = 0.32 * Math.max(0, 1 - prog * 2.2);
  // La luz principal se mueve un poco: los reflejos corren por las letras
  keyLight.position.x = -W * 0.35 + Math.sin(t * 0.5) * W * 0.15;
  keyLight.target.position.set(pivotX - W / 2, H / 2 - pivotY, 0);
  rimLight.target.position.copy(keyLight.target.position);

  // 3) Pantalla: fondo (video + borrado) y encima las letras 3D
  compMat.uniforms.uVideo.value = videoTex;
  compMat.uniforms.uMask.value = maskTex;
  compMat.uniforms.uFill.value = fillRT.texture;
  compMat.uniforms.uK.value = kTex;
  compMat.uniforms.uTime.value = t;
  compMat.uniforms.uSilOn.value = finished ? 0 : 1;
  compMat.uniforms.uGlass.value = ui.finish.value === "glass" ? 1 : 0;
  compMat.uniforms.uHasFill.value = framesSeen > WARMUP_FRAMES ? 1 : 0;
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
  if (now - fpsT > 500) {
    const fps = Math.round(fpsFrames * 1000 / (now - fpsT));
    ui.fps.textContent = finished ? `${fps} fps · el código y tu cuerpo se deshicieron` : `${fps} fps · ${total} letras 3D`;
    const pct = Math.round(coverage * 100);
    ui.bg.textContent = `Fondo aprendido: ${pct}%` + (pct < 97 ? " · muévete o sal del cuadro un momento" : " ✓");
    ui.bg.classList.toggle("ok", pct >= 97);
    fpsFrames = 0; fpsT = now;
  }
}

// Dilatación 3x3 (máximo) de la máscara
function dilate(src, dst, w, h) {
  for (let y = 0; y < h; y++) {
    const y0 = y > 0 ? y - 1 : 0, y1 = y < h - 1 ? y + 1 : y;
    for (let x = 0; x < w; x++) {
      const x0 = x > 0 ? x - 1 : 0, x1 = x < w - 1 ? x + 1 : x;
      let m = 0;
      for (let yy = y0; yy <= y1; yy++) {
        const r = yy * w;
        for (let xx = x0; xx <= x1; xx++) { const v = src[r + xx]; if (v > m) m = v; }
      }
      dst[y * w + x] = m;
    }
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
$("again").addEventListener("click", () => { dissolveStart = 0; mask.fill(0); $("again").hidden = true; });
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
