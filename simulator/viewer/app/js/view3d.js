// The hall in 3D (three.js): the topspin project's player, racket, table and lights, exported
// from Blender by blender/export_web.py, lit as in the Blender clips (the eight ceiling panels,
// the key, fill and rim area lights, AgX), with soft shadows on the floor and the table, ambient
// occlusion, and the ball blurred as a camera's shutter blurs it. The players' poses come baked
// from the planner (planner.js); `update(t)` puts both bodies and the ball where they are at t.
import * as THREE from "three";
import { GLTFLoader } from "three/addons/loaders/GLTFLoader.js";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";
import { RectAreaLightUniformsLib } from "three/addons/lights/RectAreaLightUniformsLib.js";
import { RoomEnvironment } from "three/addons/environments/RoomEnvironment.js";
import { EffectComposer } from "three/addons/postprocessing/EffectComposer.js";
import { RenderPass } from "three/addons/postprocessing/RenderPass.js";
import { GTAOPass } from "three/addons/postprocessing/GTAOPass.js";
import { OutputPass } from "three/addons/postprocessing/OutputPass.js";
import * as SkeletonUtils from "three/addons/utils/SkeletonUtils.js";
import { SimplexNoise } from "three/addons/math/SimplexNoise.js";
import { Net } from "./net.js";

/** GTAO at a fraction of the screen's resolution, leaving out what has no solid surface: the
 *  hair cards and lashes (alpha-tested), the shadow catchers and the ball's blur. */
class AOPass extends GTAOPass {
  constructor(...args) {
    super(...args);
    this.scale = 0.5;
  }
  setSize(w, h) {
    super.setSize(Math.max(1, Math.round(w * (this.scale ?? 1))), Math.max(1, Math.round(h * (this.scale ?? 1))));
  }
  _overrideVisibility() {
    super._overrideVisibility();
    this.scene.traverse((o) => {
      if (o.userData.noAO && o.visible) {
        o.visible = false;
        this._visibilityCache.push(o);
      }
    });
  }
}

const lin = (r, g, b) => new THREE.Color().setRGB(r, g, b, THREE.LinearSRGBColorSpace);
const rowMajor = (a) => new THREE.Matrix4().fromArray(a).transpose();
const BALL_R = 0.02;
const GHOSTS = 10; // spheres drawing the ball's motion blur
const ONE = new THREE.Vector3(1, 1, 1);

/** The players' shirts: A blue as in the topspin clips, B the red of the Blender replays. */
const SHIRTS = [lin(0.03, 0.3, 0.95), lin(0.9, 0.0, 0.066)];

export class View {
  constructor(canvas) {
    this.canvas = canvas;
    const r = (this.renderer = new THREE.WebGLRenderer({ canvas, antialias: false, powerPreference: "high-performance" }));
    r.outputColorSpace = THREE.SRGBColorSpace;
    // Blender's view is AgX with the "Medium High Contrast" look; three.js has AgX only without a
    // look, which leaves the floor and the shirts pale. Khronos' neutral mapping keeps the colours
    // as Blender shows them.
    r.toneMapping = THREE.NeutralToneMapping;
    r.toneMappingExposure = 1.0;
    r.shadowMap.enabled = true;
    r.shadowMap.type = THREE.PCFShadowMap;
    RectAreaLightUniformsLib.init();
    this.scene = new THREE.Scene();
    this.cameras = {};
    this.camName = "tv";
    this.quality = "high";
    this.players = [];
    this.bakes = [null, null];
    this.ballTrack = null;
  }

  /** Loads the assets (onStep tells what it is doing). */
  async load(onStep = () => {}) {
    onStep("Загружаю зал и игроков…");
    const [rig, sceneDef] = await Promise.all(["assets/rig.json", "assets/scene.json"].map((u) => fetch(u).then((r) => r.json())));
    this.rig = rig;
    const loader = new GLTFLoader();
    const [player, racket, hall] = await Promise.all(["assets/player.glb", "assets/racket.glb", "assets/hall.glb"].map((u) => loader.loadAsync(u)));
    onStep("Готовлю материалы…");
    const tex = await this.textures();
    this.buildHall(hall.scene, sceneDef);
    this.buildPlayers(player.scene, racket.scene, tex);
    this.buildBall();
    this.buildCameras(sceneDef);
    this.buildComposer();
    new ResizeObserver(() => this.resize()).observe(this.canvas);
    this.resize();
    // compile every shader now rather than on the first frames of play
    this.renderer.compile(this.scene, this.camera);
  }

  async textures() {
    const tl = new THREE.TextureLoader();
    const get = (name, srgb) =>
      tl.loadAsync(`assets/tex/${name}`).then((t) => {
        t.flipY = false; // glTF's UVs
        t.colorSpace = srgb ? THREE.SRGBColorSpace : THREE.NoColorSpace;
        t.anisotropy = 8;
        return t;
      });
    const names = {
      skin: ["skin.jpg", true],
      polo: ["polo_color.jpg", true],
      poloN: ["polo_normal.jpg", false],
      poloR: ["polo_rough.jpg", false],
      shortsN: ["shorts_normal.jpg", false],
      shoes: ["shoes.jpg", true],
      shoesN: ["shoes_normal.jpg", false],
      hair: ["hair.png", true],
      brow: ["eyebrow.png", true],
      lash: ["eyelashes.png", true],
      eye: ["eye.png", true],
      teeth: ["teeth.jpg", true],
      tongue: ["tongue.jpg", true],
    };
    const out = {};
    await Promise.all(Object.entries(names).map(([k, [f, s]]) => get(f, s).then((t) => (out[k] = t))));
    return out;
  }

  // ------------------------------------------------------------------------------ the hall
  buildHall(hall, def) {
    const scene = this.scene;
    const bg = def.background.color;
    scene.background = lin(bg[0], bg[1], bg[2]);
    // a dim room around for the reflections and the light the walls send back
    const pmrem = new THREE.PMREMGenerator(this.renderer);
    scene.environment = pmrem.fromScene(new RoomEnvironment(), 0.04).texture;
    scene.environmentIntensity = 0.06;
    const floor = this.floorTextures();
    // the hall's net is stiff and its clamps float outside the table: Net draws its own
    const oldNet = [];
    hall.traverse((o) => {
      if (/^Net(_|$)/.test(o.name)) oldNet.push(o);
      if (!o.isMesh) return;
      const name = o.material.name;
      o.castShadow = true;
      if (name === "Sports Floor") {
        o.castShadow = false;
        planarUV(o.geometry, 2.0);
        o.material = new THREE.MeshStandardMaterial({ map: floor.color, roughnessMap: floor.rough, roughness: 1, metalness: 0 });
      } else if (name === "Outer Floor") {
        o.castShadow = false;
      } else if (name === "Net Mesh") {
        o.material = new THREE.MeshStandardMaterial({
          color: lin(0.01, 0.015, 0.03),
          roughness: 0.8,
          alphaMap: this.netTexture(),
          alphaTest: 0.5,
          side: THREE.DoubleSide,
        });
      } else if (name === "Surround") {
        o.castShadow = false;
        // Blender's cloth has a white sheen that the area lights make glow along the barriers;
        // three.js lights sheen only from the environment, so the barriers see more of it
        o.material = new THREE.MeshPhysicalMaterial({
          color: o.material.color,
          roughness: 0.7,
          sheen: 1,
          sheenColor: lin(1, 1, 1),
          sheenRoughness: 0.5,
          envMap: scene.environment,
          envMapIntensity: 0.6,
        });
      } else if (name === "Table Blue") {
        // (three.js's tone mapping keeps a saturated blue brighter than Blender's AgX look: a
        // little less blue, as measured against a frame of the Blender clips)
        const color = o.material.color.clone().multiply(new THREE.Color(1.05, 0.93, 0.68));
        o.material = new THREE.MeshPhysicalMaterial({ color, roughness: 0.55, clearcoat: 0.08, clearcoatRoughness: 0.35 });
      }
    });
    for (const o of oldNet) o.visible = false;
    scene.add(hall);
    // where the free camera may walk: over the hall's floor, from a ball's height to under its
    // lights (the hall's model has no ceiling or walls up there)
    const box = new THREE.Box3().setFromObject(hall);
    this.walkBox = new THREE.Box3(new THREE.Vector3(box.min.x + 0.3, box.min.y + 0.3, 0.25), new THREE.Vector3(box.max.x - 0.3, box.max.y - 0.3, 8));
    this.net = new Net(scene, this.netTexture());
    // the lights of the Blender scene: area lights with their power in watts
    // (an area light costs the browser as much as all the rest of a frame: the four ceiling panels
    // of each row are one strip as long as the row, with their power)
    const rows = new Map();
    for (const l of def.lights) {
      if (l.type !== "AREA") continue;
      if (l.name.startsWith("Panel")) {
        const x = l.m[3].toFixed(2);
        if (!rows.has(x)) rows.set(x, []);
        rows.get(x).push(l);
        continue;
      }
      const light = new THREE.RectAreaLight(lin(...l.color), 1, l.size, l.shape === "RECTANGLE" ? l.size_y : l.size);
      light.power = l.energy;
      rowMajor(l.m).decompose(light.position, light.quaternion, new THREE.Vector3());
      scene.add(light);
    }
    for (const ls of rows.values()) {
      const ys = ls.map((l) => l.m[7]),
        size = ls[0].size;
      const lo = Math.min(...ys) - size / 2,
        hi = Math.max(...ys) + size / 2;
      const light = new THREE.RectAreaLight(lin(...ls[0].color), 1, size, hi - lo);
      light.power = ls.reduce((sum, l) => sum + l.energy, 0);
      rowMajor(ls[0].m).decompose(light.position, light.quaternion, new THREE.Vector3());
      light.position.y = (lo + hi) / 2;
      scene.add(light);
    }
    // soft shadows from above, caught on the floor and on the table top (the ball's shadow there
    // tells its height): two lights that add no light, only their shadow maps
    this.shadowLights = [];
    for (const [dx, dy] of [
      [0.7, -1.0],
      [-0.7, 1.0],
    ]) {
      const L = new THREE.DirectionalLight(0xffffff, 0);
      L.position.set(dx, dy, 12);
      L.target.position.set(0, 0, 0);
      L.castShadow = true;
      const c = L.shadow.camera;
      Object.assign(c, { left: -4.5, right: 4.5, top: 8.5, bottom: -8.5, near: 6, far: 16 });
      L.shadow.bias = -0.0003;
      scene.add(L, L.target);
      this.shadowLights.push(L);
    }
    const catcher = (w, h, z, opacity) => {
      const m = new THREE.Mesh(
        new THREE.PlaneGeometry(w, h),
        new THREE.ShadowMaterial({ opacity, depthWrite: false, polygonOffset: true, polygonOffsetFactor: -1, polygonOffsetUnits: -4 }),
      );
      m.position.z = z;
      m.receiveShadow = true;
      m.userData.noAO = true;
      scene.add(m);
      return m;
    };
    catcher(7, 14, 0.0005, 0.55);
    catcher(1.525, 2.74, 0.7605, 0.4);
  }

  floorTextures() {
    const n = 512,
      noise = new SimplexNoise({ random: mulberry(7) });
    const c = document.createElement("canvas");
    c.width = c.height = n;
    const r = document.createElement("canvas");
    r.width = r.height = n;
    const cx = c.getContext("2d"),
      rx = r.getContext("2d");
    const ci = cx.createImageData(n, n),
      ri = rx.createImageData(n, n);
    // Blender's floor: fBm noise of scale 180 over the court (grains of 4 to 8 cm, eight octaves
    // of half the weight), a ramp between two reds, and the roughness 0.36..0.5 from the same noise
    const c0 = [0.2, 0.03, 0.022],
      c1 = [0.26, 0.042, 0.03];
    for (let y = 0; y < n; y++)
      for (let x = 0; x < n; x++) {
        // tileable: noise on a torus; a tile is 2 m, so 8 turns of the noise make 4 cm grains
        const a = (x / n) * Math.PI * 2,
          b = (y / n) * Math.PI * 2;
        const at = (s, o) => noise.noise4d(Math.cos(a) * s + o, Math.sin(a) * s + o, Math.cos(b) * s, Math.sin(b) * s);
        let v = 0,
          w = 0.5;
        for (let o = 0; o < 4; o++, w *= 0.5) v += w * at(4 << o, 7 * o);
        v = Math.min(1, Math.max(0, 0.5 + 0.55 * v));
        const i = (y * n + x) * 4;
        for (let k = 0; k < 3; k++) ci.data[i + k] = Math.round(255 * toSRGB(c0[k] + (c1[k] - c0[k]) * v));
        ci.data[i + 3] = 255;
        ri.data[i + 1] = Math.round(255 * (0.36 + 0.14 * v));
        ri.data[i + 3] = 255;
      }
    cx.putImageData(ci, 0, 0);
    rx.putImageData(ri, 0, 0);
    const color = new THREE.CanvasTexture(c),
      rough = new THREE.CanvasTexture(r);
    color.colorSpace = THREE.SRGBColorSpace;
    for (const t of [color, rough]) {
      t.wrapS = t.wrapT = THREE.RepeatWrapping;
      t.anisotropy = 8;
    }
    return { color, rough };
  }

  netTexture() {
    const c = document.createElement("canvas");
    c.width = c.height = 32;
    const x = c.getContext("2d");
    x.fillStyle = "#000";
    x.fillRect(0, 0, 32, 32);
    x.fillStyle = "#fff";
    x.fillRect(0, 0, 32, 4);
    x.fillRect(0, 0, 4, 32);
    const t = new THREE.CanvasTexture(c);
    t.wrapS = t.wrapT = THREE.RepeatWrapping;
    t.repeat.set(1.83 / 0.013, 0.1525 / 0.013); // a 13 mm mesh
    t.anisotropy = 8;
    return t;
  }

  // ------------------------------------------------------------------------------ the players
  buildPlayers(source, racketSrc, tex) {
    const roots = [SkeletonUtils.clone(source), SkeletonUtils.clone(source)];
    const grip = rowMajor(this.rig.grip_fh);
    const posed = this.rig.bones.map((b) => b.name);
    const nameOf = (n) => THREE.PropertyBinding.sanitizeNodeName(n);
    roots.forEach((root, i) => {
      const mats = this.playerMaterials(tex, i);
      root.traverse((o) => {
        if (!o.isMesh) return;
        const key = `${o.userData.name ?? ""} ${o.name}`.toLowerCase();
        const m = pickMaterial(key, mats);
        if (m) o.material = m;
        if (m && m.alphaTest > 0) o.userData.noAO = true;
        o.castShadow = true;
        o.frustumCulled = false; // the bounds do not follow the poses
      });
      const bones = new Map();
      for (const n of posed) {
        const b = root.getObjectByName(nameOf(n));
        if (b) bones.set(n, b);
      }
      const rest = new Map([...bones].map(([n, b]) => [n, { q: b.quaternion.clone(), p: b.position.clone() }]));
      // the fingers hold the racket (right) and hang relaxed (left) all the time
      for (const [n, q] of Object.entries(this.rig.fingers)) {
        const b = root.getObjectByName(nameOf(n));
        if (b) b.quaternion.multiply(new THREE.Quaternion(q[1], q[2], q[3], q[0]));
      }
      const racket = racketSrc.clone(true);
      racket.traverse((o) => {
        if (o.isMesh) o.castShadow = true;
      });
      racket.matrixAutoUpdate = false;
      racket.matrix.copy(grip);
      bones.get("wrist.R").add(racket);
      const anchor = new THREE.Group();
      anchor.matrixAutoUpdate = false;
      anchor.add(root);
      this.scene.add(anchor);
      this.players.push({ root, anchor, bones, rest, cache: null, racket });
    });
  }

  playerMaterials(tex, i) {
    const P = THREE.MeshPhysicalMaterial;
    const nrm = (s) => new THREE.Vector2(s, -s); // glTF normal maps with derivative tangents
    return {
      skin: new P({ map: tex.skin, color: lin(1.0, 0.93, 0.92), roughness: 0.45, clearcoat: 0.1, clearcoatRoughness: 0.3, sheen: 0.25, sheenColor: lin(0.8, 0.25, 0.2), sheenRoughness: 0.6 }),
      polo: new P({ map: tex.polo, color: SHIRTS[i], roughnessMap: tex.poloR, roughness: 1, normalMap: tex.poloN, normalScale: nrm(0.8), sheen: 0.35, sheenColor: lin(0.9, 0.9, 0.9), sheenRoughness: 0.5 }),
      shorts: new P({ color: lin(0.01, 0.01, 0.012), roughness: 0.55, normalMap: tex.shortsN, normalScale: nrm(1), sheen: 0.5, sheenColor: lin(0.4, 0.4, 0.42), sheenRoughness: 0.5 }),
      shoes: new P({ map: tex.shoes, roughness: 0.6, normalMap: tex.shoesN, normalScale: nrm(1) }),
      hair: new P({ map: tex.hair, color: lin(0.05, 0.042, 0.036), roughness: 0.6, sheen: 0.4, sheenColor: lin(0.35, 0.33, 0.32), alphaTest: 0.4, alphaToCoverage: true, side: THREE.DoubleSide }),
      brow: new P({ map: tex.brow, color: lin(0.25, 0.22, 0.2), roughness: 0.7, alphaTest: 0.3, alphaToCoverage: true }),
      lash: new P({ map: tex.lash, color: lin(0.05, 0.04, 0.035), roughness: 0.7, alphaTest: 0.3, alphaToCoverage: true, side: THREE.DoubleSide }),
      eye: new P({ map: tex.eye, roughness: 0.12, clearcoat: 1, clearcoatRoughness: 0.05 }),
      teeth: new P({ map: tex.teeth, roughness: 0.3 }),
      tongue: new P({ map: tex.tongue, roughness: 0.4 }),
    };
  }

  /** Who is who: player i's hand and end (the far player half a turn round, a left-hander mirrored). */
  setPlayers(infos) {
    infos.forEach((info, i) => {
      const far = i === 1;
      const sx = (far ? -1 : 1) * (info.left ? -1 : 1),
        sy = far ? -1 : 1;
      const a = this.players[i].anchor;
      a.matrix.makeScale(sx, sy, 1);
      a.matrixWorldNeedsUpdate = true;
    });
  }

  // ------------------------------------------------------------------------------ the ball
  buildBall() {
    const geo = new THREE.SphereGeometry(BALL_R, 32, 16);
    this.ball = new THREE.Mesh(geo, new THREE.MeshPhysicalMaterial({ color: lin(0.85, 0.85, 0.83), roughness: 0.35, clearcoat: 0.3 }));
    this.ball.castShadow = true;
    this.scene.add(this.ball);
    const ghostMat = new THREE.MeshStandardMaterial({ color: lin(0.85, 0.85, 0.83), roughness: 0.4, transparent: true, opacity: 0.2, depthWrite: false });
    this.ghosts = new THREE.InstancedMesh(geo, ghostMat, GHOSTS);
    this.ghosts.frustumCulled = false;
    this.ghosts.count = 0;
    this.ghosts.userData.noAO = true;
    this.scene.add(this.ghosts);
  }

  /** The ball of a point: t, x, y, z every 0.01 s, flat; and `exact` [t, x, y, z] where it
   *  turns (the contacts and the bounces), so the ball meets the racket and the table there. */
  setBall(flat, exact = []) {
    const all = [];
    for (let i = 0; i + 3 < flat.length; i += 4) all.push([flat[i], flat[i + 1], flat[i + 2], flat[i + 3]]);
    const near = (a, b) => Math.abs(a[0] - b[0]) < 1e-4;
    for (const e of exact) {
      const j = all.findIndex((s) => near(s, e));
      if (j >= 0) all[j] = e;
      else all.push(e);
    }
    all.sort((a, b) => a[0] - b[0]);
    this.ballTrack = { t: all.map((s) => s[0]), p: all.map((s) => new THREE.Vector3(s[1], s[2], s[3])) };
  }

  ballAt(time, out = new THREE.Vector3()) {
    const { t, p } = this.ballTrack;
    if (time <= t[0]) return out.copy(p[0]);
    if (time >= t[t.length - 1]) return out.copy(p[p.length - 1]);
    let lo = 0,
      hi = t.length - 1;
    while (hi - lo > 1) {
      const m = (lo + hi) >> 1;
      if (t[m] <= time) lo = m;
      else hi = m;
    }
    return out.copy(p[lo]).lerp(p[lo + 1], (time - t[lo]) / Math.max(1e-9, t[lo + 1] - t[lo]));
  }

  // ------------------------------------------------------------------------------ cameras
  buildCameras(def) {
    const make = (fovV = 30) => {
      const c = new THREE.PerspectiveCamera(fovV, 16 / 9, 0.05, 80);
      c.up.set(0, 0, 1);
      return c;
    };
    const blender = (name) => {
      const d = def.cameras.find((c) => c.name === name);
      const cam = make();
      cam.userData.fovH = 2 * Math.atan(d.sensor / 2 / d.lens);
      rowMajor(d.m).decompose(cam.position, cam.quaternion, new THREE.Vector3());
      return cam;
    };
    this.cameras = { back: blender("Cam Back"), side: blender("Cam Side"), wide: blender("Cam Wide"), close: blender("Cam Slow") };
    // the topspin project's cameras stood for one player at one spot; in a match they follow the
    // near player (their hips smoothed over a second), and the ones from behind and from the side
    // are further and wider than there, so that the player is seen whole, feet and all
    const lens = (mm) => 2 * Math.atan(18 / mm);
    this.cameras.back.userData.follow = { eye: [-0.4, -4.0, 2.2], look: [-0.15, 3.0, 0.35], lookX: 0.5 };
    this.cameras.back.userData.fovH = lens(35);
    this.cameras.side.userData.follow = { eye: [3.6, 1.4, 1.25], look: [0, 0.1, 0.95], lookX: 1, side: true };
    this.cameras.side.userData.fovH = lens(35);
    this.cameras.close.userData.follow = { eye: [1.9, 2.0, 1.1], look: [0, 0, 1.0], lookX: 1, side: true };
    this.cameras.tv = make();
    this.cameras.front = make();
    this.cameras.wtt = make();
    this.frameTV(null);
    const free = make(40);
    free.position.set(4.2, -6.5, 3.2);
    this.cameras.free = free;
    this.controls = new OrbitControls(free, this.canvas);
    this.controls.target.set(0, 0, 0.8);
    this.controls.enableDamping = true;
    this.controls.maxPolarAngle = Math.PI * 0.49;
    this.controls.enabled = false;
    this.controls.update();
    this.camera = this.cameras.tv;
  }

  /** The television camera: behind and above the near end, from the near player's feet to the
   *  far one's head over the points shown (replay_bl.py's tv_camera); the same from behind the
   *  far end; and WTT's, high at the side of the table by the net, both players across the
   *  picture, the near one on the left. */
  frameTV(points) {
    let yNear = -2.3,
      yFar = 2.3;
    for (const p of points ?? []) {
      const a = p.bodies[0],
        b = p.bodies[1];
      for (let k = 1; k < a.length; k += 2) yNear = Math.min(yNear, a[k]);
      for (let k = 1; k < b.length; k += 2) yFar = Math.max(yFar, b[k]);
    }
    const aim = (cam, near, far, dir) => {
      // dir +1 from the near end, -1 from the far end; near: the feet closest to the camera
      const eye = new THREE.Vector3(0, -9.2 * dir, 3.7);
      const lo = Math.atan2(eye.z, dir * (near - eye.y)),
        hi = Math.atan2(eye.z - 1.95, dir * (far - eye.y));
      const pitch = 0.5 * (lo + hi);
      cam.userData.fovV = (lo - hi) * 1.06;
      cam.position.copy(eye);
      cam.lookAt(eye.clone().add(new THREE.Vector3(0, dir * Math.cos(pitch), -Math.sin(pitch))));
      this.fit(cam);
    };
    aim(this.cameras.tv, yNear - 0.3, yFar + 0.3, 1);
    aim(this.cameras.front, yFar + 0.3, yNear - 0.3, -1);
    const wtt = this.cameras.wtt;
    const look = new THREE.Vector3(0, 0, 0.9);
    wtt.position.set(9.5, 0, 4.3);
    wtt.lookAt(look);
    // as wide as the further player's reach, both players a little in from the picture's edges
    const half = Math.max(-yNear, yFar) + 0.75;
    wtt.userData.fovH = 2 * Math.atan(half / wtt.position.distanceTo(look));
    this.fit(wtt);
  }

  fit(cam) {
    const aspect = this.aspect ?? 16 / 9;
    cam.aspect = aspect;
    if (cam.userData.fovH) cam.fov = (2 * Math.atan(Math.tan(cam.userData.fovH / 2) / aspect) * 180) / Math.PI;
    else if (cam.userData.fovV) {
      // the vertical angle the Blender clips had at 16:9, wider on a narrower window
      const v = cam.userData.fovV;
      const h = 2 * Math.atan(Math.tan(v / 2) * (16 / 9));
      const vv = Math.max(v, 2 * Math.atan(Math.tan(h / 2) / aspect));
      cam.fov = (vv * 180) / Math.PI;
    }
    cam.updateProjectionMatrix();
  }

  /** The hips of both players over the point (the replay's bodies), for the cameras that follow. */
  setPoint(p, left0 = false) {
    this.hips = { start: p.start, step: p.body_step, xy: p.bodies };
    this.left0 = left0;
    this.net.setPoint(p.events, (t, out) => this.ballAt(t, out));
  }

  hipsAt(i, t) {
    const { start, step, xy } = this.hips;
    const a = xy[i],
      n = a.length / 2;
    const x = Math.min(Math.max((t - start) / step, 0), n - 1);
    const j = Math.min(Math.floor(x), n - 2),
      u = x - j;
    return [a[2 * j] + (a[2 * j + 2] - a[2 * j]) * u, a[2 * j + 1] + (a[2 * j + 3] - a[2 * j + 1]) * u];
  }

  follow(cam, t) {
    const f = cam.userData.follow;
    if (!f || !this.hips) return;
    let hx = 0,
      hy = 0;
    for (let k = -5; k <= 5; k++) {
      const [x, y] = this.hipsAt(0, t + k * 0.1);
      hx += x / 11;
      hy += y / 11;
    }
    const sx = f.side && this.left0 ? -1 : 1;
    cam.position.set(hx + sx * f.eye[0], hy + f.eye[1], f.eye[2]);
    cam.lookAt(f.lookX * hx + sx * f.look[0], hy + f.look[1], f.look[2]);
  }

  /** Walks the free camera for dt seconds by the keys held: W and S forward and back where it
   *  looks (level, as a person walks), A and D to the sides, E and Q up and down; `fast` three
   *  times as fast. What it turns around moves with it, so the mouse still turns it from there. */
  walk(keys, dt, fast) {
    const cam = this.cameras.free;
    const fwd = cam.getWorldDirection(new THREE.Vector3());
    fwd.z = 0;
    if (fwd.lengthSq() < 1e-8) fwd.set(0, 1, 0);
    fwd.normalize();
    const right = new THREE.Vector3(fwd.y, -fwd.x, 0);
    const d = new THREE.Vector3();
    if (keys.has("KeyW")) d.add(fwd);
    if (keys.has("KeyS")) d.sub(fwd);
    if (keys.has("KeyD")) d.add(right);
    if (keys.has("KeyA")) d.sub(right);
    if (keys.has("KeyE")) d.z += 1;
    if (keys.has("KeyQ")) d.z -= 1;
    if (d.lengthSq() === 0) return false;
    d.normalize().multiplyScalar((fast ? 7.5 : 2.5) * dt);
    const was = cam.position.clone();
    cam.position.add(d);
    if (this.walkBox) this.walkBox.clampPoint(cam.position, cam.position);
    this.controls.target.add(cam.position.clone().sub(was));
    return true;
  }

  setCamera(name) {
    this.camName = name;
    this.camera = this.cameras[name];
    this.controls.enabled = name === "free";
    for (const p of this.passes ?? []) if ("camera" in p) p.camera = this.camera;
    this.fit(this.camera);
  }

  // ------------------------------------------------------------------------------ rendering
  buildComposer() {
    const r = this.renderer;
    const rt = new THREE.WebGLRenderTarget(2, 2, { type: THREE.HalfFloatType, samples: 4 });
    this.composer = new EffectComposer(r, rt);
    this.renderPass = new RenderPass(this.scene, this.camera);
    this.gtao = new AOPass(this.scene, this.camera, 2, 2);
    this.gtao.updateGtaoMaterial({ radius: 0.35, distanceExponent: 1.5, thickness: 1.5, scale: 1.0, samples: 16 });
    this.gtao.updatePdMaterial({ lumaPhi: 10, depthPhi: 2, normalPhi: 3, radius: 6, samples: 16 });
    this.gtao.blendIntensity = 0.9;
    this.composer.addPass(this.renderPass);
    this.composer.addPass(this.gtao);
    this.composer.addPass(new OutputPass());
    this.passes = [this.renderPass, this.gtao];
    this.setQuality(this.quality);
  }

  setQuality(q) {
    this.quality = q;
    const high = q === "high";
    this.renderer.setPixelRatio(Math.min(window.devicePixelRatio, high ? 1.5 : 1));
    this.gtao.enabled = high;
    for (const L of this.shadowLights) {
      const size = high ? 2048 : 1024;
      if (L.shadow.mapSize.x !== size) {
        L.shadow.mapSize.set(size, size);
        L.shadow.map?.dispose();
        L.shadow.map = null;
      }
      L.shadow.radius = high ? 9 : 5;
    }
    this.resize();
  }

  resize() {
    // the canvas's own box: the page may keep a part of the stage for the playback bar
    const w = Math.max(2, this.canvas.clientWidth),
      h = Math.max(2, this.canvas.clientHeight);
    this.aspect = w / h;
    this.renderer.setSize(w, h, false);
    const pr = this.renderer.getPixelRatio();
    this.composer?.setPixelRatio(pr);
    this.composer?.setSize(w, h);
    for (const c of Object.values(this.cameras)) this.fit(c);
    this.dirty = true;
  }

  /** The bodies baked for a point (planner.js), or null. */
  setBakes(bakes) {
    this.bakes = bakes;
    this.players.forEach((pl, i) => {
      const b = bakes?.[i];
      pl.cache = b ? b.names.map((n) => ({ bone: pl.bones.get(n), rest: pl.rest.get(n), root: n === "root" })) : null;
    });
  }

  /** Both bodies and the ball at time t of the point; `shutter` is how long the camera's
   *  shutter stays open, in the point's own seconds. */
  update(t, shutter) {
    this.follow(this.camera, t);
    const q0 = new THREE.Quaternion(),
      q1 = new THREE.Quaternion(),
      v = new THREE.Vector3();
    this.players.forEach((pl, i) => {
      const b = this.bakes?.[i];
      if (!b || !pl.cache) return;
      const x = (t - b.start) * b.fps;
      const f = Math.min(Math.max(0, Math.floor(x)), b.n - 2);
      const u = Math.min(Math.max(x - f, 0), 1);
      const d = b.data,
        s = b.stride,
        o0 = f * s,
        o1 = o0 + s;
      pl.cache.forEach((c, j) => {
        const k = 4 * j;
        q0.set(d[o0 + k], d[o0 + k + 1], d[o0 + k + 2], d[o0 + k + 3]);
        q1.set(d[o1 + k], d[o1 + k + 1], d[o1 + k + 2], d[o1 + k + 3]);
        if (q0.dot(q1) < 0) q1.set(-q1.x, -q1.y, -q1.z, -q1.w);
        q0.slerp(q1, u);
        if (c.bone) c.bone.quaternion.copy(c.rest.q).multiply(q0);
      });
      const root = pl.cache.find((c) => c.root);
      if (root?.bone) {
        const k = 4 * pl.cache.length;
        v.set(d[o0 + k], d[o0 + k + 1], d[o0 + k + 2]).lerp(new THREE.Vector3(d[o1 + k], d[o1 + k + 1], d[o1 + k + 2]), u);
        root.bone.position.copy(root.rest.p).add(v.applyQuaternion(root.rest.q));
      }
      // the racket in the hand (it moves in the fingers through the serve's clip)
      if (b.racket != null) {
        const k = b.racket;
        q0.set(d[o0 + k], d[o0 + k + 1], d[o0 + k + 2], d[o0 + k + 3]);
        q1.set(d[o1 + k], d[o1 + k + 1], d[o1 + k + 2], d[o1 + k + 3]);
        if (q0.dot(q1) < 0) q1.set(-q1.x, -q1.y, -q1.z, -q1.w);
        q0.slerp(q1, u);
        v.set(d[o0 + k + 4], d[o0 + k + 5], d[o0 + k + 6]).lerp(new THREE.Vector3(d[o1 + k + 4], d[o1 + k + 5], d[o1 + k + 6]), u);
        pl.racket.matrix.compose(v, q0, ONE);
        pl.racket.matrixWorldNeedsUpdate = true;
      }
    });
    if (this.ballTrack) {
      this.net.update(t);
      const p = this.ballAt(t, this.ball.position);
      const a = this.ballAt(t - shutter / 2),
        b = this.ballAt(t + shutter / 2);
      const blur = a.distanceTo(b);
      if (blur > BALL_R * 0.6) {
        // the shutter's streak: the solid ball fades into spheres along its path
        const n = Math.min(GHOSTS, Math.max(3, Math.ceil(blur / (BALL_R * 0.7))));
        const m = new THREE.Matrix4();
        for (let j = 0; j < n; j++) {
          m.makeTranslation(this.ballAt(t - shutter / 2 + (shutter * (j + 0.5)) / n));
          this.ghosts.setMatrixAt(j, m);
        }
        this.ghosts.count = n;
        this.ghosts.instanceMatrix.needsUpdate = true;
        this.ghosts.material.opacity = Math.min(0.6, 1.6 / n);
        this.ball.material.opacity = Math.max(0.15, Math.min(1, (BALL_R * 3) / blur));
        this.ball.material.transparent = this.ball.material.opacity < 1;
      } else {
        this.ghosts.count = 0;
        this.ball.material.opacity = 1;
        this.ball.material.transparent = false;
      }
      this.ball.visible = p.z > -0.5;
    }
  }

  render() {
    this.composer.render();
    this.dirty = false;
  }
}

function pickMaterial(key, m) {
  if (/eyebrow/.test(key)) return m.brow;
  if (/eyelash/.test(key)) return m.lash;
  if (/polo/.test(key)) return m.polo;
  if (/shorts|pants/.test(key)) return m.shorts;
  if (/shoe/.test(key)) return m.shoes;
  if (/hair|short02/.test(key)) return m.hair;
  if (/teeth/.test(key)) return m.teeth;
  if (/tongue/.test(key)) return m.tongue;
  if (/high-poly|highpoly|eye/.test(key)) return m.eye;
  if (/body|base/.test(key)) return m.skin;
  return null;
}

function planarUV(geo, tile) {
  const p = geo.attributes.position;
  const uv = new Float32Array(p.count * 2);
  for (let i = 0; i < p.count; i++) {
    uv[2 * i] = p.getX(i) / tile;
    uv[2 * i + 1] = p.getY(i) / tile;
  }
  geo.setAttribute("uv", new THREE.BufferAttribute(uv, 2));
}

function toSRGB(c) {
  return c <= 0.0031308 ? 12.92 * c : 1.055 * Math.pow(c, 1 / 2.4) - 0.055;
}

function mulberry(seed) {
  return () => {
    seed |= 0;
    seed = (seed + 0x6d2b79f5) | 0;
    let t = Math.imul(seed ^ (seed >>> 15), 1 | seed);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}
