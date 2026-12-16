// The net as on a competition table: posts 15.25 cm high whose outer sides stand 15.25 cm
// outside the side lines, each on a screw clamp that grips the edge of the table top (a jaw on
// the playing surface, one under the top pressed up by a screw with a knob), all one matt dark
// colour as the rules want; and a soft mesh. The mesh gives under the ball and swings back:
// a tensioned membrane (a wave equation for how far each knot is pushed along the table, the
// sides held by the posts, the top by the stiff cord, the bottom loose) that the ball, wherever
// the replay has it, pushes ahead of itself; a touch of the cord shakes the cord. Its state at
// a time is played from the point's last touch of the net before it, so it is the same however
// the replay is scrubbed, paused or slowed down.
import * as THREE from "three";

const EDGE = 0.7625; // the table top's side edge, from the centre line (m)
const TOP = 0.76; // the playing surface
const UNDER = 0.735; // the table top's underside
const NET_H = 0.1525; // the net's top over the surface, along its whole length
const POST_OUT = 0.915; // the posts' outer sides: 15.25 cm outside the side lines
const POST_W = 0.02;
const MESH_X = POST_OUT - POST_W; // the mesh runs between the posts' inner sides
const TAPE = 0.015; // the white tape over the cord
const MESH_Z0 = TOP;
const MESH_Z1 = TOP + NET_H - TAPE;
const R = 0.02; // the ball

// the membrane: 2 cm between knots, waves along it at C (the cord's at C_CORD), damped by GAMMA,
// every knot pulled back to its place (the loose bottom less, the cord much more)
const NX = 90;
const NZ = 7;
const C = 4.0;
const C_CORD = 25.0;
const GAMMA = 9.0;
const K_ALL = 350.0;
const K_BOTTOM = 150.0;
const K_TOP = 25000.0;
const DT = 0.0005;
const RC = 0.035; // the ball pushes the mesh into a cap a little wider than itself
const QUIET = 1.5; // s after its last touch the net is still again

export class Net {
  constructor(scene, netTexture) {
    this.group = new THREE.Group();
    this.group.name = "Soft net";
    scene.add(this.group);
    this.buildPosts();
    this.buildMesh(netTexture);
    const n = (NX + 1) * (NZ + 1);
    this.w = new Float32Array(n);
    this.v = new Float32Array(n);
    this.a = new Float32Array(n);
    this.dx = (2 * MESH_X) / NX;
    this.dz = (MESH_Z1 - MESH_Z0) / NZ;
    this.touches = [];
    this.ballAt = null;
    this.t0 = null;
    this.n = null;
    this.still = true;
  }

  // ------------------------------------------------------------------------------ the posts
  buildPosts() {
    // painted steel, matt: the rules want the posts one matt colour, neither white nor yellow
    const mat = new THREE.MeshStandardMaterial({ color: new THREE.Color(0.008, 0.02, 0.06), roughness: 0.62, metalness: 0.3 });
    const knob = new THREE.MeshStandardMaterial({ color: new THREE.Color(0.012, 0.012, 0.014), roughness: 0.75, metalness: 0.0 });
    const parts = [];
    const box = (x0, x1, y0, y1, z0, z1) => {
      const g = new THREE.BoxGeometry(x1 - x0, y1 - y0, z1 - z0);
      g.translate((x0 + x1) / 2, (y0 + y1) / 2, (z0 + z1) / 2);
      return g;
    };
    const cylZ = (x, y, r, z0, z1, seg = 20) => {
      const g = new THREE.CylinderGeometry(r, r, z1 - z0, seg);
      g.rotateX(Math.PI / 2);
      g.translate(x, y, (z0 + z1) / 2);
      return g;
    };
    const screw = EDGE - 0.018; // the screw under the top, a little in from the edge
    const steel = [
      box(EDGE - 0.035, EDGE + 0.02, -0.02, 0.02, TOP, TOP + 0.006), // the jaw on the surface
      box(EDGE + 0.004, EDGE + 0.03, -0.022, 0.022, UNDER - 0.032, TOP + 0.014), // round the edge
      box(EDGE - 0.035, EDGE + 0.03, -0.022, 0.022, UNDER - 0.032, UNDER - 0.021), // the jaw under the top
      box(EDGE + 0.03, POST_OUT, -0.011, 0.011, TOP - 0.003, TOP + 0.015), // out to the post
      box(POST_OUT - POST_W, POST_OUT, -0.011, 0.011, TOP - 0.003, TOP + NET_H), // the post
      cylZ(screw, 0, 0.009, UNDER - 0.021, UNDER, 16), // the screw's pad, pressing up
      cylZ(screw, 0, 0.004, UNDER - 0.05, UNDER - 0.032, 12), // the screw
    ];
    const knobs = [cylZ(screw, 0, 0.017, UNDER - 0.066, UNDER - 0.048, 24)];
    // the cord's end, wound round a pin at the post's top
    const pin = new THREE.CylinderGeometry(0.005, 0.005, 0.026, 12);
    pin.rotateZ(Math.PI / 2);
    pin.translate(POST_OUT - POST_W - 0.004, 0, TOP + NET_H - 0.008);
    steel.push(pin);
    for (const side of [1, -1]) {
      for (const [list, m] of [
        [steel, mat],
        [knobs, knob],
      ]) {
        for (const g0 of list) {
          const g = g0.clone();
          // the other post: a half turn about the vertical (every part is symmetric across the
          // net's plane)
          if (side < 0) g.rotateZ(Math.PI);
          const mesh = new THREE.Mesh(g, m);
          mesh.castShadow = true;
          mesh.receiveShadow = true;
          parts.push(mesh);
        }
      }
    }
    for (const p of parts) this.group.add(p);
  }

  // ------------------------------------------------------------------------------ the mesh
  buildMesh(netTexture) {
    const grid = (rows, z0, z1) => {
      const pos = new Float32Array((NX + 1) * (rows + 1) * 3);
      const uv = new Float32Array((NX + 1) * (rows + 1) * 2);
      const idx = [];
      for (let j = 0; j <= rows; j++)
        for (let i = 0; i <= NX; i++) {
          const k = j * (NX + 1) + i;
          pos[3 * k] = -MESH_X + (2 * MESH_X * i) / NX;
          pos[3 * k + 1] = 0;
          pos[3 * k + 2] = z0 + ((z1 - z0) * j) / rows;
          uv[2 * k] = i / NX;
          uv[2 * k + 1] = j / rows;
          if (i < NX && j < rows) {
            const a = k,
              b = k + 1,
              c = k + NX + 1,
              d = k + NX + 2;
            idx.push(a, b, d, a, d, c);
          }
        }
      const g = new THREE.BufferGeometry();
      g.setAttribute("position", new THREE.BufferAttribute(pos, 3));
      g.setAttribute("uv", new THREE.BufferAttribute(uv, 2));
      g.setIndex(idx);
      g.computeVertexNormals();
      return g;
    };
    const tex = netTexture.clone();
    tex.repeat.set((2 * MESH_X) / 0.013, (MESH_Z1 - MESH_Z0) / 0.013); // a 13 mm mesh
    tex.needsUpdate = true;
    this.meshGeo = grid(NZ, MESH_Z0, MESH_Z1);
    this.mesh = new THREE.Mesh(
      this.meshGeo,
      new THREE.MeshStandardMaterial({ color: new THREE.Color(0.01, 0.015, 0.03), roughness: 0.8, alphaMap: tex, alphaTest: 0.5, side: THREE.DoubleSide }),
    );
    this.mesh.castShadow = true;
    this.mesh.frustumCulled = false;
    this.tapeGeo = grid(1, MESH_Z1, MESH_Z1 + TAPE);
    this.tape = new THREE.Mesh(this.tapeGeo, new THREE.MeshStandardMaterial({ color: new THREE.Color(0.85, 0.85, 0.83), roughness: 0.7, side: THREE.DoubleSide }));
    this.tape.castShadow = true;
    this.tape.frustumCulled = false;
    this.group.add(this.mesh, this.tape);
  }

  // ------------------------------------------------------------------------------ the physics
  /** The point's touches of the net ([t, "net" | "cord", x, y, z] among its events) and where the
   *  ball is at any time. */
  setPoint(events, ballAt) {
    this.ballAt = ballAt;
    const p0 = new THREE.Vector3(),
      p1 = new THREE.Vector3();
    this.touches = (events ?? [])
      .filter((e) => e[1] === "net" || e[1] === "cord")
      .map((e) => {
        // which way the ball goes through the net's plane
        ballAt(e[0] - 0.02, p0);
        ballAt(e[0], p1);
        return { t: e[0], cord: e[1] === "cord", x: e[2], dir: p1.y - p0.y >= 0 ? 1 : -1 };
      });
    this.t0 = null;
    this.rest();
  }

  rest() {
    this.w.fill(0);
    this.v.fill(0);
    this.n = null;
    if (!this.still) this.write();
    this.still = true;
  }

  /** The net at time t of the point. */
  update(t) {
    const near = this.touches.filter((h) => h.t <= t + 0.012 && h.t > t - QUIET);
    if (!near.length || !this.ballAt) {
      if (!this.still) this.rest();
      return;
    }
    // from just before the first of the touches still swinging the net, by whole steps, so the
    // net at a time is the same however the replay got there
    const t0 = near[0].t - 0.02;
    const n = Math.floor((t - t0) / DT + 1e-6);
    if (this.t0 !== t0 || this.n == null || n < this.n) {
      this.w.fill(0);
      this.v.fill(0);
      this.t0 = t0;
      this.n = 0;
    }
    if (n === this.n && !this.still) return;
    const ball = new THREE.Vector3(),
      prev = new THREE.Vector3();
    while (this.n < n) {
      const a = t0 + this.n * DT,
        b = a + DT;
      for (const tc of near) if (tc.cord && tc.t > a && tc.t <= b) this.kick(tc);
      this.step(DT);
      this.ballAt(b, ball);
      this.ballAt(b - 0.001, prev);
      for (const tc of near) if (!tc.cord && b > tc.t - 0.012) this.push(ball, (ball.y - prev.y) / 0.001, tc.dir);
      this.n++;
    }
    this.still = false;
    this.write();
  }

  step(h) {
    const { w, v, a } = this;
    const nx = NX + 1;
    const ix2 = 1 / (this.dx * this.dx),
      iz2 = 1 / (this.dz * this.dz);
    for (let j = 0; j <= NZ; j++)
      for (let i = 1; i < NX; i++) {
        const k = j * nx + i;
        const wxx = (w[k - 1] + w[k + 1] - 2 * w[k]) * ix2;
        let acc;
        if (j === NZ) acc = C_CORD * C_CORD * wxx + C * C * (w[k - nx] - w[k]) * iz2 - K_TOP * w[k];
        else if (j === 0) acc = C * C * (wxx + (w[k + nx] - w[k]) * iz2) - K_BOTTOM * w[k];
        else acc = C * C * (wxx + (w[k + nx] + w[k - nx] - 2 * w[k]) * iz2) - K_ALL * w[k];
        a[k] = acc - GAMMA * v[k];
      }
    for (let j = 0; j <= NZ; j++)
      for (let i = 1; i < NX; i++) {
        const k = j * nx + i;
        v[k] += a[k] * h;
        w[k] += v[k] * h;
      }
  }

  /** The ball, moving at vy across the net, keeps the knots in front of it out of its way. */
  push(b, vy, dir) {
    if (Math.abs(b.y) > 0.15 || Math.abs(b.x) > MESH_X + RC || b.z < MESH_Z0 - RC || b.z > MESH_Z1 + TAPE + RC) return;
    const nx = NX + 1;
    const i0 = Math.max(1, Math.floor((b.x - RC + MESH_X) / this.dx)),
      i1 = Math.min(NX - 1, Math.ceil((b.x + RC + MESH_X) / this.dx));
    const j0 = Math.max(0, Math.floor((b.z - RC - MESH_Z0) / this.dz)),
      j1 = Math.min(NZ, Math.ceil((b.z + RC - MESH_Z0) / this.dz));
    for (let j = j0; j <= j1; j++)
      for (let i = i0; i <= i1; i++) {
        const x = -MESH_X + i * this.dx,
          z = MESH_Z0 + j * this.dz;
        const r2 = (x - b.x) ** 2 + (z - b.z) ** 2;
        if (r2 > RC * RC) continue;
        const front = b.y + dir * (R + 0.003 - r2 / 0.06);
        const k = j * nx + i;
        if (dir * (this.w[k] - front) < 0) {
          this.w[k] = front;
          if (dir * this.v[k] < dir * vy) this.v[k] = vy;
        }
      }
  }

  /** A touch of the cord shakes it (and the mesh under it) the way the ball went. */
  kick(tc) {
    const nx = NX + 1;
    for (let i = 1; i < NX; i++) {
      const x = -MESH_X + i * this.dx;
      const g = Math.exp(-(((x - tc.x) / 0.05) ** 2));
      if (g < 0.01) continue;
      this.v[NZ * nx + i] += tc.dir * 0.6 * g;
      this.v[(NZ - 1) * nx + i] += tc.dir * 0.4 * g;
    }
  }

  write() {
    const nx = NX + 1;
    const pm = this.meshGeo.attributes.position,
      pt = this.tapeGeo.attributes.position;
    for (let k = 0; k < this.w.length; k++) pm.array[3 * k + 1] = this.w[k];
    for (let i = 0; i < nx; i++) {
      const top = this.w[NZ * nx + i];
      pt.array[3 * i + 1] = top;
      pt.array[3 * (nx + i) + 1] = top;
    }
    pm.needsUpdate = true;
    pt.needsUpdate = true;
    this.meshGeo.computeVertexNormals();
  }
}
