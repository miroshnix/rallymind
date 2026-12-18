// The planner in the background (a module worker): plans both players of a point with motion.js
// and bakes their poses, so the page only reads them out. A pose is the rotation of each posed
// bone from its rest (Blender's pose basis, x y z w) and the root bone's offset, FPS a second.
//
// in:  {type: "match", id, players}                  who plays (names and hands)
//      {type: "point", id, k, point}                  plan this point of match `id`
// out: {type: "baked", id, k, bakes: [b0, b1], errors, ms}
//      {type: "failed", id, k, error}
// where b = {names, start, fps, n, stride, racket, data: Float32Array} (its buffer transferred);
// each frame ends with the racket in the right hand: its turn (x y z w) and place in the wrist's
// frame, from `racket` on (the serve's clip moves it in the fingers).
import { Rig, Body, BallTrack, attachClip } from "./motion.js";

const FPS = 120;
let rig = null;
const players = new Map(); // match id -> players

const load = (name) => fetch(new URL(`../assets/${name}`, import.meta.url)).then((r) => r.json());
const ready = load("rig.json").then(async (j) => {
  rig = new Rig(j);
  // the pendulum serve's clip (without it, those serves are planned as the others)
  await load("serve_pendulum.json")
    .then((c) => attachClip(rig, c))
    .catch((e) => console.error("serve clip:", e));
});

self.onmessage = async (e) => {
  const m = e.data;
  if (m.type === "match") {
    players.clear();
    players.set(m.id, m.players);
    return;
  }
  if (m.type !== "point") return;
  try {
    await ready;
    const t0 = performance.now();
    const who = players.get(m.id);
    if (!who) return; // a match no longer shown
    const p = m.point;
    const ball = new BallTrack(p.ball);
    const tLast = Math.max(0, ...p.strokes.map((s) => s.t));
    const bodies = [0, 1].map((i) => new Body(rig, i, who[i], p, ball, tLast).plan());
    const errors = bodies.map((b) => b.contactErrors().map((c) => ({ n: c.n, err: c.err, face: c.face })));
    const bakes = bodies.map((b) => bake(b, p.start, p.end));
    self.postMessage(
      { type: "baked", id: m.id, k: m.k, bakes, errors, ms: performance.now() - t0 },
      bakes.map((b) => b.data.buffer),
    );
  } catch (err) {
    self.postMessage({ type: "failed", id: m.id, k: m.k, error: String(err?.stack ?? err) });
  }
};

function bake(body, start, end) {
  const n = Math.max(2, Math.ceil((end - start) * FPS) + 2);
  const first = body.poseAt(start);
  const names = rig.order.filter((b) => first.D.has(b));
  const racket = names.length * 4 + 3;
  const stride = racket + 7;
  const data = new Float32Array(n * stride);
  for (let f = 0; f < n; f++) {
    const pose = f === 0 ? first : body.poseAt(start + f / FPS);
    let o = f * stride;
    let loc = null;
    for (const name of names) {
      const [q, l] = pose.basis(name);
      data[o++] = q.x;
      data[o++] = q.y;
      data[o++] = q.z;
      data[o++] = q.w;
      if (l) loc = l;
    }
    if (loc) {
      data[o++] = loc.x;
      data[o++] = loc.y;
      data[o++] = loc.z;
    }
    const [q, p] = pose.racket ?? rig.gripQP;
    o = f * stride + racket;
    data[o++] = q.x;
    data[o++] = q.y;
    data[o++] = q.z;
    data[o++] = q.w;
    data[o++] = p.x;
    data[o++] = p.y;
    data[o++] = p.z;
  }
  return { names, start, fps: FPS, n, stride, racket, data };
}
