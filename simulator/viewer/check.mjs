// Checks the browser's motion planner (viewer/app/js/motion.js) on a replay, without a browser:
//
//   ./target/release/ttsim replay forehand chopper -o replay.json
//   node viewer/check.mjs replay.json [1-20]
//
// For the points asked (all by default) it plans both players as the page does and prints how long
// that took, the footwork (steps a second, their lengths, both feet in the air, split steps), how
// far the hips had to come down for the legs to reach the feet, how far the racket's sweet
// spot was from the ball at each contact, and every moment a body part or the racket went into
// the table (over it is fine, into it is a fault). Balance: the body's centre of mass (its segments
// weighted as de Leva 1996 gives them) and the point the floor has to push at for the way it
// accelerates (the zero moment point), which must lie under the feet on the floor: one outside
// them is a motion no one could make. And the sounds the page makes of the same points
// (viewer/app/js/sound.js): one for every racket's touch and every event of the ball, in time
// order, each hop on the floor slower than the one before.
import { readFileSync } from "node:fs";
import { fileURLToPath } from "node:url";
import { dirname, join } from "node:path";

const here = dirname(fileURLToPath(import.meta.url));
const { Rig, planPoint, PELVIS_Z, attachClip, adaptServes, checkClip } = await import(join(here, "app/js/motion.js"));
const { Vector3 } = await import(join(here, "app/vendor/three/build/three.module.js"));
const rig = new Rig(JSON.parse(readFileSync(join(here, "app/assets/rig.json"), "utf8")));
// the pendulum serve's clip, as the page plays it (its poses checked against Blender's first;
// NO_CLIP=1 plans those serves as before the clip, to compare)
if (!process.env.NO_CLIP) {
  attachClip(rig, JSON.parse(readFileSync(join(here, "app/assets/serve_pendulum.json"), "utf8")));
  const c = checkClip(rig);
  console.log(`serve clip: posed as in Blender to ${c.turn.toFixed(3)}° (${c.worst}), the hips to ${(1000 * c.move).toFixed(2)} mm`);
}

const [file, range] = process.argv.slice(2);
if (!file) {
  console.error("usage: node viewer/check.mjs REPLAY.json [FROM-TO]");
  process.exit(2);
}
const data = adaptServes(JSON.parse(readFileSync(file, "utf8")), rig);
const [a, b] = (range ?? `1-${data.points.length}`).split("-").map(Number);
const ks = [];
for (let k = a - 1; k < Math.min(b ?? a, data.points.length); k++) ks.push(k);

const bins = [0.08, 0.15, 0.25, 0.4, 0.7, Infinity];
const lengths = bins.map(() => 0);
let steps = 0,
  time = 0,
  flight = 0,
  longest = 0,
  hops = 0,
  opp = 0,
  ms = 0;
const drops = [],
  contacts = [];
// the table: its top and the frame under it (m, the same in each player's own frame); a point of
// the body (a sphere as thick as the part) or of the racket's rim inside it is a fault, and so is
// one under the top further in than the frame under its edges (an arm or a racket gets there only
// through it); as deep as the nearer way out, up or past the edge
const TABLE = { x: 0.7625, y: 1.37, z0: 0.685, z1: 0.76, frame: 0.05 };
const inside = (p, r) => {
  const dx = Math.max(0, Math.abs(p.x) - TABLE.x),
    dy = Math.max(0, Math.abs(p.y) - TABLE.y);
  if (dx === 0 && dy === 0 && p.z - r < TABLE.z1)
    return Math.min(TABLE.z1 + r - p.z, Math.min(TABLE.x - Math.abs(p.x), TABLE.y - Math.abs(p.y)) + r - (p.z + r <= TABLE.z0 ? TABLE.frame : 0));
  return r - Math.hypot(dx, dy, Math.max(0, p.z - TABLE.z1, TABLE.z0 - p.z));
};
// the trunk and the legs as solids: under the table they are free (a leg goes in under it)
const slab = (p, r) => {
  const box = (hx, hy, z0, z1) => {
    const qx = Math.abs(p.x) - hx,
      qy = Math.abs(p.y) - hy,
      qz = Math.abs(p.z - 0.5 * (z0 + z1)) - 0.5 * (z1 - z0);
    return r - Math.hypot(Math.max(qx, 0), Math.max(qy, 0), Math.max(qz, 0)) - Math.min(Math.max(qx, qy, qz), 0);
  };
  const mid = TABLE.z1 - 0.025;
  return Math.max(box(TABLE.x, TABLE.y, mid, TABLE.z1), box(TABLE.x - 0.04, TABLE.y - TABLE.frame, TABLE.z0, mid));
};
// the trunk: no way out under the table
const block = (p, r) => {
  const qx = Math.abs(p.x) - TABLE.x,
    qy = Math.abs(p.y) - TABLE.y,
    qz = p.z - TABLE.z1;
  return r - Math.hypot(Math.max(qx, 0), Math.max(qy, 0), Math.max(qz, 0)) - Math.min(Math.max(qx, qy, qz), 0);
};
const RIM = [];
for (let k = 0; k < 16; k++) RIM.push(new Vector3(0.0755 * Math.cos((k * Math.PI) / 8), 0.1755 + 0.0815 * Math.sin((k * Math.PI) / 8), 0));
const between = (pose, a, b, u) => pose.head(a).lerp(pose.head(b), u);
const PARTS = {
  racket: (pose) => {
    const rk = pose.matrix("wrist.R").multiply(pose.racketM ?? rig.gripFh);
    return RIM.map((q) => [q.clone().applyMatrix4(rk), 0.004]).concat([[new Vector3(0, 0, 0).applyMatrix4(rk), 0.012]]);
  },
  "right forearm": (pose) => [0, 0.5, 1].map((u) => [between(pose, "lowerarm01.R", "wrist.R", u), 0.035]),
  "right upper arm": (pose) => [0.5, 1].map((u) => [between(pose, "upperarm01.R", "lowerarm01.R", u), 0.045]),
  "left hand": (pose) => [
    [pose.head("wrist.L"), 0.03],
    [between(pose, "wrist.L", "finger3-1.L", 0.6), 0.025],
    ...["finger2-1.L", "finger4-1.L", "finger5-1.L"].map((n) => [pose.head(n), 0.016]),
    ...[1, 2, 3, 4, 5].map((f) => [pose.head(`finger${f}-3.L`), 0.026]),
  ],
  "left forearm": (pose) => [0, 0.5].map((u) => [between(pose, "lowerarm01.L", "wrist.L", u), 0.035]),
  "left upper arm": (pose) => [0.5, 1].map((u) => [between(pose, "upperarm01.L", "lowerarm01.L", u), 0.045]),
  head: (pose) => [[new Vector3(0, 0.02, 0.09).applyQuaternion(pose.D.get("head")).add(pose.head("head")), 0.1]],
  // (as round as the drawn body: the mesh's skin from its bones)
  trunk: (pose) =>
    [
      ["spine05", 0.015, 0, 0.14],
      ["spine04", 0.045, 0, 0.14],
      ["spine03", 0.03, 0, 0.13],
      ["spine02", 0.03, 0, 0.145],
      ["spine01", 0.06, 0.03, 0.15],
      ["neck01", 0, 0, 0.08],
    ].map(([n, f, u, r]) => [new Vector3(0, f, u).applyQuaternion(pose.D.get(n)).add(pose.head(n)), r, "block"]),
  thighs: (pose) =>
    ["L", "R"].flatMap((s) => [0, 0.1, 0.3, 0.5, 0.7, 0.9].map((u) => [between(pose, `upperleg01.${s}`, `lowerleg01.${s}`, u), 0.115 - 0.035 * u, true])),
};
// the legs through each other: the shins (round, 5 cm) and the feet (10 cm wide, heel to toes) of
// the two legs nearer than they are thick, by more than a centimetre
function segDist3(p1, q1, p2, q2) {
  const d1 = q1.clone().sub(p1),
    d2 = q2.clone().sub(p2),
    r = p1.clone().sub(p2);
  const a = d1.dot(d1),
    e = d2.dot(d2),
    f = d2.dot(r),
    c = d1.dot(r),
    b = d1.dot(d2);
  const den = a * e - b * b;
  let s = den > 1e-12 ? Math.min(1, Math.max(0, (b * f - c * e) / den)) : 0;
  let t = (b * s + f) / e;
  if (t < 0) [t, s] = [0, Math.min(1, Math.max(0, -c / a))];
  else if (t > 1) [t, s] = [1, Math.min(1, Math.max(0, (b - c) / a))];
  return p1.clone().addScaledVector(d1, s).distanceTo(p2.clone().addScaledVector(d2, t));
}
function legsThrough(pose) {
  const leg = (s) => {
    // (the foot's middle line at the ball: between the big toe's root and the little one's)
    const K = pose.head(`lowerleg01.${s}`),
      A = pose.head(`foot.${s}`),
      T = pose.head(`toe1-1.${s}`).lerp(pose.head(`toe5-1.${s}`), 0.5);
    const f = T.clone().sub(A).setZ(0).normalize();
    const ball = T.clone().setZ(A.z - 0.04);
    return [
      [K, A, 0.05],
      [ball.clone().addScaledVector(f, -0.17), ball.clone().addScaledVector(f, 0.07), 0.05],
    ];
  };
  let o = -1;
  for (const [a0, a1, ra] of leg("L")) for (const [b0, b1, rb] of leg("R")) o = Math.max(o, ra + rb - segDist3(a0, a1, b0, b1));
  return o;
}
const faults = Object.fromEntries(Object.keys(PARTS).map((n) => [n, 0]));
// the centre of mass: each segment's share of the body and where its centre is between its joints
const at = (pose, a, b, u) => pose.head(a).lerp(pose.head(b), u);
function centreOfMass(pose) {
  const hips = at(pose, "upperleg01.L", "upperleg01.R", 0.5),
    shoulders = at(pose, "upperarm01.L", "upperarm01.R", 0.5);
  const parts = [
    [43.46, hips.clone().lerp(shoulders, 0.5)],
    [6.94, pose.head("head").add(new Vector3(0, 0, 0.05))],
  ];
  for (const s of ["L", "R"]) {
    parts.push([2.71, at(pose, `upperarm01.${s}`, `lowerarm01.${s}`, 0.577)], [1.62, at(pose, `lowerarm01.${s}`, `wrist.${s}`, 0.457)]);
    parts.push([0.61, at(pose, `lowerarm01.${s}`, `wrist.${s}`, 1.3)], [14.16, at(pose, `upperleg01.${s}`, `lowerleg01.${s}`, 0.41)]);
    parts.push([4.33, at(pose, `lowerleg01.${s}`, `foot.${s}`, 0.446)], [1.37, at(pose, `foot.${s}`, `toe1-1.${s}`, 0.44)]);
  }
  const c = new Vector3();
  for (const [m, p] of parts) c.addScaledVector(p, m / 100);
  return c;
}
// a foot's sole on the floor: from its heel behind the ankle to its toes past the ball
function sole(pose, s) {
  const A = pose.head(`foot.${s}`),
    T = pose.head(`toe1-1.${s}`);
  let dx = T.x - A.x,
    dy = T.y - A.y;
  const n = Math.hypot(dx, dy) || 1;
  dx /= n;
  dy /= n;
  const pt = (u, v) => [A.x + dx * u - dy * v, A.y + dy * u + dx * v];
  return [pt(-0.07, -0.035), pt(-0.07, 0.035), pt(n + 0.05, 0.045), pt(n + 0.05, -0.045)];
}
function hull(pts) {
  pts = pts.slice().sort((p, q) => p[0] - q[0] || p[1] - q[1]);
  const cr = (o, p, q) => (p[0] - o[0]) * (q[1] - o[1]) - (p[1] - o[1]) * (q[0] - o[0]);
  const lo = [],
    up = [];
  for (const p of pts) {
    while (lo.length >= 2 && cr(lo[lo.length - 2], lo[lo.length - 1], p) <= 0) lo.pop();
    lo.push(p);
  }
  for (const p of pts.reverse()) {
    while (up.length >= 2 && cr(up[up.length - 2], up[up.length - 1], p) <= 0) up.pop();
    up.push(p);
  }
  return lo.slice(0, -1).concat(up.slice(0, -1));
}
// how far a point is outside a convex polygon (0 inside)
function outside(poly, q) {
  let inside = true,
    best = Infinity;
  for (let i = 0; i < poly.length; i++) {
    const p = poly[i],
      r = poly[(i + 1) % poly.length];
    const ex = r[0] - p[0],
      ey = r[1] - p[1];
    if (ex * (q[1] - p[1]) - ey * (q[0] - p[0]) < 0) inside = false;
    const u = Math.max(0, Math.min(1, ((q[0] - p[0]) * ex + (q[1] - p[1]) * ey) / (ex * ex + ey * ey)));
    best = Math.min(best, Math.hypot(p[0] + u * ex - q[0], p[1] + u * ey - q[1]));
  }
  return inside ? 0 : best;
}
const balance = { n: 0, out: [0, 0, 0], worst: [], drop: 0 };
const approach = [0, 0, 0, 0]; // strokes reached with no step, one, two, three or more after the opponent's ball
let ownGap = 0,
  intervals = 0;
const byHeight = [0.8, 0.95, 1.1, Infinity].map((hi) => ({ hi, drops: [] }));
const worst = [];
let frames = 0,
  bad = 0,
  crosses = 0,
  close = 0,
  through = 0;
const throughWorst = [];
// the free hand: how often faster than 8 m/s against its shoulder (a jump, not a swing) and at the face
const freeHand = { fast: 0, fastest: null, face: 0 };
// the pendulum serves played from the clip: their moments in it and handing over to the planned
// motion, and the faults there
const phase = (body, t) => (body.clip ? (t <= body.clip.tA ? "clip" : t < body.clip.tB ? "handover" : null) : null);
const clipped = { clip: { frames: 0, table: 0, through: 0 }, handover: { frames: 0, table: 0, through: 0 } };
for (const k of ks) {
  const t0 = performance.now();
  const P = planPoint(rig, data, k);
  ms += performance.now() - t0;
  time += P.end - P.start;
  for (const body of P.bodies) {
    for (const s of ["L", "R"])
      for (const st of body.steps[s]) {
        if (st.t0 + st.dur < P.start) continue;
        steps++;
        lengths[bins.findIndex((x) => st.p0.distanceTo(st.p1) < x)]++;
      }
    // both feet off the floor at once (a foot turning on its ball stays on it)
    const air = (s) => body.steps[s].filter((st) => st.p0.distanceTo(st.p1) >= 0.08);
    for (const l of air("L"))
      for (const r of air("R")) {
        const f = Math.min(l.t0 + l.dur, r.t0 + r.dur) - Math.max(l.t0, r.t0);
        if (f > 0) {
          flight += f;
          longest = Math.max(longest, f);
        }
      }
    hops += body.hops.length;
    opp += body.opp.filter((to) => to >= P.start && to <= P.end).length;
    // how far the hips came down below the trunk's own height (or the ready height, if lower)
    let low = 0;
    for (let t = P.start; t < P.end; t += 0.02) {
      const [pel] = body.trunk(t);
      const want = Math.min(pel.z - body.zgrid.at(body.zfix, t), 0.8365);
      low = Math.min(low, pel.z - want);
    }
    drops.push({ k, name: body.name, low });
    for (const e of body.contactErrors()) contacts.push({ k, name: body.name, ...e });
    crosses += body.steps.L.concat(body.steps.R).filter((st) => st.cross).length;
    // the steps to each ball: after the opponent met it (the split step not counted)
    const real = body.steps.L.concat(body.steps.R).filter((st) => st.p0.distanceTo(st.p1) >= 0.08);
    body.strokes.forEach((st, i) => {
      if (st.serve) return;
      const from = Math.max(...body.opp.filter((to) => to < st.tc), -Infinity);
      if (from > -Infinity) approach[Math.min(3, real.filter((x) => x.t0 >= from && x.t0 < st.tc).length)]++;
      if (i) {
        ownGap += real.filter((x) => x.t0 >= body.strokes[i - 1].tc && x.t0 < st.tc).length;
        intervals++;
      }
      const [pel] = body.trunk(st.tc);
      byHeight.find((x) => st.P.z < x.hi).drops.push(PELVIS_Z + rig.sole - pel.z);
    });
    const com = [],
      soles = [];
    let hand0 = null;
    for (let t = P.start; t < P.end; t += 1 / 60) {
      const pose = body.poseAt(t);
      frames++;
      const ph = phase(body, t);
      if (ph) clipped[ph].frames++;
      const hand = pose.head("wrist.L").sub(pose.head("upperarm01.L"));
      if (hand0) {
        const v = hand.distanceTo(hand0) * 60;
        if (v > 8) freeHand.fast++;
        if (!freeHand.fastest || v > freeHand.fastest.v) freeHand.fastest = { v, k, name: body.name, t };
      }
      hand0 = hand;
      if (pose.head("wrist.L").distanceTo(new Vector3(0, 0.02, 0.09).applyQuaternion(pose.D.get("head")).add(pose.head("head"))) < 0.17) freeHand.face++;
      com.push(centreOfMass(pose));
      const down = [];
      for (const s of ["L", "R"]) if (body.footShown(s, t)[0].z < 0.01) down.push(...sole(pose, s));
      soles.push(down.length ? hull(down) : null);
      // the feet through each other: the balls of the feet closer than a foot's width
      const [fl] = body.footAt("L", t),
        [fr] = body.footAt("R", t);
      if (Math.hypot(fl.x - fr.x, fl.y - fr.y) < 0.11) close++;
      const lt = legsThrough(pose);
      if (lt > 0.01) {
        through++;
        throughWorst.push({ k, name: body.name, t, d: lt, ph });
        if (ph) clipped[ph].through++;
      }
      let any = false;
      for (const [part, pts] of Object.entries(PARTS)) {
        const d = Math.max(...pts(pose).map(([p, r, solid]) => (solid === "block" ? block(p, r) : solid ? slab(p, r) : inside(p, r))));
        if (d > 0.005) {
          faults[part]++;
          any = true;
          worst.push({ k, name: body.name, t, part, d, ph });
        }
      }
      if (any) bad++;
      if (any && ph) clipped[ph].table++;
    }
    // the zero moment point, from the acceleration over ±0.1 s (so the poses' jitter does not count)
    const K = 6,
      dt = 1 / 60;
    for (let i = K; i < com.length - K; i++) {
      if (!soles[i]) continue;
      const c = com[i];
      const acc = ["x", "y", "z"].map((a) => (com[i + K][a] - 2 * c[a] + com[i - K][a]) / (K * dt) ** 2);
      // coming down faster than falling would need the floor to pull; with the feet hardly
      // pressing, where it pushes means nothing
      if (acc[2] < -9.81) balance.drop++;
      if (9.81 + acc[2] < 3) continue;
      const zmp = [c.x - (c.z / (9.81 + acc[2])) * acc[0], c.y - (c.z / (9.81 + acc[2])) * acc[1]];
      const d = outside(soles[i], zmp);
      balance.n++;
      [0.05, 0.1, 0.2].forEach((lim, q) => (balance.out[q] += d > lim));
      if (d > 0.1) balance.worst.push({ k, name: body.name, t: P.start + i * dt, d, ph: phase(body, P.start + i * dt) });
    }
  }
}

const n1 = (x) => x.toFixed(1);
const pct = (x, n) => `${Math.round((100 * x) / n)}%`;
console.log(`${ks.length} points, ${n1(time)} s of play; planned in ${Math.round(ms / ks.length)} ms a point on average`);
console.log(`steps: ${(steps / time / 2).toFixed(2)} a second for each player`);
console.log(
  `  lengths: <8 cm ${pct(lengths[0], steps)} (turning on the ball of the foot), 8–15 ${pct(lengths[1], steps)}, 15–25 ${pct(lengths[2], steps)}, ` +
    `25–40 ${pct(lengths[3], steps)}, 40–70 ${pct(lengths[4], steps)}, over 70 ${pct(lengths[5], steps)}`,
);
console.log(`  both feet in the air ${n1((100 * flight) / time / 2)}% of the time, ${Math.round(1000 * longest)} ms at most`);
console.log(`  split steps before ${pct(hops, opp)} of the opponent's strokes (${hops} of ${opp})`);
console.log(`  crossover steps: ${crosses}; feet closer than 11 cm in ${close} of ${frames} frames`);
throughWorst.sort((x, y) => y.d - x.d);
console.log(
  `  legs through each other (shins or feet nearer than they are thick, by over 1 cm): ${through} frames` +
    (through ? `; deepest ${throughWorst.slice(0, 3).map((w) => `${n1(100 * w.d)} cm (point ${w.k + 1}, ${w.name}, ${w.t.toFixed(2)} s)`).join(", ")}` : ""),
);
const nA = approach.reduce((x, y) => x + y, 0);
console.log(
  `  steps to a ball after the opponent met it: none ${pct(approach[0], nA)}, one ${pct(approach[1], nA)}, two ${pct(approach[2], nA)}, ` +
    `three or more ${pct(approach[3], nA)}; between two strokes of one's own ${(ownGap / Math.max(1, intervals)).toFixed(1)} on average`,
);
balance.worst.sort((x, y) => y.d - x.d);
const seen = new Set(),
  worstB = balance.worst.filter((w) => !seen.has(`${w.k}${w.name}`) && seen.add(`${w.k}${w.name}`)).slice(0, 3);
console.log(
  `balance: the floor's push outside the feet by more than 5 cm in ${pct(balance.out[0], balance.n)} of the frames with a foot down, ` +
    `10 cm ${pct(balance.out[1], balance.n)}, 20 cm ${pct(balance.out[2], balance.n)}` +
    `; the body coming down faster than it would fall in ${balance.drop} frames` +
    (worstB.length ? `; worst ${worstB.map((w) => `${Math.round(100 * w.d)} cm (point ${w.k + 1}, ${w.name}, ${w.t.toFixed(2)} s)`).join(", ")}` : ""),
);
let lo = 0;
const hs = [];
for (const x of byHeight) {
  const d = x.drops.sort((p, q) => p - q);
  if (d.length) hs.push(`${lo}–${x.hi === Infinity ? "…" : x.hi} m ${Math.round(100 * d[d.length >> 1])} cm (${d.length})`);
  lo = x.hi;
}
console.log(`hips below the ready stance at contact, by the contact's height (median): ${hs.join(", ")}`);
drops.sort((x, y) => x.low - y.low);
console.log(
  `hips lowered for the legs to reach: ${drops
    .slice(0, 3)
    .map((d) => `${Math.round(-100 * d.low)} cm (point ${d.k + 1}, ${d.name})`)
    .join(", ")}; in the median point at most ${Math.round(-100 * drops[drops.length >> 1].low)} cm`,
);
worst.sort((x, y) => y.d - x.d);
console.log(
  `into the table: ${bad} of ${frames} frames (${((100 * bad) / frames).toFixed(2)}%)` +
    (bad
      ? `; ${Object.entries(faults)
          .filter(([, n]) => n)
          .map(([p, n]) => `${p} ${n}`)
          .join(", ")}; deepest ${worst
          .slice(0, 3)
          .map((w) => `${n1(100 * w.d)} cm (${w.part}, point ${w.k + 1}, ${w.name}, ${w.t.toFixed(2)} s)`)
          .join(", ")}`
      : ""),
);
console.log(
  `free hand: faster than 8 m/s against its shoulder in ${freeHand.fast} frames` +
    (freeHand.fastest
      ? ` (fastest ${n1(freeHand.fastest.v)} m/s, point ${freeHand.fastest.k + 1}, ${freeHand.fastest.name}, ${freeHand.fastest.t.toFixed(2)} s)`
      : "") +
    `; nearer than 17 cm to the middle of the head in ${freeHand.face}`,
);
if (clipped.clip.frames) {
  const top = (list, ph, f) => {
    const w = list.filter((x) => x.ph === ph).sort((x, y) => y.d - x.d)[0];
    return w ? `, worst ${f(w)} (point ${w.k + 1}, ${w.name}, ${w.t.toFixed(2)} s)` : "";
  };
  for (const ph of ["clip", "handover"]) {
    const c = clipped[ph];
    console.log(
      `the clip's serves, ${ph === "clip" ? "in the clip" : "handing over"}: ${c.frames} frames; into the table ${c.table}` +
        top(worst, ph, (w) => `${n1(100 * w.d)} cm ${w.part}`) +
        `; legs through each other ${c.through}` +
        top(throughWorst, ph, (w) => `${n1(100 * w.d)} cm`) +
        `; balance` +
        (top(balance.worst, ph, (w) => `${Math.round(100 * w.d)} cm`) || " within 10 cm"),
    );
  }
}
const errs = contacts.map((c) => c.err).sort((x, y) => x - y);
contacts.sort((x, y) => y.err - x.err);
console.log(
  `sweet spot to ball at contact: median ${n1(1000 * errs[errs.length >> 1])} mm, 95% within ${n1(1000 * errs[Math.floor(0.95 * (errs.length - 1))])} mm, ` +
    `worst ${n1(1000 * contacts[0].err)} mm (point ${contacts[0].k + 1}, ${contacts[0].name}, ${contacts[0].kind} ${contacts[0].wing})`,
);
{
  // how many are farther than a centimetre, and the worst of the balls the arm could reach
  const far = contacts.filter((c) => c.err > 0.01).length,
    near = contacts.find((c) => !(c.atTip > 0));
  console.log(
    `  farther than 1 cm: ${far} of ${contacts.length}` +
      (near && near !== contacts[0]
        ? `; of the balls in reach the worst ${n1(1000 * near.err)} mm (point ${near.k + 1}, ${near.name}, ${near.kind} ${near.wing})`
        : ""),
  );
}
{
  const tip = contacts.filter((c) => c.atTip > 0);
  if (tip.length)
    console.log(
      `  out of reach, met nearer the racket's tip: ${tip.length} (` +
        tip.map((c) => `point ${c.k + 1} ${c.name} ${c.kind} ${c.wing} ${n1(100 * c.atTip)} cm out`).join(", ") +
        ")",
    );
}
// the serves by the way they were served
const techs = new Map();
for (const c of contacts) if (c.tech) techs.set(c.tech, [...(techs.get(c.tech) ?? []), c]);
if (techs.size)
  console.log(
    "serves at contact (median, the worst, how many; played from the clip): " +
      [...techs]
        .map(([t, e]) => {
          e.sort((x, y) => x.err - y.err);
          const w = e[e.length - 1],
            clips = e.filter((c) => c.clip).length;
          return `${t} ${n1(1000 * e[e.length >> 1].err)} mm (${n1(1000 * w.err)} in point ${w.k + 1}${w.clip ? ", the clip's" : ""}; ${e.length}${clips ? `, ${clips} from the clip` : ""})`;
        })
        .join(", "),
  );

// the sounds of the same points, as the page makes them
{
  const { Sound } = await import(join(here, "app/js/sound.js"));
  const snd = new Sound();
  const count = {};
  const bad = [];
  for (const k of ks) {
    const p = data.points[k];
    snd.setPoint(p, data.players);
    const ev = snd.events;
    for (const e of ev) count[e.what] = (count[e.what] ?? 0) + 1;
    const touches = p.strokes.filter((s) => s.at).length;
    const told = (p.events ?? []).filter((e) => typeof e[2] === "number");
    const hopsAfter = ev.filter((e) => e.what === "floor").length - told.filter((e) => e[1] === "floor").length;
    count.hops = (count.hops ?? 0) + hopsAfter;
    if (ev.filter((e) => e.what === "racket").length !== touches) bad.push(`point ${k + 1}: ${touches} touches of the racket, other than its sounds`);
    if (ev.length - touches - hopsAfter !== told.length) bad.push(`point ${k + 1}: ${told.length} events of the ball, other than its sounds`);
    for (let i = 1; i < ev.length; i++) if (ev[i].t < ev[i - 1].t) bad.push(`point ${k + 1}: sounds out of order at ${ev[i].t} s`);
    for (const e of ev) {
      if (e.what === "racket" && !(e.vin >= 0 && e.vin < 60)) bad.push(`point ${k + 1}: the ball into the racket at ${e.vin} m/s`);
      if ((e.what === "bounce" || e.what === "floor") && !(e.v[2] < 0)) bad.push(`point ${k + 1}: a ${e.what} at ${e.t} s going up`);
    }
    const floor = ev.filter((e) => e.what === "floor");
    for (let i = 2; i < floor.length; i++) if (-floor[i].v[2] >= -floor[i - 1].v[2]) bad.push(`point ${k + 1}: a hop on the floor at ${floor[i].t} s no slower than the one before`);
  }
  console.log(
    `sounds: ${count.racket ?? 0} of the racket, ${count.bounce ?? 0} of the table, ${count.net ?? 0} of the net, ${count.cord ?? 0} of its cord, ` +
      `${count.edge ?? 0} of the edge, ${count.floor ?? 0} of the floor (${count.hops ?? 0} of them hops after the first); ` +
      (bad.length ? `${bad.length} wrong: ${bad.slice(0, 5).join("; ")}` : "all in order"),
  );
}
