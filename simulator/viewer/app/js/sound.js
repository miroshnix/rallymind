// The sounds of the ball as the replay plays, from recordings of real table tennis: every touch of
// a racket, bounce on the table and hop on the floor is one impact cut out of a recording (the
// recordings are in viewer/sounds_src, from Freesound, CC0; viewer/tools/sounds cuts them into
// assets/sounds/bank.wav, listed in bank.json: racket and table from one rally, so they belong
// together, the floor from a ball hopping away on tiles). Each event takes one of its kind about
// as hard as it was (a push a soft touch, a loop or a smash a hard one, a fast bounce a loud one,
// the floor's later hops ever softer), never the one just played, a little higher or lower each
// time and as loud as the ball met it; a smash cracks brighter, long pips click shorter and
// harder, the table's edge is a short bright knock, the floor a little duller than the tiles it
// was recorded on. The net and its cord have no recordings: a muffled table knock with the mesh's
// rattle or the tape's buzz made over it. Each comes from where it happened as the camera hears
// it, with a little of the hall's echo. Until the recordings are in (and in Node, which only
// checks the events) the sounds are made instead, as decaying tones over noise.

const clamp = (x, a, b) => Math.min(b, Math.max(a, x));
const len = (v) => Math.hypot(v[0], v[1], v[2]);
const R_BALL = 0.02;
const HALF_W = 0.7625;
const HALF_L = 1.37;
const VOLUME = 0.9;
// the recorded impacts, and how loud each kind plays at full strength (all of them peak at -3 dB)
const BANK = new URL("../assets/sounds/bank.json", import.meta.url);
const LOUD = { racket: 1.25, table: 1.9, floor: 0.95 };
// each recording starts this long before its knock
const PRE = 0.002;
// how much harder (+) or softer (-) than the ball's speeds say each stroke sounds
const HARD = { smash: 0.25, flick: 0.15, loop: 0.12, drive: 0.08, serve: 0, lob: -0.05, block: -0.1, chop: -0.15, push: -0.22 };
// the page remembers sound off (and Node, which checks the sounds, has no storage)
const stored = (key, value) => {
  try {
    const st = globalThis.localStorage;
    if (value === undefined) return st ? st.getItem(key) : null;
    st?.setItem(key, value);
  } catch {
    return null;
  }
};

export class Sound {
  constructor() {
    this.ctx = null;
    this.on = stored("ttsim.sound") !== "off";
    this.events = [];
    this.next = 0; // the next event to sound
    this.until = -Infinity; // the playback time sounded up to
    this.lastT = null;
    this.bank = null; // the recorded impacts by kind, once loaded
    this.loading = null;
    this.last = {}; // the one each kind played last
  }

  /** Start the audio: a page may start it only from a click or a key. */
  unlock() {
    if (!this.ctx) {
      const AC = window.AudioContext || window.webkitAudioContext;
      if (!AC) return;
      this.build(new AC({ latencyHint: "interactive" }));
    }
    if (this.ctx.state === "suspended") this.ctx.resume();
  }

  /** The way every sound goes out, in an audio context (an offline one too, to listen to a
   *  point's sounds in a file or to measure them). */
  build(ctx) {
    this.ctx = ctx;
    this.out = ctx.createGain();
    this.out.gain.value = this.on ? VOLUME : 0;
    // a smash next to the camera must not clip
    const comp = ctx.createDynamicsCompressor();
    comp.threshold.value = -12;
    comp.knee.value = 10;
    comp.ratio.value = 5;
    comp.attack.value = 0.001;
    comp.release.value = 0.15;
    this.out.connect(comp).connect(ctx.destination);
    this.dry = ctx.createGain();
    this.dry.connect(this.out);
    // the recordings carry a little of their own room already
    this.wet = ctx.createGain();
    this.wet.gain.value = 0.12;
    const room = ctx.createConvolver();
    room.buffer = this.hall(1.4);
    this.wet.connect(room).connect(this.out);
    this.noise = this.whiteNoise(2);
    this.load();
    return this;
  }

  /** The recorded impacts: bank.wav fetched and decoded once, each cut into a buffer of its own.
   *  Resolves to the bank, or to null if it cannot be had (the made sounds play then). */
  load() {
    if (this.loading) return this.loading;
    if (typeof fetch !== "function") return (this.loading = Promise.resolve(null));
    const ctx = this.ctx;
    this.loading = (async () => {
      try {
        const m = await (await fetch(BANK)).json();
        const all = await ctx.decodeAudioData(await (await fetch(new URL(m.file, BANK))).arrayBuffer());
        // the context may decode at another rate than the file's
        const k = all.sampleRate / m.rate;
        const data = all.getChannelData(0);
        const bank = {};
        for (const s of m.sounds) {
          const a = Math.round(s.start * k);
          const n = Math.min(Math.round(s.length * k), data.length - a);
          const buf = ctx.createBuffer(1, n, all.sampleRate);
          buf.copyToChannel(data.subarray(a, a + n), 0);
          (bank[s.kind] ??= []).push({ buf, strength: s.strength, brightness: s.brightness });
        }
        for (const list of Object.values(bank)) list.sort((x, y) => x.strength - y.strength);
        this.bank = bank;
      } catch (err) {
        console.warn("ttsim: the recorded sounds did not load, made ones play instead:", err);
      }
      return this.bank;
    })();
    return this.loading;
  }

  /** One recorded impact of a kind about as hard as u (0 the softest, 1 the hardest): one of the
   *  three nearest in strength, never the one that kind played last. */
  pick(kind, u) {
    const list = this.bank?.[kind];
    if (!list?.length) return null;
    const near = list
      .map((r, i) => ({ i, d: Math.abs(r.strength - u) }))
      .filter((x) => x.i !== this.last[kind] || list.length === 1)
      .sort((a, b) => a.d - b.d)
      .slice(0, 3);
    const i = near[Math.floor(Math.random() * near.length)].i;
    this.last[kind] = i;
    return list[i];
  }

  /** A recorded impact knocking at time t, a little higher or lower each time, `a` loud, through
   *  the filters fx, and cut short `short` seconds after its knock if given. */
  clip(out, t, rec, a, fx = [], short = 0) {
    if (a < 1e-4) return;
    const ctx = this.ctx;
    const src = ctx.createBufferSource();
    src.buffer = rec.buf;
    src.playbackRate.value = 1 + (Math.random() - 0.5) * 0.07;
    let node = src;
    for (const f of fx) node = node.connect(f);
    const g = ctx.createGain();
    const at = Math.max(ctx.currentTime, t - PRE);
    g.gain.setValueAtTime(a, at);
    if (short) g.gain.setTargetAtTime(0, at + PRE + short, short / 3);
    node.connect(g).connect(out);
    src.start(at);
  }

  filter(type, f, q = 0.7, gainDb = 0) {
    const b = this.ctx.createBiquadFilter();
    b.type = type;
    b.frequency.value = f;
    b.Q.value = q;
    b.gain.value = gainDb;
    return b;
  }

  toggle(on = !this.on) {
    this.on = on;
    stored("ttsim.sound", on ? "on" : "off");
    if (this.ctx) this.out.gain.setTargetAtTime(on ? VOLUME : 0, this.ctx.currentTime, 0.02);
  }

  /** What sounds in point p, in time order: every racket's touch, every event of the ball, and
   *  the hops on the floor after it fell there (found in its path). */
  setPoint(p, players) {
    const B = p.ball;
    const n = B.length / 4;
    const find = (t) => {
      let lo = 0,
        hi = n - 1;
      if (t <= B[0]) return 0;
      if (t >= B[4 * hi]) return hi;
      while (hi - lo > 1) {
        const m = (lo + hi) >> 1;
        if (B[4 * m] <= t) lo = m;
        else hi = m;
      }
      return lo;
    };
    const at = (t) => {
      const i = find(t),
        j = Math.min(n - 1, i + 1);
      const u = B[4 * j] > B[4 * i] ? clamp((t - B[4 * i]) / (B[4 * j] - B[4 * i]), 0, 1) : 0;
      return [1, 2, 3].map((c) => B[4 * i + c] + (B[4 * j + c] - B[4 * i + c]) * u);
    };
    // the ball's velocity coming into time t
    const vel = (t, h = 0.008) => {
      const a = at(t - 1e-4 - h),
        b = at(t - 1e-4);
      return [(b[0] - a[0]) / h, (b[1] - a[1]) / h, (b[2] - a[2]) / h];
    };
    const strokes = [...p.strokes].filter((s) => s.at).sort((a, b) => a.t - b.t);
    const spinAt = (t) => {
      let s = null;
      for (const st of strokes) if (st.t <= t) s = st;
      return s ? Math.hypot(s.top, s.side) : 0;
    };
    const ev = [];
    for (const s of strokes) {
      // the chopper's backhand is long pips (archetypes.rs)
      const pips = players?.[s.by]?.id === "chopper" && s.wing === "bh";
      ev.push({ t: s.t, what: "racket", pos: s.at, s, vin: len(vel(s.t)), pips });
    }
    for (const e of p.events ?? []) {
      const [t, what, x, y, z] = e;
      if (typeof x !== "number") continue;
      ev.push({ t, what, pos: [x, y, z], v: vel(t), spin: spinAt(t) });
      if (what !== "floor") continue;
      // each hop comes down as fast as it went up: g T / 2 for T in the air
      let up = false,
        last = t;
      for (let i = find(t) + 2; i < n; i++) {
        const z1 = B[4 * i + 3],
          z0 = B[4 * i - 1];
        if (z1 > R_BALL + 0.002) up = true;
        else if (up && z0 > R_BALL + 0.002) {
          const vz = (9.81 * (B[4 * i] - last)) / 2;
          if (vz < 0.3) break;
          ev.push({ t: B[4 * i], what: "floor", pos: [B[4 * i + 1], B[4 * i + 2], R_BALL], v: [0, 0, -vz], spin: 0 });
          last = B[4 * i];
          up = false;
        }
      }
    }
    ev.sort((a, b) => a.t - b.t);
    this.events = ev;
    this.hold(p.start);
  }

  /** Nothing sounds while the replay stands or jumps: start again from time t. */
  hold(t) {
    this.lastT = t;
    this.until = t;
    this.next = this.events.findIndex((e) => e.t > t);
    if (this.next < 0) this.next = this.events.length;
  }

  /** Sound what happens up to playback time t (playing `speed` times real time), heard from
   *  the camera `ears` ({pos, fwd, up}). */
  play(t, speed, ears) {
    if (!this.ctx || !this.on || this.ctx.state !== "running") return this.hold(t);
    if (this.lastT === null || t < this.lastT - 1e-6 || t - this.lastT > 0.25 * speed + 0.05) this.hold(t);
    this.lastT = t;
    this.listen(ears);
    // a little ahead of the picture, so that each sound starts on its moment and not a frame late
    const ahead = t + 0.035 * speed;
    const now = this.ctx.currentTime;
    while (this.next < this.events.length && this.events[this.next].t <= ahead) {
      const e = this.events[this.next++];
      if (e.t > this.until) this.sound(e, now + 0.004 + Math.max(0, (e.t - t) / speed));
    }
    this.until = Math.max(this.until, ahead);
  }

  listen({ pos, fwd, up }) {
    const L = this.ctx.listener;
    if (L.positionX) {
      [L.positionX.value, L.positionY.value, L.positionZ.value] = pos;
      [L.forwardX.value, L.forwardY.value, L.forwardZ.value] = fwd;
      [L.upX.value, L.upY.value, L.upZ.value] = up;
    } else {
      L.setPosition(...pos);
      L.setOrientation(...fwd, ...up);
    }
  }

  // -------------------------------------------------------------------------------- the sounds
  sound(e, t) {
    const out = this.voice(e.pos);
    if (this.bank && this.recorded(out, t, e)) return;
    const j = (d = 0.08) => 1 + (Math.random() - 0.5) * d; // never twice the same
    if (e.what === "racket") this.racket(out, t, e, j);
    else if (e.what === "bounce") this.table(out, t, e, j);
    else if (e.what === "net") this.net(out, t, e, j);
    else if (e.what === "cord") this.cord(out, t, e, j);
    else if (e.what === "edge") this.edge(out, t, e, j);
    else if (e.what === "floor") this.floor(out, t, e, j);
  }

  /** The event's sound from the recordings; false if there is none of its kind (the made one
   *  plays then). */
  recorded(out, t, e) {
    const j = (d = 0.08) => 1 + (Math.random() - 0.5) * d;
    if (e.what === "racket") {
      const s = e.s;
      const hit = clamp((0.4 * e.vin + 0.8 * s.speed) / 22, 0.06, 1.35);
      const rec = this.pick("racket", clamp((hit - 0.12) / 0.95 + (HARD[s.kind] ?? 0) + (e.pips ? 0.15 : 0), 0, 1));
      if (!rec) return false;
      const fx = [];
      // a smash, or the hardest drive or flick, cracks: more of the highs
      if (hit > 0.95) fx.push(this.filter("highshelf", 3200, 0.7, 9 * Math.min(1, (hit - 0.95) / 0.4)));
      // long pips: a harder, shorter click with little of the blade in it
      if (e.pips) fx.push(this.filter("highpass", 1100));
      this.clip(out, t, rec, LOUD.racket * (0.08 + 0.92 * Math.min(1, hit) ** 1.5), fx, e.pips ? 0.025 : 0);
      return true;
    }
    if (e.what === "bounce") {
      const s = clamp(Math.abs(e.v[2]) / 5, 0.05, 1.4);
      const rec = this.pick("table", clamp((s - 0.15) / 1.0, 0, 1));
      if (!rec) return false;
      this.clip(out, t, rec, LOUD.table * (0.08 + 0.92 * Math.min(1.1, s) ** 1.3));
      return true;
    }
    if (e.what === "floor") {
      const s = clamp(Math.abs(e.v[2]) / 5, 0.03, 1.2);
      const rec = this.pick("floor", clamp(s, 0, 1));
      if (!rec) return false;
      // the recordings hop on tiles: a hall's sports floor is duller
      this.clip(out, t, rec, LOUD.floor * (0.05 + 0.95 * Math.min(1, s) ** 1.4), [this.filter("highshelf", 3500, 0.7, -5)]);
      return true;
    }
    if (e.what === "edge") {
      // a short, bright knock of the table's
      const s = clamp(len(e.v) / 7, 0.1, 1.3);
      const rec = this.pick("table", clamp(s, 0, 1));
      if (!rec) return false;
      this.clip(out, t, rec, LOUD.table * 0.9 * Math.min(1.1, s), [this.filter("highpass", 1500), this.filter("peaking", 3500, 1, 4)], 0.04);
      return true;
    }
    if (e.what === "net" || e.what === "cord") {
      // no recordings of these: a table's knock muffled by the mesh or the tape, and the mesh's
      // shake or the tape's buzz made over it
      const net = e.what === "net";
      const s = clamp(len(e.v) / (net ? 9 : 8), 0.1, 1.2);
      const rec = this.pick("table", clamp(0.8 * s, 0, 1));
      if (!rec) return false;
      if (net) {
        this.clip(out, t, rec, LOUD.table * 0.8 * s, [this.filter("lowpass", 900)], 0.05);
        this.rattle(out, t, s, j);
      } else {
        this.clip(out, t, rec, LOUD.table * 0.7 * s, [this.filter("lowpass", 1800)], 0.03);
        this.buzz(out, t, s, j);
      }
      return true;
    }
    return false;
  }

  // the sounds made when there are no recordings ----------------------------------------------
  /** The racket: the blade's knock through the rubber, louder and brighter the harder the ball
   *  meets it, and the rubber's brush, longer and louder the more the racket grazes the ball for
   *  spin rather than hits it (a loop zips up, a chop or a push hisses down); a smash cracks, a
   *  block is short and dead, long pips click and hardly brush. */
  racket(out, t, e, j) {
    const s = e.s;
    const spin = Math.hypot(s.top, s.side);
    const hit = clamp((0.4 * e.vin + 0.8 * s.speed) / 22, 0.06, 1.35);
    let brush = clamp(spin / (spin + 2.2 * s.speed + 6), 0, 0.95);
    let tau = 1 - 0.3 * Math.min(1, hit);
    if (s.kind === "block") {
      brush *= 0.5;
      tau *= 0.6;
    }
    if (e.pips) {
      brush *= 0.35;
      const f = 1750 * j();
      const a = 0.42 * hit ** 1.1;
      for (const [r, g, d] of [[1, 1, 0.011], [1.7, 0.6, 0.007], [2.6, 0.3, 0.004]]) this.tone(out, t, f * r, a * g, d);
      // the pips bend and snap back: a rattle of clicks
      for (let k = 1; k <= 2; k++) this.burst(out, t + k * (0.003 + 0.002 * Math.random()), 0.18 * hit / k, 0.002, "bandpass", 3200 * j(), 1);
    } else {
      const f = 1050 * (1 + 0.2 * Math.min(1, hit)) * j();
      const a = 0.62 * hit ** 1.1 * (1 - 0.45 * brush);
      for (const [r, g, d] of [[1, 1, 0.022], [1.62, 0.55, 0.014], [2.45, 0.3, 0.009], [3.9, 0.12, 0.005]]) this.tone(out, t, f * r * j(0.03), a * g, d * tau);
      this.tone(out, t, 430 * j(), 0.22 * a, 0.02 * tau); // the blade's wood
    }
    this.burst(out, t, 0.4 * hit, 0.0025 + 0.002 * hit, "bandpass", (1500 + 1500 * Math.min(1, hit)) * j(), 0.9);
    if (s.kind === "smash" || s.kind === "flick" || (s.kind === "drive" && hit > 0.9)) this.burst(out, t, 0.3 * hit, 0.004, "highpass", 3000 * j(), 0.7);
    if (brush > 0.05) {
      const dur = 0.018 + 0.05 * brush;
      const a = 0.36 * brush * (0.4 + 0.6 * Math.min(1, spin / 70));
      if (s.top >= 0) this.zip(out, t - 0.3 * dur, a, dur, 1900 * j(), 3800 * j(), 2.2);
      else this.zip(out, t - 0.3 * dur, a * 0.9, dur * 1.2, 2800 * j(), 1600 * j(), 1.6);
    }
  }

  /** The table: the ball's knock and the top's hollow ring under it (lower and longer in the
   *  middle, where the top gives more), with a hiss of skid for a ball that spins hard. */
  table(out, t, e, j) {
    const v = e.v;
    const s = clamp(Math.abs(v[2]) / 5, 0.05, 1.4);
    const flat = Math.hypot(v[0], v[1]);
    const skid = clamp(e.spin / 120, 0, 1) * clamp(flat / 10, 0.2, 1);
    const edge = clamp((Math.abs(e.pos[0]) / HALF_W + Math.abs(e.pos[1]) / HALF_L) / 2, 0, 1);
    this.burst(out, t, 0.5 * s, 0.002, "bandpass", 3000 * j(), 0.7);
    const f = 1750 * (1 + 0.08 * Math.min(1, s)) * j();
    const a = 0.55 * s ** 1.1;
    for (const [r, g, d] of [[1, 1, 0.03], [1.71, 0.45, 0.016], [2.73, 0.2, 0.008]]) this.tone(out, t, f * r * j(0.03), a * g, d);
    const top = 1 + 0.25 * edge;
    for (const [fr, g, d] of [[230, 0.5, 0.065], [395, 0.35, 0.04], [640, 0.2, 0.025]]) this.tone(out, t, fr * top * j(), 0.4 * s * g, d * (1.3 - 0.4 * edge));
    if (skid > 0.05) this.burst(out, t, 0.25 * s * skid, 0.01, "bandpass", 2200 * j(), 1.4);
  }

  /** Into the net: the mesh's dull thud, its shaking, and the post's faint ring. */
  net(out, t, e, j) {
    const s = clamp(len(e.v) / 9, 0.1, 1.2);
    this.burst(out, t, 0.5 * s, 0.03, "lowpass", 650 * j(), 0.7);
    this.rattle(out, t, s, j);
    this.tone(out, t, 620 * j(), 0.08 * s, 0.05);
  }

  /** The net's mesh shaking after the ball went into it. */
  rattle(out, t, s, j) {
    const ctx = this.ctx;
    const src = this.noiseFrom(t, 0.5);
    const band = ctx.createBiquadFilter();
    band.type = "bandpass";
    band.frequency.value = 1300 * j();
    band.Q.value = 1.1;
    const beat = ctx.createGain();
    beat.gain.value = 0.5;
    const lfo = ctx.createOscillator();
    lfo.type = "square";
    lfo.frequency.value = 34 * j(0.2);
    const depth = ctx.createGain();
    depth.gain.value = 0.5;
    lfo.connect(depth).connect(beat.gain);
    const env = this.envelope(t, 0.18 * s, 0.002, 0.06);
    src.connect(band).connect(beat).connect(env).connect(out);
    lfo.start(t);
    lfo.stop(t + 0.5);
  }

  /** The net's cord: a light tick and the tape's short buzz. */
  cord(out, t, e, j) {
    const s = clamp(len(e.v) / 8, 0.1, 1.2);
    this.tone(out, t, 2350 * j(), 0.3 * s, 0.012);
    this.tone(out, t, 3650 * j(), 0.15 * s, 0.007);
    this.burst(out, t, 0.25 * s, 0.006, "bandpass", 1800 * j(), 0.8);
    this.buzz(out, t, s, j);
  }

  /** The net's tape buzzing after the ball touched it. */
  buzz(out, t, s, j) {
    const low = this.ctx.createBiquadFilter();
    low.type = "lowpass";
    low.frequency.value = 900;
    low.connect(out);
    this.tone(low, t, 118 * j(), 0.1 * s, 0.045, "sawtooth");
  }

  /** The table's edge: a sharper, higher clack than the top's. */
  edge(out, t, e, j) {
    const s = clamp(len(e.v) / 7, 0.1, 1.3);
    this.burst(out, t, 0.6 * s, 0.002, "bandpass", 4200 * j(), 0.8);
    const f = 2100 * j();
    for (const [r, g, d] of [[1, 1, 0.02], [1.62, 0.6, 0.011], [2.52, 0.3, 0.006]]) this.tone(out, t, f * r, 0.5 * s * g, d);
    for (const [fr, g, d] of [[300, 0.6, 0.04], [520, 0.4, 0.025]]) this.tone(out, t, fr * j(), 0.25 * s * g, d);
  }

  /** The floor: a duller knock than the table's, quieter with each hop. */
  floor(out, t, e, j) {
    const s = clamp(Math.abs(e.v[2]) / 5, 0.03, 1.2);
    this.burst(out, t, 0.18 * s, 0.002, "bandpass", 2000 * j(), 0.8);
    const f = 760 * j();
    for (const [r, g, d] of [[1, 1, 0.018], [1.66, 0.45, 0.01], [2.55, 0.2, 0.006]]) this.tone(out, t, f * r, 0.28 * s * g, d);
    this.tone(out, t, 150 * j(), 0.18 * s, 0.03);
  }

  // ------------------------------------------------------------------------------ the pieces
  /** Where a sound comes from: the camera hears it from there, fainter further away (but not
   *  as much as in the open air: the hall carries it). */
  voice(pos) {
    const p = this.ctx.createPanner();
    p.panningModel = "equalpower";
    p.distanceModel = "inverse";
    p.refDistance = 3;
    p.rolloffFactor = 0.7;
    p.maxDistance = 60;
    if (p.positionX) [p.positionX.value, p.positionY.value, p.positionZ.value] = pos;
    else p.setPosition(...pos);
    p.connect(this.dry);
    p.connect(this.wet);
    return p;
  }

  /** A gain that rises to `a` in `attack` from t and dies away with time constant `tau`. */
  envelope(t, a, attack, tau) {
    const g = this.ctx.createGain();
    g.gain.setValueAtTime(0, t);
    g.gain.linearRampToValueAtTime(a, t + attack);
    g.gain.setTargetAtTime(0, t + attack, tau);
    return g;
  }

  /** A decaying tone: one of the ball's, the blade's or the table's own. */
  tone(out, t, f, a, tau, type = "sine") {
    if (a < 1e-4) return;
    const o = this.ctx.createOscillator();
    o.type = type;
    o.frequency.value = f;
    o.connect(this.envelope(t, a, 0.0006, tau)).connect(out);
    o.start(t);
    o.stop(t + 0.0006 + 9 * tau);
  }

  noiseFrom(t, dur) {
    const src = this.ctx.createBufferSource();
    src.buffer = this.noise;
    src.start(t, Math.random() * (this.noise.duration - dur - 0.01), dur);
    return src;
  }

  /** A short burst of filtered noise: the click of an impact. */
  burst(out, t, a, tau, type, f, q) {
    if (a < 1e-4) return;
    const bq = this.ctx.createBiquadFilter();
    bq.type = type;
    bq.frequency.value = f;
    bq.Q.value = q;
    this.noiseFrom(t, 0.0004 + 9 * tau).connect(bq).connect(this.envelope(t, a, 0.0004, tau)).connect(out);
  }

  /** The rubber's brush: noise through a narrow band gliding from f0 to f1, swelling and dying
   *  over `dur`. */
  zip(out, t, a, dur, f0, f1, q) {
    t = Math.max(t, this.ctx.currentTime);
    const bq = this.ctx.createBiquadFilter();
    bq.type = "bandpass";
    bq.Q.value = q;
    bq.frequency.setValueAtTime(f0, t);
    bq.frequency.exponentialRampToValueAtTime(f1, t + dur);
    this.noiseFrom(t, dur * 2.5).connect(bq).connect(this.envelope(t, a, 0.3 * dur, 0.35 * dur)).connect(out);
  }

  whiteNoise(seconds) {
    const ctx = this.ctx;
    const buf = ctx.createBuffer(1, Math.floor(seconds * ctx.sampleRate), ctx.sampleRate);
    const d = buf.getChannelData(0);
    for (let i = 0; i < d.length; i++) d[i] = Math.random() * 2 - 1;
    return buf;
  }

  /** The hall's echo: the floor's and the walls' first reflections, then a tail that darkens as
   *  it dies, a little different in each ear. */
  hall(seconds) {
    const ctx = this.ctx;
    const rate = ctx.sampleRate;
    const buf = ctx.createBuffer(2, Math.floor(seconds * rate), rate);
    for (let c = 0; c < 2; c++) {
      const d = buf.getChannelData(c);
      let lp = 0;
      for (let i = 0; i < d.length; i++) {
        const t = i / rate;
        const k = 0.12 + 0.8 * Math.exp(-t / 0.2);
        lp += k * (Math.random() * 2 - 1 - lp);
        d[i] = t < 0.015 ? 0 : 0.5 * lp * Math.exp(-t / 0.33);
      }
      for (const [ms, g] of [[9, 0.5], [17 + 3 * c, 0.32], [26 - 2 * c, 0.25], [38 + 4 * c, 0.18], [55, 0.12]]) d[Math.floor((ms / 1000) * rate)] += g;
    }
    return buf;
  }
}
