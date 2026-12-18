// The simulator in the browser: pick the two players (their style, hand, every stroke's power,
// spin and precision, their body, head and character), play a match or run a series on
// `ttsim serve` (or, without it, in the browser: local.js), and watch every point of the match
// in 3D.
import { View } from "./view3d.js";
import { Sound } from "./sound.js";
import { Rig, attachClip, adaptServes } from "./motion.js";
import { Local } from "./local.js";

const $ = (s, root = document) => root.querySelector(s);
const num = (v, d = 0) => Number(v).toLocaleString("ru-RU", { minimumFractionDigits: d, maximumFractionDigits: d });
const pct = (v) => `${num(100 * v)}%`;
const pct1 = (v) => `${num(100 * v, 1)}%`;
const errs = (v) => `ошибки ×${num(v, 2)}`;
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
const WINGS = [
  ["fh", "справа", "форхенд"],
  ["bh", "слева", "бэкхенд"],
];
const FIELDS = ["power", "spin", "precision"];
const HOLD = 0.6; // s the last frame of a point stays before the next point
const SPEEDS = [0.1, 0.25, 0.5, 1, 2];

/** h("div", {class: "x", onclick: f}, kids…) */
function h(tag, attrs = {}, ...kids) {
  const e = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) {
    if (v == null || v === false) continue;
    if (k === "class") e.className = v;
    else if (k.startsWith("on")) e.addEventListener(k.slice(2), v);
    else if (k in e && typeof v !== "string") e[k] = v;
    else e.setAttribute(k, v === true ? "" : v);
  }
  for (const k of kids.flat(Infinity)) if (k != null && k !== false) e.append(k);
  return e;
}

// the pendulum serve's clip, which tosses those serves' balls as it does (adaptServes; without it
// they are tossed as the simulation tosses them, and planned as the other serves)
const clipRig = Promise.all(["assets/rig.json", "assets/serve_pendulum.json"].map((u) => fetch(u).then((r) => r.json())))
  .then(([j, c]) => {
    const rig = new Rig(j);
    attachClip(rig, c);
    return rig;
  })
  .catch((e) => {
    console.error("serve clip:", e);
    return null;
  });

// Without `ttsim serve` (on a static host) the simulator compiled to WebAssembly answers the same
// calls in the browser.
let local = null;

async function api(path, body) {
  if (local) return local.call(path, body);
  const r = await fetch(path, body ? { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) } : undefined);
  const j = await r.json().catch(() => ({ error: `${r.status} ${r.statusText}` }));
  if (!r.ok) throw new Error(j.error ?? `${r.status}`);
  return j;
}

// ================================================================================ the players
/** The general numbers of a player, in groups, with the range each slider covers. `low`: less
 *  is better (the slider runs the other way, so right is always better). */
const GENERAL = [
  [
    "Тело",
    [
      { key: "reaction", name: "Реакция", min: 0.12, max: 0.36, step: 0.005, low: true, show: (v) => `${num(v, 3)} с`, hint: "Сколько проходит от удара соперника, пока игрок видит, куда летит мяч, и начинает двигаться." },
      { key: "move_speed", name: "Скорость перемещения", min: 1.5, max: 4.5, step: 0.05, show: (v) => `${num(v, 2)} м/с`, hint: "Наибольшая скорость вдоль стола." },
      { key: "accel", name: "Ускорение и торможение", min: 4, max: 16, step: 0.25, show: (v) => `${num(v, 1)} м/с²`, hint: "Как быстро разгоняется и останавливается." },
      { key: "coping.reach", name: "Удары с опозданием", min: 0.6, max: 2.2, step: 0.05, low: true, show: errs, hint: "Во сколько раз больше ошибок, когда опаздывает к мячу и тянется за ним." },
    ],
  ],
  [
    "Голова",
    [
      { key: "anticipation", name: "Чтение замаха", min: 0, max: 1, step: 0.01, show: pct, hint: "Как рано по замаху соперника видит, куда полетит мяч." },
      { key: "spin_reading", name: "Чтение вращения", min: 0, max: 1, step: 0.01, show: pct, hint: "Как верно читает вращение мяча соперника." },
      { key: "disguise", name: "Скрытность", min: 0, max: 1, step: 0.01, show: pct, hint: "Как хорошо прячет, куда пойдёт подача или удар и сколько в них вращения." },
      { key: "tactics", name: "Тактика", min: 0, max: 1, step: 0.01, show: pct, hint: "Насколько играет по плану против соперника и как скоро замечает его привычки." },
    ],
  ],
  [
    "Характер",
    [
      { key: "aggression", name: "Агрессия", min: 0, max: 1, step: 0.01, show: pct, hint: "Как охотно идёт в атаку." },
      { key: "risk", name: "Риск", min: 0, max: 1, step: 0.01, show: pct, hint: "Как мало оставляет запаса над сеткой и до краёв стола." },
      { key: "consistency", name: "Стабильность", min: 0.5, max: 2.5, step: 0.05, low: true, show: errs, hint: "Множитель всех ошибок исполнения: 1 — норма профессионала." },
    ],
  ],
  [
    "Манера",
    [
      { key: "distance", name: "Дистанция от стола", min: 0.3, max: 3, step: 0.05, show: (v) => `${num(v, 2)} м`, hint: "Где обычно встречает мяч в розыгрыше, за концом стола." },
      {
        key: "home_x",
        name: "Где ждёт мяч",
        min: -0.6,
        max: 0.3,
        step: 0.01,
        show: (v) => (v < -0.005 ? `${num(-100 * v)} см к бэкхенду` : v > 0.005 ? `${num(100 * v)} см к форхенду` : "по центру"),
        hint: "Где стоит поперёк стола, когда соперник в центре.",
      },
      { key: "fh_bias", name: "Любовь к форхенду", min: -0.1, max: 0.2, step: 0.005, show: (v) => `${v < 0 ? "−" : "+"}${num(Math.abs(v), 3)} с`, hint: "Берёт мяч справа, если так удобно не позже, чем слева, на столько секунд." },
      { key: "pivot", name: "Обход под форхенд", min: 0, max: 1, step: 0.01, show: pct, hint: "Как часто обходит мяч слева, чтобы атаковать справа, когда хватает времени." },
      { key: "bh_attack", name: "Атака слева", min: 0, max: 1, step: 0.01, show: pct, hint: "Какую долю задуманных топспинов и смэшей играет и слева; остальное — подрезка, накат или блок." },
    ],
  ],
  [
    "Устойчивость",
    [
      { key: "coping.speed", name: "Быстрые мячи", min: 0.6, max: 2.2, step: 0.05, low: true, show: errs, hint: "Ошибки, когда после удара соперника мало времени, а мяч быстрый." },
      { key: "coping.spin", name: "Сильное вращение", min: 0.6, max: 2.2, step: 0.05, low: true, show: errs, hint: "Ошибки на мячах с сильным вращением." },
      { key: "coping.distance", name: "Чужая дистанция", min: 0.6, max: 2.2, step: 0.05, low: true, show: errs, hint: "Ошибки, когда приходится играть далеко от своей дистанции." },
    ],
  ],
];

const S = { types: [], kinds: [], players: [], job: null };
const typeOf = (id) => S.types.find((t) => t.id === id);

function fromType(id) {
  const t = typeOf(id);
  return { id, name: t.name, named: false, left: t.left, numbers: { ...t.numbers }, skills: structuredClone(t.skills), timing: { ...t.timing }, tech: 1 };
}

/** A slider: {name, min, max, step, value, show, def, low, hint}; onInput(value). */
function slider(o, onInput) {
  const turn = (v) => (o.low ? o.min + o.max - v : v);
  const input = h("input", { type: "range", min: o.min, max: o.max, step: o.step ?? 0.01 });
  input.value = turn(o.value);
  const val = h("span", { class: "val" });
  const show = () => {
    const v = turn(+input.value);
    val.textContent = o.show(v);
    val.classList.toggle("edited", o.def != null && Math.abs(v - o.def) > (o.step ?? 0.01) * 0.51);
  };
  input.addEventListener("input", () => {
    onInput(turn(+input.value));
    show();
  });
  show();
  const root = h("div", { class: "slider", title: o.hint ?? "" }, h("span", { class: "name" }, o.name), val, input);
  root.set = (v) => {
    input.value = turn(v);
    show();
  };
  return root;
}

function seg(options, value, onPick) {
  const root = h("div", { class: "seg" });
  for (const [v, text] of options) {
    const b = h("button", { type: "button", class: v === value ? "on" : "" }, text);
    b.addEventListener("click", () => {
      for (const x of root.children) x.classList.remove("on");
      b.classList.add("on");
      onPick(v);
    });
    root.append(b);
  }
  return root;
}

/** How good a stroke is, in one number: the mean of its three levels (1 = professional norm). */
const level = (s) => Math.cbrt((s.power * s.spin) / s.precision);
const edited = (a, b) => FIELDS.some((f) => Math.abs(a[f] - b[f]) > 1e-6);

function renderCard(i) {
  const pl = S.players[i];
  const t = typeOf(pl.id);
  const root = $(`.player[data-i="${i}"]`);
  const name = h("input", { type: "text", value: pl.name, maxlength: "40", title: "Имя на табло" });
  name.addEventListener("input", () => {
    pl.name = name.value;
    pl.named = name.value.trim() !== "";
  });
  const hand = seg(
    [
      ["right", "правша"],
      ["left", "левша"],
    ],
    pl.left ? "left" : "right",
    (v) => (pl.left = v === "left"),
  );
  const style = h(
    "select",
    { class: "style", title: "Стиль игры" },
    S.types.map((x) => h("option", { value: x.id, selected: x.id === pl.id }, x.name)),
  );
  style.addEventListener("change", () => {
    const next = fromType(style.value);
    if (pl.named) Object.assign(next, { name: pl.name, named: true });
    next.left = pl.left;
    S.players[i] = next;
    renderCard(i);
  });

  // the strokes: a cell for each stroke and wing, opening its three sliders
  const cells = [];
  const refresh = () => {
    for (const c of cells) {
      const s = pl.skills[c.kind][c.wing];
      const l = level(s);
      c.text.textContent = num(100 * l);
      c.bar.style.background = `hsl(${Math.max(0, Math.min(130, ((l - 0.55) / 0.6) * 130))} 70% 45%)`;
      c.el.classList.toggle("edited", edited(s, t.skills[c.kind][c.wing]) || pl.timing[c.kind] !== t.timing[c.kind]);
    }
    summary.querySelector(".changed").textContent = cells.some((c) => c.el.classList.contains("edited")) ? "изменено" : "";
  };
  const summary = h("summary", {}, "Удары: сила, вращение, точность", h("span", { class: "changed" }));
  const grid = h("div", { class: "skills" }, h("span", { class: "h" }), WINGS.map(([, ru, full]) => h("span", { class: "h", title: full }, ru)));
  for (const k of S.kinds) {
    grid.append(h("span", { class: "k" }, k.ru));
    for (const [wing, ru] of WINGS) {
      const text = h("span"),
        bar = h("i", { class: "lvl" });
      const el = h("div", { class: "cell", title: `${k.ru} ${ru}: настроить` }, text, bar);
      el.addEventListener("click", (e) => {
        e.stopPropagation();
        openStroke(i, k, wing, el, refresh);
      });
      cells.push({ kind: k.id, wing, el, text, bar });
      grid.append(el);
    }
  }
  const tech = slider(
    { name: "Техника в целом", min: 0.5, max: 1.3, step: 0.01, value: pl.tech, def: 1, show: pct, hint: "Все удары разом: сила, вращение и точность относительно стиля." },
    (v) => {
      const f = v / pl.tech;
      pl.tech = v;
      for (const k of S.kinds)
        for (const [w] of WINGS) {
          const s = pl.skills[k.id][w];
          s.power *= f;
          s.spin *= f;
          s.precision /= f;
        }
      refresh();
    },
  );
  const strokes = h("details", {}, summary, h("div", { class: "sliders" }, tech), grid, h("div", { class: "note" }, "100 — норма профессионала. Нажмите на клетку, чтобы настроить удар."));

  // body, head, character, manner, steadiness
  const general = h("details", {}, h("summary", {}, "Тело, голова, характер, манера"));
  for (const [group, items] of GENERAL) {
    general.append(h("div", { class: "group" }, group));
    const box = h("div", { class: "sliders" });
    for (const o of items) box.append(slider({ ...o, value: pl.numbers[o.key], def: t.numbers[o.key] }, (v) => (pl.numbers[o.key] = v)));
    general.append(box);
  }
  const reset = h("button", { type: "button", class: "reset", title: "Вернуть все числа стиля" }, "Сбросить к стилю");
  reset.addEventListener("click", () => {
    const next = fromType(pl.id);
    if (pl.named) Object.assign(next, { name: pl.name, named: true });
    next.left = pl.left;
    S.players[i] = next;
    renderCard(i);
  });
  root.replaceChildren(
    h("div", { class: "top" }, name, hand),
    style,
    // (the long pips only when the style does not say so already)
    h("div", { class: "desc" }, t.style, t.long_pips && !/шип/i.test(t.style) ? "; слева длинные шипы" : ""),
    strokes,
    general,
    reset,
  );
  refresh();
}

/** The popover of one stroke of player i: its precision, power and spin, and when it is taken. */
function openStroke(i, kind, wing, anchor, refresh) {
  const pl = S.players[i];
  const t = typeOf(pl.id);
  const s = pl.skills[kind.id][wing];
  const d = t.skills[kind.id][wing];
  const wingRu = WINGS.find((w) => w[0] === wing)[1];
  const pop = $("#pop");
  const after = () => refresh();
  const kids = [
    h("h3", {}, `${kind.ru} ${wingRu}`, h("span", { class: "who" }, ` · ${pl.name || t.name}`)),
    h(
      "div",
      { class: "sliders" },
      slider({ name: "Точность", min: 0.4, max: 1.6, step: 0.01, value: 1 / s.precision, def: 1 / d.precision, show: pct, hint: "Во сколько раз меньше ошибок исполнения, чем в норме профессионала." }, (v) => {
        s.precision = 1 / v;
        after();
      }),
      slider({ name: "Сила", min: 0.5, max: 1.3, step: 0.01, value: s.power, def: d.power, show: pct, hint: "Скорость мяча относительно нормы." }, (v) => {
        s.power = v;
        after();
      }),
      slider({ name: "Вращение", min: 0.5, max: 1.4, step: 0.01, value: s.spin, def: d.spin, show: pct, hint: "Вращение мяча относительно нормы." }, (v) => {
        s.spin = v;
        after();
      }),
    ),
  ];
  if (kind.id !== "serve") kids.push(timingControl(pl, t, kind.id, after));
  kids.push(h("div", { class: "note" }, "100% — норма профессионала. «Когда бьёт» — сразу для обеих сторон."));
  pop.replaceChildren(...kids.filter(Boolean));
  pop.classList.remove("hidden");
  const r = anchor.getBoundingClientRect();
  const w = pop.offsetWidth,
    ph = pop.offsetHeight;
  let left = r.left - w - 10,
    top = r.top - 30;
  if (left < 8) {
    // no room on its left (a narrow window): under the cell, or over it if it does not fit there
    left = Math.min(innerWidth - w - 8, r.right - w);
    top = r.bottom + 6 + ph <= innerHeight - 8 ? r.bottom + 6 : r.top - ph - 6;
  }
  pop.style.left = `${Math.max(8, left)}px`;
  pop.style.top = `${Math.max(8, Math.min(innerHeight - ph - 8, top))}px`;
}

function timingControl(pl, t, kind, after) {
  const v = pl.timing[kind];
  const sel = h("select", {}, h("option", { value: "early" }, "на подъёме"), h("option", { value: "peak" }, "в высшей точке"), h("option", { value: "late" }, "на снижении"));
  sel.value = v === 0 ? "early" : v < 0 ? "peak" : "late";
  const fallback = t.timing[kind] > 0 ? t.timing[kind] : 1;
  const dist = slider({ name: "Где бьёт на снижении", min: 0.2, max: 4, step: 0.05, value: v > 0 ? v : fallback, def: t.timing[kind] > 0 ? t.timing[kind] : null, show: (x) => `${num(x, 2)} м за столом` }, (x) => {
    pl.timing[kind] = x;
    after();
  });
  dist.hidden = !(v > 0);
  sel.addEventListener("change", () => {
    const late = sel.value === "late";
    pl.timing[kind] = sel.value === "early" ? 0 : sel.value === "peak" ? -1 : fallback;
    if (late) dist.set(fallback);
    dist.hidden = !late;
    after();
  });
  return h("div", { class: "timing" }, h("label", {}, "Когда бьёт ", sel), dist);
}

/** What the server is sent for player i: the style and what differs from it. */
function request(i) {
  const pl = S.players[i];
  const t = typeOf(pl.id);
  const set = {};
  for (const k of Object.keys(t.numbers)) if (Math.abs(pl.numbers[k] - t.numbers[k]) > 1e-9) set[k] = +pl.numbers[k].toFixed(4);
  for (const { id: kind } of S.kinds) {
    for (const [w] of WINGS)
      for (const f of FIELDS) {
        const a = pl.skills[kind][w][f],
          b = t.skills[kind][w][f];
        if (Math.abs(a - b) > 1e-9) set[`${f}.${kind}.${w}`] = +a.toFixed(4);
      }
    if (pl.timing[kind] !== t.timing[kind]) set[`timing.${kind}`] = pl.timing[kind];
  }
  return { id: pl.id, left: pl.left, name: (pl.name.trim() || t.name).slice(0, 37), set };
}

function requests() {
  const a = request(0),
    b = request(1);
  if (a.name === b.name) {
    a.name += " А";
    b.name += " Б";
  }
  return { a, b };
}

// ================================================================================ match and series
async function playMatch() {
  const btn = $("#playMatch");
  btn.disabled = true;
  $("#matchInfo").textContent = "Играю матч…";
  try {
    const m = await api("/api/match", { ...requests(), seed: seedValue(), best_of: +$("#bestOf").value });
    const rig = await clipRig;
    if (rig) adaptServes(m.replay, rig);
    const names = m.replay.players.map((p) => p.name);
    $("#matchInfo").replaceChildren(
      h("div", { class: "big" }, `${names[0]} ${m.score[0]}:${m.score[1]} ${names[1]}`),
      h("div", {}, `партии ${m.games.map((g) => g.join(":")).join(", ")} · ${m.replay.points.length} ${plural(m.replay.points.length, "очко", "очка", "очков")} · сид ${m.seed}`),
    );
    player.load(m.replay, m);
  } catch (e) {
    $("#matchInfo").textContent = `Не получилось: ${e.message}`;
  } finally {
    btn.disabled = false;
  }
}

const seedValue = () => Math.max(0, Math.min(4294967295, Math.floor(+$("#seed").value || 0)));

async function runSeries() {
  const run = $("#runSeries"),
    stop = $("#stopSeries");
  run.disabled = true;
  stop.disabled = false;
  $("#seriesHead").textContent = "";
  $("#seriesText").classList.add("hidden");
  const bar = $("#progress");
  bar.classList.remove("hidden");
  let job = null;
  try {
    const r = await api("/api/series", { ...requests(), matches: +$("#matches").value, seed: seedValue(), best_of: +$("#bestOf").value });
    job = S.job = r.job;
    for (;;) {
      const st = await api(`/api/jobs/${job}`);
      const share = st.total ? st.done / st.total : 0;
      $(".fill", bar).style.width = `${100 * share}%`;
      const rate = st.seconds > 0 ? st.done / st.seconds : 0;
      $(".text", bar).textContent = `${num(st.done)} из ${num(st.total)} · ${num(st.seconds, 1)} с${rate ? ` · ${num(rate)} матчей/с` : ""}`;
      if (st.finished) {
        showReport(st);
        break;
      }
      await sleep(250);
    }
  } catch (e) {
    $("#seriesHead").textContent = `Не получилось: ${e.message}`;
  } finally {
    if (S.job === job) S.job = null;
    run.disabled = false;
    stop.disabled = true;
  }
}

function showReport(st) {
  const r = st.result;
  const head = $("#seriesHead");
  if (!r?.report) {
    head.textContent = r?.text ?? (typeof r === "string" ? r : "Серия остановлена до первого матча.");
    return;
  }
  const R = r.report;
  const [A, B] = R.players;
  const sa = R.win_share_a;
  const share = (a, b) => (a + b > 0 ? a / (a + b) : 0.5);
  head.replaceChildren(
    h(
      "div",
      { class: "share" },
      h("div", { class: "a", style: `width:${Math.max(12, 100 * sa)}%` }, `${A.name} ${pct1(sa)}`),
      h("div", { class: "b", style: `width:${Math.max(12, 100 * (1 - sa))}%` }, `${pct1(1 - sa)} ${B.name}`),
    ),
    h("div", {}, `матчей выиграно; 95%: ${pct1(R.win_share_a_ci95[0])}–${pct1(R.win_share_a_ci95[1])}`),
    h("div", {}, `партий ${pct1(share(A.games_won, B.games_won))}, очков ${pct1(share(A.points_won, B.points_won))} у ${A.name}`),
    h("div", { class: "dim" }, `${num(R.matches)} ${plural(R.matches, "матч", "матча", "матчей")} за ${num(R.seconds, 1)} с${st.stopped ? " — серия остановлена" : ""}`),
  );
  const det = $("#seriesText");
  $("pre", det).textContent = r.text;
  det.classList.remove("hidden");
  det.open = true;
}

// ================================================================================ planning in the background
/** Workers that plan and bake the points; the current point first, then the next ones. */
class Planner {
  constructor(n) {
    this.workers = Array.from({ length: n }, () => this.spawn());
    this.cache = new Map();
    this.queue = [];
    this.id = 0;
    this.onReady = () => {};
  }
  spawn() {
    const w = new Worker(new URL("./planner.js", import.meta.url), { type: "module" });
    w.job = null;
    w.onmessage = (e) => this.done(w, e.data);
    w.onerror = (e) => {
      console.error("planner:", e.message);
      w.job = null;
      this.pump();
    };
    return w;
  }
  setMatch(id, replay) {
    this.id = id;
    this.replay = replay;
    this.cache.clear();
    this.queue = [];
    for (const w of this.workers) w.postMessage({ type: "match", id, players: replay.players });
  }
  busy(k) {
    return this.workers.some((w) => w.job && w.job.id === this.id && w.job.k === k);
  }
  /** Plan these points, in this order, those not planned yet. */
  want(ks) {
    const n = this.replay.points.length;
    this.queue = ks.filter((k, j) => k >= 0 && k < n && ks.indexOf(k) === j && !this.cache.has(k) && !this.busy(k));
    this.pump();
  }
  get(k) {
    return this.cache.get(k) ?? null;
  }
  pump() {
    for (const w of this.workers) {
      if (w.job || !this.queue.length) continue;
      const k = this.queue.shift();
      w.job = { id: this.id, k };
      w.postMessage({ type: "point", id: this.id, k, point: this.replay.points[k] });
    }
  }
  done(w, m) {
    w.job = null;
    if (m.id === this.id) {
      if (m.type === "baked") {
        this.cache.set(m.k, m);
        const worst = Math.max(0, ...m.errors.flat().map((e) => e.err));
        console.info(`очко ${m.k + 1}: движения за ${num(m.ms)} мс, ракетка у мяча точнее ${num(1000 * worst, 1)} мм`);
        this.trim();
        this.onReady(m.k);
      } else if (m.type === "failed") {
        console.error(`очко ${m.k + 1}:`, m.error);
        this.onFailed?.(m.k, m.error);
      }
    }
    this.pump();
  }
  trim() {
    const near = player.k;
    const ks = [...this.cache.keys()].sort((a, b) => Math.abs(b - near) - Math.abs(a - near));
    while (ks.length > 8) this.cache.delete(ks.shift());
  }
}

// ================================================================================ playback
function caption(text) {
  let name = "",
    rest = text;
  const i = text.indexOf(": ");
  if (i >= 0) {
    name = text.slice(0, i);
    rest = text.slice(i + 2);
  }
  const head = rest.split(" (")[0].split(": ")[0];
  let ball = rest.includes("): ") ? rest.slice(rest.indexOf("): ") + 3) : rest.includes(": ") ? rest.slice(rest.indexOf(": ") + 2) : "";
  let outcome = "";
  const j = ball.indexOf(" → ");
  if (j >= 0) {
    outcome = ball.slice(j + 3);
    ball = ball.slice(0, j);
  }
  if (!outcome && rest.includes("→ ")) outcome = rest.slice(rest.lastIndexOf("→ ") + 2);
  let line = name ? `${name}: ${head}` : head;
  if (outcome && outcome !== "в стол") line += ` → ${outcome}`;
  return [line, ball.split(", ").filter((p) => p && !p.includes("над сеткой")).join(", ")];
}

const clamp = (x, a, b) => Math.min(b, Math.max(a, x));
const plural = (n, one, few, many) => {
  const a = n % 10,
    b = n % 100;
  return a === 1 && b !== 11 ? one : a >= 2 && a <= 4 && (b < 10 || b >= 20) ? few : many;
};

const player = {
  replay: null,
  match: null,
  id: 0,
  k: 0,
  t: 0,
  playing: false,
  ready: false,
  shownOnce: false,
  speed: 1,
  scrub: false,
  caps: [],
  tResult: 0,
  hud: {},

  load(replay, match) {
    this.id++;
    this.replay = replay;
    this.match = match;
    planner.setMatch(this.id, replay);
    view.setPlayers(replay.players);
    view.frameTV(replay.points);
    const names = replay.players.map((p) => p.name);
    $("#points").replaceChildren(
      ...replay.points.map((p, k) => h("option", { value: k }, `${k + 1}. Партия ${p.game}, ${p.score[0]}:${p.score[1]} → ${names[p.winner]}, ${p.strokes.length} ${plural(p.strokes.length, "удар", "удара", "ударов")}`)),
    );
    for (const i of [0, 1]) $(`#score .row[data-i="${i}"] .name`).textContent = names[i];
    $("#score").classList.remove("hidden");
    $("#bar").classList.remove("hidden");
    this.goTo(0, true);
  },

  goTo(k, playing = this.playing) {
    const pts = this.replay.points;
    k = Math.max(0, Math.min(pts.length - 1, k));
    this.k = k;
    const p = pts[k];
    this.t = p.start;
    this.ready = false;
    this.setPlaying(playing);
    // the ball through the contacts and the bounces exactly, not only every 0.01 s
    const exact = [];
    for (const s of p.strokes) if (s.at) exact.push([s.t, ...s.at]);
    for (const e of p.events ?? []) if (typeof e[2] === "number") exact.push([e[0], e[2], e[3], e[4]]);
    view.setBall(p.ball, exact);
    view.setPoint(p, !!this.replay.players[0].left);
    sound.setPoint(p, this.replay.players);
    const strokes = [...p.strokes].sort((a, b) => a.t - b.t);
    this.tResult = strokes.length ? strokes[strokes.length - 1].t + 0.8 : p.start;
    this.caps = strokes.map((st, j) => {
      const a = Math.max(p.start, st.t - 0.25);
      const b = j + 1 < strokes.length ? strokes[j + 1].t - 0.3 : a + 1.5;
      return { a, b: Math.max(a + 0.4, b), text: caption(st.text) };
    });
    if (this.caps.length) this.caps[this.caps.length - 1].b = Math.min(this.caps[this.caps.length - 1].b, this.tResult - 0.05);
    this.hud = {};
    $("#points").value = k;
    $("#label").textContent = p.label;
    $("#label").classList.remove("hidden");
    planner.want([k, k + 1, k + 2, k - 1]);
    const b = planner.get(k);
    if (b) this.show(b);
    else busy("Готовлю движения…", this.shownOnce);
    this.drawHud();
  },

  show(b) {
    view.setBakes(b.bakes);
    for (const pl of view.players) pl.anchor.visible = true;
    this.ready = true;
    this.shownOnce = true;
    busy(null);
    view.update(this.t, 0);
    view.dirty = true;
  },

  setPlaying(on) {
    this.playing = on;
    $("#play").textContent = on ? "⏸" : "▶";
  },

  toggle() {
    if (!this.replay) return;
    const p = this.replay.points[this.k];
    if (!this.playing && this.t >= p.end + HOLD - 1e-6) {
      // at the end: play the next point, or this one again at the end of the match
      if (this.k + 1 < this.replay.points.length) return this.goTo(this.k + 1, true);
      this.t = p.start;
    }
    this.setPlaying(!this.playing);
  },

  /** Advance by dt seconds of real time; true when the picture changed. */
  tick(dt) {
    if (!this.replay || !this.ready) return false;
    const p = this.replay.points[this.k];
    if (this.playing && !this.scrub) {
      this.t += dt * this.speed;
      if (this.t >= p.end + HOLD) {
        if ($("#auto").checked && this.k + 1 < this.replay.points.length) {
          this.goTo(this.k + 1, true);
          return true;
        }
        this.t = p.end + HOLD;
        this.setPlaying(false);
      }
      return true;
    }
    return false;
  },

  /** The score box, the caption and the result as they are at the current time. */
  drawHud() {
    if (!this.replay) return;
    const p = this.replay.points[this.k];
    const t = this.t;
    const after = t >= this.tResult;
    const H = this.hud;
    const key = `${this.k}:${after}`;
    if (H.score !== key) {
      H.score = key;
      for (const i of [0, 1]) {
        const row = $(`#score .row[data-i="${i}"]`);
        row.classList.toggle("serving", p.server === i);
        const won = after && p.winner === i;
        let pts = p.score[i] + (won ? 1 : 0);
        let games = p.games[i];
        const other = p.score[1 - i];
        if (won && pts >= 11 && pts - other >= 2) games += 1;
        $(".games", row).textContent = games;
        const el = $(".points", row);
        el.textContent = pts;
        el.classList.toggle("flash", won);
      }
    }
    const cap = this.caps.findIndex((c) => t >= c.a && t < c.b);
    if (H.cap !== cap) {
      H.cap = cap;
      const box = $("#caption");
      if (cap < 0) box.classList.add("hidden");
      else {
        $(".head", box).textContent = this.caps[cap].text[0];
        $(".ball", box).textContent = this.caps[cap].text[1];
        box.classList.remove("hidden");
      }
    }
    if (H.result !== after) {
      H.result = after;
      const box = $("#result");
      if (!after) box.classList.add("hidden");
      else {
        const last = this.k === this.replay.points.length - 1;
        const names = this.replay.players.map((x) => x.name);
        const m = this.match;
        box.replaceChildren(
          ...[
            h("div", {}, p.result),
            last && m ? h("div", { class: "match" }, `Матч: ${names[m.winner]} побеждает ${m.score[m.winner]}:${m.score[1 - m.winner]}`) : null,
          ].filter(Boolean),
        );
        box.classList.remove("hidden");
      }
    }
    const span = p.end + HOLD - p.start;
    if (!this.scrub) $("#time").value = Math.round((1000 * (t - p.start)) / span);
    $("#clock").textContent = `${num(clamp(t - p.start, 0, p.end - p.start), 1)} / ${num(p.end - p.start, 1)} с`;
  },
};

function busy(text, quiet = false) {
  const b = $("#busy");
  if (!text) return b.classList.add("hidden");
  $(".text", b).textContent = text;
  b.classList.toggle("quiet", quiet);
  b.classList.remove("hidden");
}

// ================================================================================ the page
const view = new View($("#view"));
const planner = new Planner(Math.max(1, Math.min(3, (navigator.hardwareConcurrency || 4) - 2)));
planner.onReady = (k) => {
  if (k === player.k && !player.ready) player.show(planner.get(k));
};
planner.onFailed = (k, err) => {
  if (k === player.k) busy(`Не получилось поставить движения: ${err.split("\n")[0]}`);
};

function wire() {
  $("#playMatch").addEventListener("click", playMatch);
  $("#runSeries").addEventListener("click", runSeries);
  $("#stopSeries").addEventListener("click", async () => {
    if (S.job != null) await api(`/api/jobs/${S.job}/stop`, {}).catch(() => {});
  });
  $("#dice").addEventListener("click", () => ($("#seed").value = Math.floor(Math.random() * 1e6)));
  $("#play").addEventListener("click", () => player.toggle());
  // the caption stays over the bar, however many lines the bar takes
  new ResizeObserver(() => $("#stage").style.setProperty("--bar-h", `${$("#bar").offsetHeight}px`)).observe($("#bar"));
  // the point before or after: playing if this one was playing or is over, else paused at its start
  const step = (d) => {
    if (!player.replay) return;
    player.goTo(player.k + d, player.playing || player.t >= player.replay.points[player.k].end);
  };
  $("#prev").addEventListener("click", () => step(-1));
  $("#next").addEventListener("click", () => step(1));
  $("#points").addEventListener("change", (e) => player.goTo(+e.target.value, true));
  $("#speed").addEventListener("change", (e) => (player.speed = +e.target.value));
  $("#camera").addEventListener("change", (e) => {
    view.setCamera(e.target.value);
    view.dirty = true;
  });
  $("#quality").addEventListener("change", (e) => view.setQuality(e.target.value));
  $("#togglePanel").addEventListener("click", () => document.body.classList.toggle("nopanel"));
  // the stroke's popover stays where it was opened: it closes when the page or the panel scrolls
  document.addEventListener("scroll", () => $("#pop").classList.add("hidden"), { capture: true, passive: true });
  const time = $("#time");
  time.addEventListener("pointerdown", () => (player.scrub = true));
  addEventListener("pointerup", () => (player.scrub = false));
  time.addEventListener("input", () => {
    if (!player.replay) return;
    const p = player.replay.points[player.k];
    player.t = p.start + ((p.end + HOLD - p.start) * +time.value) / 1000;
    view.dirty = true;
  });
  view.controls.addEventListener("change", () => (view.dirty = true));
  // the stroke popover closes on a click elsewhere or Esc
  document.addEventListener("click", (e) => {
    const pop = $("#pop");
    if (!pop.classList.contains("hidden") && !pop.contains(e.target)) pop.classList.add("hidden");
  });
  $("#sound").addEventListener("click", () => {
    sound.toggle();
    showSound();
  });
  showSound();
  // the audio may start only from a click or a key
  addEventListener("pointerdown", () => sound.unlock(), { capture: true });
  addEventListener("keydown", () => sound.unlock(), { capture: true });
  addEventListener("keyup", (e) => {
    walking.delete(e.code);
    walkFast = e.shiftKey;
  });
  addEventListener("blur", () => walking.clear());
  addEventListener("keydown", (e) => {
    const tag = e.target.tagName;
    if (e.key === "Escape") return $("#pop").classList.add("hidden");
    if ((tag === "INPUT" && e.target.type !== "range") || tag === "SELECT" || tag === "TEXTAREA" || e.metaKey || e.ctrlKey) return;
    walkFast = e.shiftKey;
    // the free camera walks on W A S D (by the keys' places: any keyboard layout)
    if (WALK.has(e.code) && view.camName === "free") {
      e.preventDefault();
      walking.add(e.code);
      return;
    }
    if (e.code === "KeyM") {
      sound.toggle();
      return showSound();
    }
    // by the keys' places as well as their letters, so that they work in any keyboard layout
    const key = { "[": "BracketLeft", "]": "BracketRight", " ": "Space" }[e.key] ?? e.key;
    const is = (code) => e.code === code || key === code;
    const cam = /^(?:Digit|Numpad)([1-8])$/.exec(e.code) ?? /^([1-8])$/.exec(e.key);
    if (is("Space")) {
      e.preventDefault();
      player.toggle();
    } else if (is("ArrowLeft")) step(-1);
    else if (is("ArrowRight")) step(1);
    else if (is("BracketLeft") || is("BracketRight")) {
      const j = SPEEDS.indexOf(player.speed) + (is("BracketRight") ? 1 : -1);
      player.speed = SPEEDS[Math.max(0, Math.min(SPEEDS.length - 1, j))];
      $("#speed").value = String(player.speed);
    } else if (cam) {
      const sel = $("#camera");
      sel.selectedIndex = +cam[1] - 1;
      sel.dispatchEvent(new Event("change"));
    }
  });
}

const sound = new Sound();
function showSound() {
  const b = $("#sound");
  b.textContent = sound.on ? "🔊" : "🔇";
  b.classList.toggle("off", !sound.on);
}
/** Where the camera hears from: its place, where it looks and its up. */
function ears() {
  const c = view.camera;
  c.updateMatrixWorld();
  const e = c.matrixWorld.elements;
  return { pos: [e[12], e[13], e[14]], fwd: [-e[8], -e[9], -e[10]], up: [e[4], e[5], e[6]] };
}
const WALK = new Set(["KeyW", "KeyA", "KeyS", "KeyD", "KeyQ", "KeyE"]);
const walking = new Set();
let walkFast = false;

let last = performance.now(),
  frameAvg = 1 / 60,
  fpsShown = 0;
function frame(now) {
  requestAnimationFrame(frame);
  const dt = Math.min(0.1, (now - last) / 1000);
  last = now;
  let dirty = player.tick(dt) || view.dirty;
  if (view.camName === "free" && walking.size && view.walk(walking, dt, walkFast)) dirty = true;
  if (view.camName === "free" && view.controls.update()) dirty = true;
  if (player.ready && player.playing && !player.scrub) sound.play(player.t, player.speed, ears());
  else sound.hold(player.t);
  if (dirty) {
    if (player.ready) view.update(player.t, player.playing ? player.speed / 120 : 0);
    player.drawHud();
    view.render();
    frameAvg += (dt - frameAvg) * 0.05;
    if (now - fpsShown > 500) {
      fpsShown = now;
      $("#fps").textContent = player.playing ? `${num(1 / frameAvg)} к/с` : "";
    }
  }
}

/** The player types: from `ttsim serve` when the page came from it (its API answers with JSON,
 *  where a static host answers with a page of its own or nothing), else from the simulator in
 *  the browser, which answers every call from then on. */
async function playerTypes() {
  try {
    const r = await fetch("/api/players");
    if (r.ok && (r.headers.get("content-type") ?? "").includes("json")) return await r.json();
  } catch {
    // no server
  }
  local = new Local();
  return local.call("/api/players").catch((e) => {
    throw new Error(`симулятор не загрузился (${e.message}); его собирает viewer/build_web.sh, а без него страницу нужно открывать через «ttsim serve»`);
  });
}

async function main() {
  try {
    const [types] = await Promise.all([playerTypes(), view.load((s) => busy(s))]);
    S.types = types.players;
    S.kinds = types.kinds;
    for (const pl of view.players) pl.anchor.visible = false;
    S.players = [fromType(typeOf("forehand") ? "forehand" : S.types[0].id), fromType(typeOf("chopper") ? "chopper" : S.types[1 % S.types.length].id)];
    renderCard(0);
    renderCard(1);
    wire();
    $("#seed").value = Math.floor(Math.random() * 1e6);
    view.dirty = true;
    requestAnimationFrame(frame);
    busy("Играю первый матч…");
    await playMatch();
  } catch (e) {
    console.error(e);
    busy(`Не получилось открыть симулятор: ${e.message}`);
  }
}

// for the browser's console: the scene, the playback, the planner and the sounds
window.ttsim = { view, player, planner, S, sound };

main();
