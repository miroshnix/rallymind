// Checks the simulator compiled to WebAssembly (viewer/app/wasm/ttsim.wasm, built by
// viewer/build_web.sh) against `ttsim serve`: the same player types, the same matches and a
// series shared out between instances adding up to the server's report.
// From simulator/, after `cargo build --release` and viewer/build_web.sh:
//   node viewer/check_web.mjs
//
// Nearly always the same to the byte. WebAssembly's sin, exp and the like (Rust's own) may differ
// from the system's in the last bit, and once in a while that shows in a number's last printed
// digit (a body's position, a distance summed in millimetres). Such a number counts as the same;
// any other difference (a string, a count, a score, another shape) does not.
import { spawn } from "node:child_process";
import { readFileSync } from "node:fs";
import { Sim } from "./app/js/wasmsim.js";

const here = new URL(".", import.meta.url);
const module = new WebAssembly.Module(readFileSync(new URL("app/wasm/ttsim.wasm", here)));

const port = 8790 + Math.floor(Math.random() * 100);
const server = spawn(new URL("../target/release/ttsim", here).pathname, ["serve", "--port", String(port)], {
  cwd: new URL("..", here).pathname,
  stdio: ["ignore", "pipe", "inherit"],
});
await new Promise((ok, no) => {
  server.stdout.once("data", ok);
  server.once("exit", (c) => no(new Error(`ttsim serve вышел с кодом ${c}`)));
});
const ask = async (path, body) => (await fetch(`http://127.0.0.1:${port}${path}`, body ? { method: "POST", body } : undefined)).text();

const decimals = (x) => (String(x).split(/[.,]/)[1] ?? "").length;
/** Whether two numbers are the same but for the last printed digit (integers: exactly). */
function near(a, b) {
  const d = Math.max(decimals(a), decimals(b));
  if (d === 0) return a === b;
  return Math.abs(a - b) <= 1.01 * 10 ** -d + 1e-7 * Math.max(Math.abs(a), Math.abs(b));
}

const NUMBER = /-?\d+(?:[.,]\d+)?/g;
/** The differences of two answers but for numbers `near` each other: [where, wasm, server]. */
function differences(w, s, at, out, off) {
  if (typeof w === "number" && typeof s === "number") {
    if (w !== s) (near(w, s) ? off : out).push([at, w, s]);
  } else if (typeof w === "string" && typeof s === "string") {
    if (w === s) return;
    const wn = w.match(NUMBER) ?? [],
      sn = s.match(NUMBER) ?? [];
    const toNum = (t) => Number(t.replace(",", "."));
    const ok = w.split(NUMBER).join("|") === s.split(NUMBER).join("|") && wn.length === sn.length;
    if (ok && wn.every((t, i) => near(toNum(t), toNum(sn[i])) || t === sn[i])) off.push([at, w, s]);
    else out.push([at, w, s]);
  } else if (w && s && typeof w === "object" && typeof s === "object" && Array.isArray(w) === Array.isArray(s)) {
    for (const k of new Set([...Object.keys(w), ...Object.keys(s)])) differences(w[k], s[k], `${at}.${k}`, out, off);
  } else if (w !== s) out.push([at, w, s]);
}

let bad = 0;
function same(what, web, srv) {
  if (web === srv) {
    console.log(`${what}: совпадает (${srv.length} байт)`);
    return;
  }
  const out = [],
    off = [];
  differences(JSON.parse(web), JSON.parse(srv), "", out, off);
  const show = ([at, w, s]) => `${at || "ответ"}: wasm ${JSON.stringify(w).slice(0, 200)}, сервер ${JSON.stringify(s).slice(0, 200)}`;
  if (out.length === 0) {
    console.log(`${what}: совпадает, кроме последнего знака ${off.length} ${off.length === 1 ? "числа" : "чисел"} (${show(off[0])})`);
    return;
  }
  bad++;
  console.log(`${what}: РАСХОДИТСЯ в ${out.length} местах, первое — ${show(out[0])}`);
}

try {
  const sim = new Sim(module);
  same("типажи игроков", sim.players(), await ask("/api/players"));

  const matches = [
    { a: { id: "forehand" }, b: { id: "chopper" }, seed: 1, best_of: 5 },
    { a: { id: "allround", left: true }, b: { id: "amateur", set: { reaction: 0.2, "precision.loop.fh": 0.6 } }, seed: 77, best_of: 3 },
    { a: { id: "chopper", left: true }, b: { id: "forehand", left: true }, seed: 4242, best_of: 7, match: 3 },
  ];
  for (const [k, m] of matches.entries()) {
    const body = JSON.stringify(m);
    same(`матч ${k + 1}`, sim.match(body), await ask("/api/match", body));
  }

  // a series: three instances, the matches handed out in no order
  const body = JSON.stringify({ a: { id: "forehand" }, b: { id: "allround" }, matches: 30, seed: 9, best_of: 3 });
  const { job } = JSON.parse(await ask("/api/series", body));
  let st;
  while (!(st = JSON.parse(await ask(`/api/jobs/${job}`))).finished) await new Promise((r) => setTimeout(r, 100));
  const workers = [new Sim(module), new Sim(module), new Sim(module)];
  for (const w of workers) w.series(body);
  const order = [...Array(30).keys()].sort((x, y) => ((x * 7919) % 31) - ((y * 7919) % 31));
  order.forEach((i, k) => workers[k % 3].play(i, i + 1));
  const parts = workers.map((w) => w.totals());
  const all = new Uint8Array(parts.reduce((n, p) => n + p.length, 0));
  parts.reduce((at, p) => (all.set(p, at), at + p.length), 0);
  // with the server's threads and seconds the report can be the same; both as the page reads them
  const R = st.result.report;
  const web = workers[1].report(all, R.threads, R.seconds);
  same("серия из 30 матчей", JSON.stringify(JSON.parse(web)), JSON.stringify(st.result));
} finally {
  server.kill();
}
process.exit(bad ? 1 : 0);
