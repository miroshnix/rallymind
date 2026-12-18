// The page without a server, as on a static host: the calls of `ttsim serve`'s API (src/serve.rs)
// answered in the browser by ttsim compiled to WebAssembly (src/web.rs, built into
// wasm/ttsim.wasm by viewer/build_web.sh), in workers (simworker.js). A match plays in a worker
// of its own. A series is handed out match by match to the others, one per core but one, as
// `ttsim serve` hands it to its threads, and the totals of all add up to its report.

/** A worker with an instance of the module; `ask` runs one of its calls (wasmsim.js). */
class SimWorker {
  constructor(module) {
    this.w = new Worker(new URL("./simworker.js", import.meta.url), { type: "module" });
    this.n = 0;
    this.waiting = new Map();
    this.w.onmessage = ({ data }) => {
      const p = this.waiting.get(data.id);
      this.waiting.delete(data.id);
      if (data.ok) p.ok(data.out);
      else p.no(new Error(data.error));
    };
    this.w.onerror = (e) => {
      for (const p of this.waiting.values()) p.no(new Error(e.message || "воркер не запустился"));
      this.waiting.clear();
    };
    this.ready = this.ask("init", module);
  }

  ask(op, ...args) {
    const id = ++this.n;
    return new Promise((ok, no) => {
      this.waiting.set(id, { ok, no });
      this.w.postMessage({ id, op, args });
    });
  }
}

const started = (module) => {
  const w = new SimWorker(module);
  return w.ready.then(() => w);
};

export class Local {
  constructor(url = new URL("../wasm/ttsim.wasm", import.meta.url)) {
    this.module = fetch(url)
      .then((r) => {
        if (!r.ok) throw new Error(`нет wasm/ttsim.wasm (${r.status})`);
        return r.arrayBuffer();
      })
      .then((b) => WebAssembly.compile(b));
    this.solo = null; // the match worker
    this.pool = null; // the series workers
    this.jobs = [];
    this.last = Promise.resolve(); // the series played last, until its report is out
    this.threads = Math.max(1, Math.min(16, (navigator.hardwareConcurrency || 4) - 1));
  }

  /** What `ttsim serve` answers to `path` with `body` (POST when there is one). */
  async call(path, body) {
    const text = body === undefined ? "" : JSON.stringify(body);
    path = path.split("?")[0];
    if (path === "/api/players") return JSON.parse(await (await this.matchWorker()).ask("players"));
    if (path === "/api/match") return JSON.parse(await (await this.matchWorker()).ask("match", text));
    if (path === "/api/series") return this.startSeries(text);
    const m = path.match(/^\/api\/jobs\/(\d+)(\/stop)?$/);
    if (m) {
      const job = this.jobs[+m[1]];
      if (!job) throw new Error("нет такой серии");
      if (m[2]) {
        job.stop = true;
        return { ok: true };
      }
      const seconds = ((job.ended ?? performance.now()) - job.started) / 1000;
      return { done: job.done, total: job.total, seconds, finished: job.result != null, stopped: job.stop, result: job.result };
    }
    throw new Error("нет такого вызова");
  }

  matchWorker() {
    return (this.solo ??= this.module.then(started));
  }

  seriesWorkers() {
    return (this.pool ??= this.module.then((m) => Promise.all(Array.from({ length: this.threads }, () => started(m)))));
  }

  async startSeries(text) {
    const pool = await this.seriesWorkers();
    await this.last;
    // every worker checks the request and starts its share
    const [{ total }] = await Promise.all(pool.map((w) => w.ask("series", text).then(JSON.parse)));
    const job = { total, done: 0, stop: false, started: performance.now(), ended: null, result: null };
    const id = this.jobs.push(job) - 1;
    this.last = this.play(job, pool).catch((e) => {
      job.result = { report: null, text: `Серия не доиграна: ${e.message}` };
      job.ended = performance.now();
    });
    return { job: id, total };
  }

  async play(job, pool) {
    let next = 0;
    // on a failure the other workers stop too, and the series ends once all of them have
    const ran = await Promise.allSettled(
      pool.map(async (w) => {
        try {
          while (!job.stop && next < job.total) {
            const i = next++;
            await w.ask("play", i, i + 1);
            job.done++;
          }
        } catch (e) {
          job.stop = true;
          throw e;
        }
      }),
    );
    const failed = ran.find((r) => r.status === "rejected");
    if (failed) throw failed.reason;
    const seconds = (performance.now() - job.started) / 1000;
    const parts = await Promise.all(pool.map((w) => w.ask("totals")));
    const all = new Uint8Array(parts.reduce((n, p) => n + p.length, 0));
    parts.reduce((at, p) => (all.set(p, at), at + p.length), 0);
    job.result = JSON.parse(await pool[0].ask("report", all, pool.length, seconds));
    job.ended = performance.now();
  }
}
