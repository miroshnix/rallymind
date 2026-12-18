// ttsim compiled to WebAssembly (src/web.rs): an instance of the module, its calls as methods.
// The page runs it in workers (simworker.js, local.js); viewer/check_web.mjs runs it in node.
const enc = new TextEncoder();
const dec = new TextDecoder();

export class Sim {
  /** @param {WebAssembly.Module} module */
  constructor(module) {
    this.module = module;
    this.fresh();
  }

  // a new instance: after a trap (a panic in Rust) the old one may be left half way
  fresh() {
    this.x = new WebAssembly.Instance(this.module, {}).exports;
  }

  // `bytes` into memory from tt_alloc, for a call that takes them back
  give(bytes) {
    const p = this.x.tt_alloc(bytes.length) >>> 0;
    new Uint8Array(this.x.memory.buffer, p, bytes.length).set(bytes);
    return [p, bytes.length];
  }

  // runs a call; its answer as bytes, or its error thrown
  call(f) {
    let code;
    try {
      code = f();
    } catch (e) {
      this.fresh();
      throw new Error(`симулятор упал: ${e.message}`);
    }
    const p = this.x.tt_out_ptr() >>> 0;
    const out = new Uint8Array(this.x.memory.buffer, p, this.x.tt_out_len() >>> 0).slice();
    if (code !== 0) throw new Error(dec.decode(out));
    return out;
  }

  text(f) {
    return dec.decode(this.call(f));
  }

  /** The answers of `ttsim serve`'s API, as JSON text: GET /api/players. */
  players() {
    return this.text(() => this.x.tt_players());
  }

  /** POST /api/match, the request's body as text. */
  match(body) {
    return this.text(() => this.x.tt_match(...this.give(enc.encode(body))));
  }

  /** POST /api/series: this instance's share starts with nothing played; `{"total": n}`. */
  series(body) {
    return this.text(() => this.x.tt_series(...this.give(enc.encode(body))));
  }

  /** Plays matches from..to of the series. */
  play(from, to) {
    this.call(() => this.x.tt_series_play(from, to));
  }

  /** The totals of the matches this instance played, as bytes. */
  totals() {
    return this.call(() => this.x.tt_series_totals());
  }

  /** The report, `{"report", "text"}`, from every instance's totals one after another. */
  report(parts, threads, seconds) {
    return this.text(() => this.x.tt_series_report(...this.give(parts), threads, seconds));
  }
}
