// A worker of the page without a server (local.js): an instance of ttsim's WebAssembly module
// (wasmsim.js) answering the page's calls one after another.
import { Sim } from "./wasmsim.js";

let sim = null;

onmessage = ({ data: { id, op, args } }) => {
  try {
    if (op === "init") {
      sim = new Sim(args[0]);
      postMessage({ id, ok: true });
      return;
    }
    const out = sim[op](...args);
    if (out instanceof Uint8Array) postMessage({ id, ok: true, out }, [out.buffer]);
    else postMessage({ id, ok: true, out });
  } catch (e) {
    postMessage({ id, ok: false, error: e.message });
  }
};
