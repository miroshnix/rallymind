#!/bin/bash
# Builds the simulator for the page without a server: ttsim compiled to WebAssembly
# (src/web.rs) into viewer/app/wasm/ttsim.wasm, which the page runs in workers (js/local.js)
# when `ttsim serve` is not there. Then viewer/app is the whole site, for any static host as it is.
# Needs Rust's wasm32-unknown-unknown target, from rustup (Homebrew's Rust has none):
#   rustup target add wasm32-unknown-unknown
set -euo pipefail
cd "$(dirname "$0")/.."

# rustup's stable toolchain, its rustc as well: a cargo started some other way may find another
if command -v rustup >/dev/null; then
  RU=rustup
elif [ -x /opt/homebrew/opt/rustup/bin/rustup ]; then
  RU=/opt/homebrew/opt/rustup/bin/rustup
else
  echo "нет rustup: нужен Rust с целью wasm32-unknown-unknown" >&2
  exit 1
fi
export RUSTC="$("$RU" which --toolchain stable rustc)"
CARGO="$("$RU" which --toolchain stable cargo)"

"$CARGO" rustc --lib --release --target wasm32-unknown-unknown --crate-type cdylib
mkdir -p viewer/app/wasm
cp target/wasm32-unknown-unknown/release/ttsim.wasm viewer/app/wasm/ttsim.wasm
echo "viewer/app/wasm/ttsim.wasm: $(wc -c < viewer/app/wasm/ttsim.wasm | tr -d ' ') байт"
