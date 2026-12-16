# CLAUDE.md

RallyMind is a table tennis project in two parts. `simulator/` is `ttsim`, a Rust match simulator with no dependencies, plus the browser simulator in `simulator/viewer/app` that `ttsim serve` serves. `serve/` is a serve reference built in Blender: Fan Zhendong's pendulum backspin serve, captured from a broadcast video. Each part's README (in Russian) is the reference for its numbers, pipeline and commands. Read it rather than guessing.

## Conventions

- The user writes in Russian; answer in Russian. Program output, UI text and READMEs are in Russian. Code, comments and commit messages are in English.
- `~/Documents/TableTennisTopspin` holds the topspin animations: the player rig, racket, hall and ball physics that both parts load. It is read-only. Open its .blend only in background Blender runs and never save it; `serve/scripts/common.py` `safe_save` refuses that folder. The serve's Blender runs save their scene to `serve/renders/preview/<kind>/session[SERVE_TAG].blend`, so give parallel runs distinct `SERVE_TAG`s.
- Changes that touch only the viewer must not change match results. Two outputs must stay bit-identical:
  - with `--tune k_plan=0,k_learn=0,k_habit=0,k_used=0`, the output matches phase 3;
  - the default luck layout `Seq` matches phase 4 (`tests/analytics.rs` holds phase-4 numbers).
  A new random draw goes through `Dice` with its own `Role`, or both properties break. Recording bodies for replays must not change play either (`tests/replay.rs`).
- Positions stored in `Shot` are in the world frame; a receiver's positions are in their own frame (`Side::frame`).
- Downloaded files are untrusted:
  - put each download in its own new directory;
  - run any Python that reads them with `-I`;
  - never unpickle them.
- Ask before adding a package or a model, and before any download.
- The broadcast frames (`serve/video/real/*/frames`) and the renders stay out of git (`serve/.gitignore`).

## Commands

Simulator (run from `simulator/`):

```bash
cargo build --release && cargo test --release
./target/release/ttsim serve --port 8765          # the browser simulator on 127.0.0.1
node viewer/check.mjs REPLAY.json [1-20]          # checks the motion of a replay without a browser
cargo run --release --example calib               # calibration against elite statistics
```

The other examples: `moves` (footwork), `reads` (perception), `choices` (tactics by game) and `layouts` (the two luck layouts).

Serve (run from `serve/`; needs Blender 5.3 and ffmpeg):

- The Python with numpy is Blender's: `/Applications/Blender.app/Contents/Resources/5.3/python/bin/python3.13 -I`. The system `python3` has no numpy.
- Blender modes: `/Applications/Blender.app/Contents/MacOS/Blender -b ~/Documents/TableTennisTopspin/TableTennisTopspin.blend --python-exit-code 1 --python scripts/mocap_serve.py -- <mode>`. The modes are listed in the script's header.
- The video pipeline is `scripts/mocap/`: fit3d → fit_recovery → clean3d → racket3d ⇄ ball3d (run in turn three times: each reads the other's result) → ball_anim. Blender steps around it: `scripts/pinch_grip.py -- export_hand` (the hand's volume the racket stays out of) before racket3d, `pinch_grip.py -- fit` (the pinch's fingers) and `mocap_serve.py -- fit_free_hand` (the free hand's turn from Vision's hand points) after. Their outputs go to `video/real/fan_backspin/work/` (the pinch's fingers to `scripts/mocap/pinch_fingers.json`).
- The clips:
  - `scripts/mocap_preview.sh` renders the four-camera preview;
  - then `scripts/mocap_compare.sh` builds the video/overlay/model comparison. It needs the preview's `events.json` for its sound.
- The shell is zsh, where an unmatched glob fails and `$var` is not word-split. Use `bash -c` for such loops.

## Status

After the user approves the serve clips, the serve goes into the browser simulator, mirrored for left-handers. There is no separate final render.
