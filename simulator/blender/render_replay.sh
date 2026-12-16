#!/bin/zsh
# Renders points of a ttsim replay in Blender and makes videos of them:
#
#   blender/render_replay.sh REPLAY.json OUT_DIR [replay_bl.py options: --points 1,3 --res 1280x720 ...]
#
# OUT_DIR/pNN.mp4 is each point, OUT_DIR/reel.mp4 all of them. The scene, the player and the
# racket are those of ~/Documents/TableTennisTopspin, which is only read (TOPSPIN overrides the
# path of its .blend, BLENDER that of Blender).
set -e
here=${0:A:h}
blender=${BLENDER:-/Applications/Blender.app/Contents/MacOS/Blender}
project=${TOPSPIN:-$HOME/Documents/TableTennisTopspin/TableTennisTopspin.blend}
if (( $# < 2 )); then
  print -u2 "usage: $0 REPLAY.json OUT_DIR [--points 1,3-4] [--res 1280x720] [--samples 24]"
  exit 2
fi
"$blender" -b "$project" --python-exit-code 1 --python "$here/replay_bl.py" -- "$@"
python3 "$here/encode.py" "$2"
