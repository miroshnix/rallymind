#!/bin/bash
# The whole mocap sequence for approval: Fan's serve as the video has it, the ready stance and the
# third ball, from four cameras, in real time and 4x slower, into renders/preview/mocap/mocap_preview.mp4.
# Blender renders each camera in its own process (scripts/mocap_serve.py final, Workbench), then
# ffmpeg puts the four together with the ball's sounds (scripts/mocap/soundtrack.py, from the
# simulator's recordings) and joins the two speeds.
#   scripts/mocap_preview.sh [--no-render]
set -e
cd "$(dirname "$0")/.."
B=/Applications/Blender.app/Contents/MacOS/Blender
F=/System/Library/Fonts/Supplemental/Arial.ttf
P=renders/preview/mocap
render=1
[ "$1" = "--no-render" ] && render=0
cams=(side back front top)
names=("Спереди-справа" "Сзади" "Со стороны соперника" "Сверху")
if [ $render = 1 ]; then
  pids=()
  for c in "${cams[@]}"; do
    SERVE_TAG=_$c "$B" -b ~/Documents/TableTennisTopspin/TableTennisTopspin.blend --python-exit-code 1 \
      --python scripts/mocap_serve.py -- final rt,slow $c > $P/final_$c.log 2>&1 &
    pids+=($!)
  done
  for i in "${!pids[@]}"; do
    wait ${pids[$i]} || { echo "Blender failed for ${cams[$i]}: see $P/final_${cams[$i]}.log"; exit 1; }
  done
fi
label() {  # text x y size
  printf "drawtext=fontfile='%s':text='%s':x=%s:y=%s:fontsize=%s:fontcolor=white:box=1:boxcolor=black@0.55:boxborderw=8" "$F" "$1" "$2" "$3" "$4"
}
read T0 T1 < <(python3 -I -c "import json,sys; e=json.load(open(sys.argv[1])); print(e['t0'], e['t1'])" $P/events.json)
for part in rt slow; do
  if [ $part = rt ]; then title="Реальное время"; slow=1; else title="В 4 раза медленнее"; slow=4; fi
  dur=$(python3 -c "print(($T1 - $T0) * $slow + 0.5)")
  /Applications/Blender.app/Contents/Resources/5.3/python/bin/python3.13 -I scripts/mocap/soundtrack.py $P/events.json \
    $P/sound_$part.wav "$T0" $slow "$dur" > /dev/null
  in=(); fl=""
  for i in 0 1 2 3; do
    in+=(-framerate 60 -start_number 1 -i "$P/${part}_${cams[$i]}/f_%04d.png")
    fl+="[$i:v]$(label "${names[$i]}" 12 12 22)[v$i];"
  done
  ffmpeg -v error -y "${in[@]}" -i $P/sound_$part.wav -filter_complex \
    "${fl}[v0][v1][v2][v3]xstack=inputs=4:layout=0_0|w0_0|0_h0|w0_h0,$(label "$title" '(w-text_w)/2' 'h-52' 30),format=yuv420p[v]" \
    -map "[v]" -map 4:a -c:v libx264 -crf 18 -preset medium -c:a aac -b:a 160k -shortest "$P/mocap_$part.mp4"
done
printf "file '%s'\nfile '%s'\n" "$PWD/$P/mocap_rt.mp4" "$PWD/$P/mocap_slow.mp4" > "$P/list.txt"
ffmpeg -v error -y -f concat -safe 0 -i "$P/list.txt" -c copy "$P/mocap_preview.mp4"
echo "wrote $P/mocap_preview.mp4"
