#!/bin/bash
# The mocap serve beside the video it came from: every video frame, then the render from the video's
# own camera laid over it, then the render alone, at the clip's own pace (about 4x slower than life),
# into renders/preview/mocap/compare.mp4. Run after
#   Blender -b ~/Documents/TableTennisTopspin/TableTennisTopspin.blend --python-exit-code 1 \
#       --python scripts/mocap_serve.py -- compare
#   scripts/mocap_compare.sh
set -e
cd "$(dirname "$0")/.."
F=/System/Library/Fonts/Supplemental/Arial.ttf
V=video/real/fan_backspin/frames
R=renders/preview/mocap/compare
O=renders/preview/mocap/compare.mp4
read KC DT < <(python3 -I -c "import json,sys; b=json.load(open(sys.argv[1])); print(b['contact_frame'], b['dt'])" \
  video/real/fan_backspin/work/ball_anim.json)
label() {  # text x y size
  printf "drawtext=fontfile='%s':text='%s':x=%s:y=%s:fontsize=%s:fontcolor=white:box=1:boxcolor=black@0.55:boxborderw=8" "$F" "$1" "$2" "$3" "$4"
}
clock="кадр %{frame_num}   %{eif\\:(n-$KC)*$DT*1000\\:d} мс от удара"
ffmpeg -v error -y -framerate 29.97 -start_number 0 -i "$V/frame_%03d.jpg" -framerate 29.97 -start_number 1 -i "$R/f_%04d.png" \
  -filter_complex "[0:v]scale=540:960,setsar=1,split=2[a][b];[1:v]format=rgba,split=2[r1][r2];\
[r1]colorchannelmixer=aa=0.6[r1a];[b][r1a]overlay=format=auto[ov];\
color=c=0x3a3d44:s=540x960:r=29.97[bg];[bg][r2]overlay=shortest=1:format=auto[rc];\
[a]$(label 'Видео' 16 16 28),$(label "$clock" 16 910 24)[a1];[ov]$(label 'Наложение' 16 16 28)[o1];\
[rc]$(label 'Модель' 16 16 28)[c1];[a1][o1][c1]hstack=3,format=yuv420p" \
  -c:v libx264 -crf 18 -preset medium "$O"
# the serve's sounds at the clip's pace, once mocap_serve.py final has written the events
E=renders/preview/mocap/events.json
if [ -f "$E" ]; then
  read T0 SLOW DUR TV < <(python3 -I -c "import json,sys; e=json.load(open(sys.argv[1])); kc,dt=float(sys.argv[2]),float(sys.argv[3]); \
print(-kc*dt, 1/(dt*29.97), 217/29.97, e['t_video_end'])" "$E" "$KC" "$DT")
  /Applications/Blender.app/Contents/Resources/5.3/python/bin/python3.13 -I scripts/mocap/soundtrack.py "$E" \
    renders/preview/mocap/sound_compare.wav "$T0" "$SLOW" "$DUR" "$TV" > /dev/null
  ffmpeg -v error -y -i "$O" -i renders/preview/mocap/sound_compare.wav -map 0:v -map 1:a -c:v copy -c:a aac -b:a 160k \
    -shortest "${O%.mp4}_sound.mp4" && mv "${O%.mp4}_sound.mp4" "$O"
fi
echo "wrote $O"
