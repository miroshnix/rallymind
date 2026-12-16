#!/bin/bash
# Schematic preview for approval. For each serve (all three, or the ones named) Blender solves and
# bakes it and renders the contact sheets and the four-camera frames (Workbench) into
# renders/preview/<kind>/, the three serves side by side; then the sheets get their labels and the
# frames become clips, and the clips of every serve are joined into renders/preview/Serve_preview.mp4
# (right-hander and left-hander, real time and 4x slower).
#   scripts/preview.sh [--no-render] [pendulum|reverse|backspin ...]
set -e
cd "$(dirname "$0")/.."
B=/Applications/Blender.app/Contents/MacOS/Blender
F=/System/Library/Fonts/Supplemental/Arial.ttf
FB="/System/Library/Fonts/Supplemental/Arial Bold.ttf"
render=1
if [ "$1" = "--no-render" ]; then render=0; shift; fi
kinds=("$@")
[ ${#kinds[@]} -eq 0 ] && kinds=(pendulum reverse backspin)

title_of() {
  case $1 in
    pendulum) echo "обычный маятник" ;;
    reverse) echo "обратный маятник" ;;
    backspin) echo "подача с нижним вращением" ;;
    *) echo "unknown serve: $1" >&2; exit 1 ;;
  esac
}
poses_of() {   # the names of the key poses, in the order of the serve's POSES in serve.py
  case $1 in
    pendulum) printf '%s\n' "Стойка, мяч на ладони" "Подброс" "Ракетка у бедра" "Длинная рука" "Заход сбоку" "Удар" "Проводка" "Снова готов" ;;
    reverse) printf '%s\n' "Стойка, мяч на ладони" "Подброс" "Ракетка вверх" "Высокий локоть" "Ракетка перед лицом" "Удар" "Проводка" "Снова готов" ;;
    backspin) printf '%s\n' "Стойка, мяч на ладони" "Подброс" "Ракетка у бедра" "Замах назад-вверх" "Вниз под мяч" "Удар" "Проводка" "Снова готов" ;;
  esac
}
for k in "${kinds[@]}"; do title_of $k > /dev/null; done

# --- Blender: one process per serve, each with its own session file
if [ $render = 1 ]; then
  pids=()
  for k in "${kinds[@]}"; do
    mkdir -p renders/preview/$k
    "$B" -b ~/Documents/TableTennisTopspin/TableTennisTopspin.blend --python-exit-code 1 \
      --python scripts/run.py -- preview $k > renders/preview/$k/blender.log 2>&1 &
    pids+=($!)
  done
  failed=0
  for i in "${!pids[@]}"; do
    wait ${pids[$i]} || { echo "Blender failed for ${kinds[$i]}: see renders/preview/${kinds[$i]}/blender.log"; failed=1; }
  done
  [ $failed = 0 ] || exit 1
fi

label() {  # text x y size
  printf "drawtext=fontfile='%s':text='%s':x=%s:y=%s:fontsize=%s:fontcolor=white:box=1:boxcolor=black@0.55:boxborderw=8" "$F" "$1" "$2" "$3" "$4"
}
views=("Сбоку" "Сзади" "Сверху")
views_rt=(side front back top); names_rt=("Сбоку" "Со стороны соперника" "Сзади" "Сверху")
views_sl=(side close back front); names_sl=("Сбоку" "Крупно" "Сзади" "Со стороны соперника")
list=()
for k in "${kinds[@]}"; do
  P=renders/preview/$k
  title=$(title_of $k)
  poses=()
  while IFS= read -r line; do poses+=("$line"); done < <(poses_of $k)
  echo "== $k ($title)"
  grep -E "^placed|^toss|^contact:|^serve:|^  (bounce|net)|^table|^baked|^sheets|^preview frames" $P/blender.log

  # --- the sheets: a header with the poses, the views down the left side
  for H in R L; do
    if [ $H = R ]; then who="Правша"; corner="из левого угла"; else who="Левша"; corner="из правого угла"; fi
    vf="pad=iw+150:ih+96:150:96:color=0x22252b"
    vf="$vf,drawtext=fontfile='$FB':text='$who — $title $corner (схема для утверждения)':x=20:y=18:fontsize=30:fontcolor=white"
    for i in "${!poses[@]}"; do
      vf="$vf,drawtext=fontfile='$F':text='${poses[$i]}':x=150+$i*404+200-tw/2:y=62:fontsize=21:fontcolor=white"
    done
    for i in "${!views[@]}"; do
      vf="$vf,drawtext=fontfile='$F':text='${views[$i]}':x=18:y=96+$i*304+140:fontsize=24:fontcolor=white"
    done
    ffmpeg -y -loglevel error -i $P/sheet_$H.png -vf "$vf" $P/Serve_sheet_$H.png
  done

  # --- the motion: per hand and speed, four views in a 2x2 grid with their names and a title
  for H in R L; do
    [ $H = R ] && who="Правша" || who="Левша"
    for part in rt slow; do
      if [ $part = rt ]; then vs=("${views_rt[@]}"); ns=("${names_rt[@]}"); what="реальное время"
      else vs=("${views_sl[@]}"); ns=("${names_sl[@]}"); what="замедление ×4"; fi
      args=(); fc=""
      n=$(ls "$P/${H}_${part}_${vs[0]}" | wc -l | tr -d ' ')
      for i in 0 1 2 3; do
        args+=(-framerate 60 -i "$P/${H}_${part}_${vs[$i]}/f_%04d.png")
        fc="$fc[$i:v]$(label "${ns[$i]}" 12 12 20)[v$i];"
      done
      # real time is about two seconds: shown twice
      loops=0; [ $part = rt ] && loops=1
      fc="$fc[v0][v1][v2][v3]xstack=inputs=4:layout=0_0|w0_0|0_h0|w0_h0,pad=iw:ih+48:0:48:color=0x22252b"
      fc="$fc,drawtext=fontfile='$FB':text='$who · $title · $what':x=(w-tw)/2:y=11:fontsize=26:fontcolor=white"
      fc="$fc,loop=loop=$loops:size=$n:start=0,setpts=N/60/TB,format=yuv420p[out]"
      out=$P/clip_${H}_${part}.mp4
      ffmpeg -y -loglevel error "${args[@]}" -filter_complex "$fc" -map "[out]" -c:v libx264 -preset medium -crf 20 -r 60 "$out"
      list+=("$k/clip_${H}_${part}.mp4")
    done
  done
done
printf "file '%s'\n" "${list[@]}" > renders/preview/list.txt
ffmpeg -y -loglevel error -f concat -safe 0 -i renders/preview/list.txt -c copy -movflags +faststart renders/preview/Serve_preview.mp4
echo "preview: renders/preview/Serve_preview.mp4 and renders/preview/<kind>/Serve_sheet_R.png, Serve_sheet_L.png"
