#!/usr/bin/env bash
# Corta 3 trechos de 60 s (início, meio, fim) de cada partida limpa, a 15 fps.
# Uso: bash experiments/homography_improvement/task4/make_segments.sh
set -euo pipefail
cd "$(dirname "$0")/../../.."
SRC=videos/paulista/limpas
DST=videos/paulista/trechos
mkdir -p "$DST"
for name in Paulista_E2_DRIBLE_CERTO_IFC_vs_UNIMED_COHAB Paulista_Final_Jogo_00h25_BRANCO_vs_AZUL; do
  dur=$(ffprobe -v error -show_entries format=duration -of csv=p=0 "$SRC/$name.mp4")
  dur=${dur%.*}
  for start in 30 $(( (dur - 60) / 2 )) $(( dur - 90 )); do
    out="$DST/${name}_${start}s.mp4"
    [ -f "$out" ] || ffmpeg -v error -y -ss "$start" -t 60 -i "$SRC/$name.mp4" -vf fps=15 -an -c:v libx264 -crf 18 "$out"
    echo "$out"
  done
done
