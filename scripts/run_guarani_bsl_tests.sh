#!/usr/bin/env bash
# Reproduz a validacao dos modelos no mesmo trecho de 30 s do jogo Guarani x BSL.
# Cada teste e independente: uma falha e registrada, mas nao impede os demais.

set -u
set -o pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

export PYTHONPATH=.

# O uv cria .venv a partir de uv.lock. Tambem permite sobrescrever para outro
# interpretador com PYTHON_BIN=/caminho/python ./scripts/run_guarani_bsl_tests.sh.
PYTHON_BIN="${PYTHON_BIN:-python}"
if [[ -x .venv/bin/python ]]; then
    PYTHON_BIN=".venv/bin/python"
fi

SOURCE_VIDEO="videos/Jogo3_GUARANI_vs_BSL.mp4"
CLIP_VIDEO="videos/Jogo3_GUARANI_vs_BSL_teste_1m10_30s.mp4"
PLAYER_WEIGHTS="models/pesos-modelos/rotacao-passada/players-detection/rfdetr-m-basketball.pth"
COURT_DIR="models/pesos-modelos/rotacao-passada/points-detection"
RUN_ID="$(date +%Y%m%d_%H%M%S)"
LOG_DIR="outputs/logs/guarani_bsl_1m10_30s_${RUN_ID}"

mkdir -p "$LOG_DIR"

declare -a SUMMARY=()

require_file() {
    local path="$1"
    local label="$2"
    if [[ ! -f "$path" ]]; then
        printf '[ERRO] %s nao encontrado: %s\n' "$label" "$path" >&2
        exit 1
    fi
}

clip_is_valid() {
    [[ -f "$CLIP_VIDEO" ]] || return 1

    local duration fps
    duration="$(ffprobe -v error -show_entries format=duration -of default=nokey=1:noprint_wrappers=1 "$CLIP_VIDEO" 2>/dev/null || true)"
    fps="$(ffprobe -v error -select_streams v:0 -show_entries stream=r_frame_rate -of default=nokey=1:noprint_wrappers=1 "$CLIP_VIDEO" 2>/dev/null || true)"
    awk -v duration="$duration" -v fps="$fps" 'BEGIN {
        split(fps, rate, "/");
        actual_fps = (rate[2] == "" || rate[2] == 0) ? 0 : rate[1] / rate[2];
        exit !(duration >= 29.9 && duration <= 30.1 && actual_fps > 29.9 && actual_fps < 30.1);
    }'
}

create_clip() {
    if [[ -e "$CLIP_VIDEO" ]]; then
        if clip_is_valid; then
            printf '[*] Reutilizando clipe existente e valido: %s\n' "$CLIP_VIDEO"
            return
        fi

        printf '[ERRO] O clipe de destino ja existe, mas nao e um MP4 valido de 30 s a 30 FPS: %s\n' "$CLIP_VIDEO" >&2
        printf '       Ele nao sera sobrescrito automaticamente.\n' >&2
        exit 1
    fi

    printf '[*] Criando clipe de 00:01:10 ate 00:01:40 com ffmpeg...\n'
    ffmpeg -hide_banner -nostdin -n \
        -ss 00:01:10 -i "$SOURCE_VIDEO" -t 30 \
        -map 0:v:0 -map 0:a? \
        -r 30 -c:v libx264 -preset medium -crf 18 -c:a aac -movflags +faststart \
        "$CLIP_VIDEO"

    if ! clip_is_valid; then
        printf '[ERRO] O clipe criado nao passou na verificacao de duracao/FPS: %s\n' "$CLIP_VIDEO" >&2
        exit 1
    fi
}

metric_from_log() {
    local log="$1"
    local pattern="$2"
    sed -n -E "$pattern" "$log" | tail -n 1
}

run_test() {
    local label="$1"
    local kind="$2"
    local output="$3"
    shift 3

    if [[ -e "$output" ]]; then
        SUMMARY+=("$label|PULADO (video ja existe)|-| - |-| - |$output")
        printf '[*] Pulando %s: video ja existe: %s\n' "$label" "$output"
        return
    fi

    local log="$LOG_DIR/${label}.log"
    local work_output="${output%.mp4}.inprogress.${RUN_ID}.mp4"

    # Os comandos abaixo recebem este marcador; assim o MP4 definitivo so e
    # criado depois que o processo termina e sua saida e validada.
    local -a command=("$@")
    local i
    for i in "${!command[@]}"; do
        [[ "${command[$i]}" == "__OUTPUT_VIDEO__" ]] && command[$i]="$work_output"
    done

    printf '\n[*] Executando %s...\n' "$label"
    local started ended elapsed status
    started="$(date +%s)"
    "${command[@]}" >"$log" 2>&1
    status=$?
    ended="$(date +%s)"
    elapsed=$((ended - started))

    if [[ $status -ne 0 ]]; then
        rm -f "$work_output"
        printf '[FALHA] %s (codigo %s). Log: %s\n' "$label" "$status" "$log" >&2
        SUMMARY+=("$label|FALHA (codigo $status)|${elapsed}s|-|-|-|$output")
        return
    fi

    if [[ ! -s "$work_output" ]]; then
        printf '[FALHA] %s terminou sem gerar video: %s\n' "$label" "$output" >&2
        SUMMARY+=("$label|FALHA (sem video)|${elapsed}s|-|-|-|$output")
        return
    fi

    if [[ -e "$output" ]]; then
        # Nao existe sobrescrita: se alguem gerou o destino durante o teste,
        # preservamos esse arquivo e descartamos somente o temporario desta run.
        rm -f "$work_output"
        printf '[FALHA] %s: o destino surgiu durante a execucao: %s\n' "$label" "$output" >&2
        SUMMARY+=("$label|FALHA (destino existente)|${elapsed}s|-|-|-|$output")
        return
    fi

    mv -- "$work_output" "$output"

    local fps detections homo_ok homo_none
    fps="$(metric_from_log "$log" 's/^[[:space:]]*Processing FPS[[:space:]]*:[[:space:]]*([0-9.]+).*/\1/p')"
    detections="$(metric_from_log "$log" 's/^[[:space:]]*Total (objects|detections)[[:space:]]*:[[:space:]]*([0-9]+).*/\2/p')"
    homo_ok="-"
    homo_none="-"

    if [[ "$kind" == "pipeline" ]]; then
        fps="$(metric_from_log "$log" 's/.*\(([0-9.]+) fps avg\).*/\1/p')"
        detections="$(metric_from_log "$log" 's/^[[:space:]]*Total detections[[:space:]]*:[[:space:]]*([0-9]+).*/\1/p')"
        homo_ok="$(metric_from_log "$log" 's/^[[:space:]]*Homography OK[[:space:]]*:[[:space:]]*([0-9]+).*/\1/p')"
        homo_none="$(metric_from_log "$log" 's/^[[:space:]]*Homography NONE[[:space:]]*:[[:space:]]*([0-9]+).*/\1/p')"
    fi

    SUMMARY+=("$label|SUCESSO|${elapsed}s|${fps:--}|${detections:--}|OK=${homo_ok:--}, NONE=${homo_none:--}|$output")
    printf '[SUCESSO] %s. Log: %s\n' "$label" "$log"
}

print_summary() {
    printf '\n================================================================================\n'
    printf 'RESUMO DA VALIDACAO — Guarani x BSL (01:10, 30 s, 30 FPS, max-frames=900)\n'
    printf '================================================================================\n'
    printf '%-34s | %-22s | %-8s | %-8s | %-12s | %-20s | %s\n' \
        'Modelo' 'Status' 'Tempo' 'FPS medio' 'Deteccoes' 'Homography' 'Video'
    printf '%s\n' "$(printf '%0.s-' {1..180})"

    local item model status elapsed fps detections homo video
    for item in "${SUMMARY[@]}"; do
        IFS='|' read -r model status elapsed fps detections homo video <<< "$item"
        printf '%-34s | %-22s | %-8s | %-8s | %-12s | %-20s | %s\n' \
            "$model" "$status" "$elapsed" "$fps" "$detections" "$homo" "$video"
    done
}

require_file "$SOURCE_VIDEO" "Video-fonte"
require_file "$PLAYER_WEIGHTS" "Pesos RF-DETR Medium"
require_file "assets/dst_homo.json" "Template de homografia"
require_file "models/pesos-modelos/e-bard/BODD_yolov8n_0001.pt" "Pesos E-BARD YOLOv8n"
require_file "models/pesos-modelos/e-bard/checkpoint_best_total.pth" "Pesos E-BARD RF-DETR Nano"
require_file "models/pesos-modelos/rotacao-passada/seg/yolo26m-seg.pt" "Pesos YOLO segmentacao"

for court_name in yolo26m-court-v4.pt yolo26m-court-v7.pt yolo26m-court-v8.pt yolo26m-court-v8a.pt yolo26l-court-v1a-teste.pt; do
    require_file "$COURT_DIR/$court_name" "Pesos de quadra"
done

create_clip

run_test "rfdetrm_court-v4_1m10_30s" "pipeline" "outputs/guarani_bsl_rfdetrm_court-v4_1m10_30s.mp4" \
    "$PYTHON_BIN" scripts/test_stats.py --video "$CLIP_VIDEO" --detector-weights "$PLAYER_WEIGHTS" --court-weights "$COURT_DIR/yolo26m-court-v4.pt" --max-frames 900 --no-display --output-video __OUTPUT_VIDEO__ --output-csv "outputs/stats/guarani_bsl_rfdetrm_court-v4_1m10_30s/stats_summary.csv"
run_test "rfdetrm_court-v7_1m10_30s" "pipeline" "outputs/guarani_bsl_rfdetrm_court-v7_1m10_30s.mp4" \
    "$PYTHON_BIN" scripts/test_stats.py --video "$CLIP_VIDEO" --detector-weights "$PLAYER_WEIGHTS" --court-weights "$COURT_DIR/yolo26m-court-v7.pt" --max-frames 900 --no-display --output-video __OUTPUT_VIDEO__ --output-csv "outputs/stats/guarani_bsl_rfdetrm_court-v7_1m10_30s/stats_summary.csv"
run_test "rfdetrm_court-v8_1m10_30s" "pipeline" "outputs/guarani_bsl_rfdetrm_court-v8_1m10_30s.mp4" \
    "$PYTHON_BIN" scripts/test_stats.py --video "$CLIP_VIDEO" --detector-weights "$PLAYER_WEIGHTS" --court-weights "$COURT_DIR/yolo26m-court-v8.pt" --max-frames 900 --no-display --output-video __OUTPUT_VIDEO__ --output-csv "outputs/stats/guarani_bsl_rfdetrm_court-v8_1m10_30s/stats_summary.csv"
run_test "rfdetrm_court-v8a_1m10_30s" "pipeline" "outputs/guarani_bsl_rfdetrm_court-v8a_1m10_30s.mp4" \
    "$PYTHON_BIN" scripts/test_stats.py --video "$CLIP_VIDEO" --detector-weights "$PLAYER_WEIGHTS" --court-weights "$COURT_DIR/yolo26m-court-v8a.pt" --max-frames 900 --no-display --output-video __OUTPUT_VIDEO__ --output-csv "outputs/stats/guarani_bsl_rfdetrm_court-v8a_1m10_30s/stats_summary.csv"
run_test "rfdetrm_court-v1a-teste_1m10_30s" "pipeline" "outputs/guarani_bsl_rfdetrm_court-v1a-teste_1m10_30s.mp4" \
    "$PYTHON_BIN" scripts/test_stats.py --video "$CLIP_VIDEO" --detector-weights "$PLAYER_WEIGHTS" --court-weights "$COURT_DIR/yolo26l-court-v1a-teste.pt" --max-frames 900 --no-display --output-video __OUTPUT_VIDEO__ --output-csv "outputs/stats/guarani_bsl_rfdetrm_court-v1a-teste_1m10_30s/stats_summary.csv"

run_test "ebard-yolov8n_1m10_30s" "yolo" "outputs/guarani_bsl_ebard-yolov8n_1m10_30s.mp4" \
    "$PYTHON_BIN" scripts/test_yolo_model.py --video "$CLIP_VIDEO" --weights "models/pesos-modelos/e-bard/BODD_yolov8n_0001.pt" --max-frames 900 --output-video __OUTPUT_VIDEO__
run_test "yolo26m-seg_1m10_30s" "yolo" "outputs/guarani_bsl_yolo26m-seg_1m10_30s.mp4" \
    "$PYTHON_BIN" scripts/test_yolo_model.py --video "$CLIP_VIDEO" --weights "models/pesos-modelos/rotacao-passada/seg/yolo26m-seg.pt" --max-frames 900 --output-video __OUTPUT_VIDEO__
run_test "ebard-rfdetr-nano_1m10_30s" "rfdetr-nano" "outputs/guarani_bsl_ebard-rfdetr-nano_1m10_30s.mp4" \
    "$PYTHON_BIN" scripts/test_ebard_rfdetr.py --video "$CLIP_VIDEO" --weights "models/pesos-modelos/e-bard/checkpoint_best_total.pth" --max-frames 900 --output-video __OUTPUT_VIDEO__

print_summary
