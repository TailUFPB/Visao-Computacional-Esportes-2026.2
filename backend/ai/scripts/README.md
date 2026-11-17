# scripts — ferramentas de linha de comando da IA

Todos rodam de `backend/ai/`: `uv run python scripts/<nome>.py --help` mostra as opções.
Os que abrem janela (OpenCV/Tk) precisam de tela; não rodam em servidor.

## Uso diário

| Script | Para quê |
|---|---|
| `calibrate_3x3_court.py` | **calibração da quadra** de um vídeo (pontos, linhas e arcos). Gera `assets/calibration/<video>.json` |
| `check_calibration_holdout.py` | mede a calibração em cliques de conferência que não entraram no ajuste |
| `publish_results.py` | envia `outputs/<video>/stats/results.json` para a API do site |
| `scout.py` | acha jogos de 3x3 no YouTube, processa e publica ([guia](../../../docs/guias/scout.md)) |
| `test_stats.py` | teste rápido do pipeline 5x5 herdado (`--max-frames 300`) |

## Homografia (ferramentas e avaliação)

A lógica fica em [`libs/homography`](../../../libs/homography/README.md); estes scripts são as interfaces.

| Script | Para quê |
|---|---|
| `extract_reference_frame.py` | extrai um frame de referência para marcar pontos |
| `make_median_frame.py` | frame de mediana temporal (quadra sem jogadores) |
| `prepare_homography_points.py` | marcação de pontos com zoom (Tk) |
| `show_homography_points.py` | mostra os pontos de um JSON sobre a imagem, ao vivo |
| `homography_tuner.py` | ajuste visual fino de uma matriz 3x3 |
| `refine_homography_lines.py` | refina a homografia encaixando as linhas pintadas (ICP) |
| `apply_fixed_homography.py` | projeta os jogadores na quadra com uma homografia fixa |
| `appy_homography_on_video.py` | aplica a homografia em um vídeo inteiro |
| `test_manual_homography_video.py`, `validate_manual_homography.py` | validação visual de homografia manual |
| `evaluate_homography.py`, `eval_homography_metrics.py` | erro em metros contra pontos de referência |
| `draw_court_3x3.py`, `make_3x3_template.py`, `render_expected_court_landmarks.py` | desenham a quadra 3x3 em escala |
| `compare_court_keypoint_models.py`, `evaluate_court_keypoint_recovery.py` | detector de keypoints do 5x5 (não usado no 3x3) |

## Arremessos (dataset, treino e avaliação)

Fluxo completo em [`docs/modelos/arremesso.md`](../../../docs/modelos/arremesso.md).

| Script | Para quê |
|---|---|
| `extract_shot_tracks.py` | etapa 1: cache de detecção + track + pose dos jogos |
| `shot_dataset.py` | gestão do dataset de clipes (`data/shooting/`) |
| `annotate_shot_clips.py` (+ `annotation_ui.py`) | rotula clipes: arremesso / não arremesso / rebote |
| `annotate_shot_outcomes.py` | rotula o resultado: acertou / errou |
| `train_shooting_model.py` | treina o classificador (GBM) |
| `eval_shooting_events.py`, `eval_shooting_on_dataset.py` | avaliação por evento e por frame |
| `analyze_shooting_errors.py` | diagnóstico dos erros nos jogos de validação |
| `run_shooting_detection_on_video.py` | roda só a detecção de arremesso num vídeo |

## Anotação e avaliação contra o CVAT

| Script | Para quê |
|---|---|
| `export_cvat_preannotations.py` | gera pré-anotação para o CVAT a partir das previsões (`--dump-every`) |
| `evaluate_against_cvat.py` | compara as previsões com a anotação corrigida |
| `extract_frames_from_videos.py`, `upload_frames_to_cvat.py` | extrai frames e envia para o CVAT (credenciais em `CVAT_USER`/`CVAT_PASS`) |
| `marcar_jogadas.py` | marca jogadas no vídeo e gera o CSV de cortes |

## Times e modelos

| Script | Para quê |
|---|---|
| `annotate_players_dataset.py` | rotula recortes de jogadores por time |
| `train_fashionclip_colors.py`, `infer_fashionclip_colors.py` | treino e inferência do FashionCLIP (`--teams fashionclip`) |
| `compare_detectors.py` | YOLO26 x RF-DETR lado a lado |
| `test_yolo_model.py`, `test_ebard_rfdetr.py` | testes manuais de detectores |
| `run_guarani_bsl_tests.sh` | reproduz a validação dos modelos no trecho de 30 s de Guarani x BSL |
