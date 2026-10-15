# Task 4 (Chaves) — Integração Paulista Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use subagent-driven-development (recommended) or executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Rodar homografia + tracking v2 do Thiago, configurável por jogo e por CLI, nas duas partidas do Paulista, e medir calibração, times e identidades.

**Architecture:** O experimento do Thiago (`experiments/homography_improvement/`) continua o núcleo. Uma camada fina adiciona pesos centralizados (`weights.py`), config por jogo (`game_config.py` + `configs/*.json`) e um runner (`run_game.py`) que troca vídeo/saída/config em tempo de execução. Scripts de avaliação novos ficam em `experiments/homography_improvement/task4/`.

**Tech Stack:** Python 3.12, OpenCV, NumPy, SciPy, PyTorch (MPS), RF-DETR, Ultralytics pose, OSNet (vendor), pytest.

**Spec:** `docs/superpowers/specs/2026-10-15-task4-integracao-paulista-design.md`

## Global Constraints

- Sem `--config`, o experimento original do Thiago se comporta exatamente como antes (rosa/preto/verde, quota 3/4, limites -0,6..15,6 × -0,6..11,6).
- Coordenadas de quadra: x 0–15 m ao longo da linha de fundo, y 0–11 m, cesta (7,5; 1,575).
- Trechos a 15 fps, 60 s, 3 por partida.
- Nada de push ou comentário na issue sem autorização.
- Testes a manter: `tests/test_evaluate_homography.py`, `experiments/homography_improvement/test_tracking_v2.py`, `experiments/homography_improvement/test_improvement.py`.

## Review Focus

- Config de jogo com time cujo nome não é `pink`/`black`: o tracker não pode descartar todos (teste em Task 2).
- Calibração do Carlos com eixo espelhado: a conversão tem de manter a cesta em (7,5; 1,575) e o fundo em y=0 (teste em Task 3).
- Referência de identidade apontando para `detection_index` inexistente: conta como `missing`, não quebra (coberto pelo `assess` existente).
- Vídeo inexistente no `--video`: erro claro antes de carregar modelos (Task 2).
- Trecho onde a câmera sai do plano aberto: projeção suspensa, sem IDs inventados (comportamento existente do `CameraGuard`; verificado no relatório).

---

### Task 1: Pesos num lugar só

**Files:** Create `experiments/homography_improvement/weights.py`; Modify `paulista_pipeline.py` (detector, pose), `cache_reid.py` (reid); Test `experiments/homography_improvement/task4/test_task4.py`.

**Interfaces:** Produces `detector_path() -> Path`, `pose_path() -> Path`, `reid_path(size: str = "x0_25") -> Path`. Cada um devolve o primeiro candidato existente: env (`CV_DETECTOR_WEIGHTS`, `CV_POSE_WEIGHTS`, `CV_REID_DIR`), depois `models/pesos-modelos/rotacao-passada/players-detection/rfdetr-m-basketball.pth` / `models/detector/rfdetr-m-basketball.pth`; `models/pose/yolo11n-pose.pt`; `models/reid/osnet_{size}_msmt17.pth`. Se nenhum existe, devolve o primeiro candidato do layout original (o erro aparece no carregamento, como hoje).

- [ ] Teste `test_weights_env_override` (env aponta para arquivo temporário → função devolve esse caminho) e `test_weights_fallback_order`.
- [ ] Implementar, trocar os caminhos fixos, rodar os três testes antigos + novos. Commit.

### Task 2: Config por jogo + runner CLI

**Files:** Create `game_config.py`, `configs/paulista_thiago.json`, `configs/paulista_e2.json`, `configs/paulista_final.json`, `run_game.py`; Modify `recovery_tracking.py` (`team`, limites), `tracking_v2.py` (limites, rótulos de time), `broadcast_replay.py` (rótulos de time em `final`, cor no render).

**Interfaces:**
- `game_config.load(path: str | Path | None) -> dict`, `game_config.active() -> dict`, `game_config.activate(cfg: dict) -> None`. Chaves: `name`, `video`, `calibration`, `teams` (lista de `{name, hue:[lo,hi], sat_min, val_min, val_max, min_fraction, draw_bgr}`), `official` (mesmo formato ou `null`), `quota` (`{team: int}`), `court` (`{width, length, margin}`), `team_order` (ordem de teste das regras).
- `game_config.team_names() -> list[str]`; `game_config.in_court(xy) -> bool`.
- `recovery_tracking.team(image, box) -> str` passa a usar `active()`; padrão = regras originais.
- `run_game.py --config CFG [--video V] [--calibration C] [--out DIR] STAGE` com STAGE em `prepare, calibrate, detect, pose, features, reid, track, render, sheets, evaluate`. `calibrate` grava `config/refined.json` a partir da calibração do Carlos (Task 3). Erro claro se o vídeo não existe.

- [ ] Testes: `test_default_config_matches_original_rules` (imagem sintética rosa → `pink`, verde → `official`, escura → `black`), `test_custom_team_names_are_tracked` (RecoveryTracker com config `light/dark` cria tracks), `test_in_court_margin`, `test_run_game_missing_video_fails_fast`.
- [ ] Implementar, rodar testes antigos + novos. Commit.

### Task 3: Calibração — conversão e comparação

**Files:** Create `task4/calibration_compare.py`; Test em `task4/test_task4.py`.

**Interfaces:** `carlos_camera_to_world(calib: dict) -> np.ndarray` (3×3 imagem→metros, via `solve_homography` e `px_per_m`); `points_only_camera_to_world(calib: dict) -> np.ndarray` (`cv2.findHomography` só com `points`, método 0); `holdout_errors(camera_to_world, holdout: dict, court) -> {"m": {...}, "px": {...}}` com mediana/média/máx por métrica. Px: distância do clique ao elemento oficial projetado na imagem (linhas amostradas a cada 1 cm, arcos idem). CLI grava `docs/task4-chaves/calibracao.json` com os três métodos (Thiago: `paint_calibration.yellow_lane` + `line_refinement.refine`; falha registrada como falha).

- [ ] Testes: `test_carlos_conversion_keeps_basket` (cesta projetada de volta cai perto do aro clicado não é exigido; exige `H@H^-1≈I` e pontos de calibração com erro < 0,3 m), `test_holdout_errors_zero_for_exact_homography` (cliques sintéticos gerados por uma H conhecida → erro ≈ 0 em m e px).
- [ ] Implementar, rodar nas duas partidas, commit com o JSON.

### Task 4: Times — regras HSV por jogo × TeamClassifierColor

**Files:** Create `task4/team_compare.py`.

**Interfaces:** Lê o CVAT XML (`jogador_claro`, `jogador_escuro`, `arbitro`) e os frames do vídeo limpo pelo nome `frame_NNNNNN.jpg` (NNNNNN = índice no vídeo de 30 fps). Classifica cada caixa anotada por (a) `recovery_tracking.team` com a config do jogo e (b) `TeamClassifierColor` ajustado com caixas do próprio vídeo (fora dos frames anotados). Saída: acerto por classe e geral em `docs/task4-chaves/times.json`. As regras HSV de `configs/paulista_*.json` são escolhidas olhando só frames não anotados.

- [ ] Rodar, registrar números, commit.

### Task 5: Cortes, inferência e folhas cegas

- [ ] `task4/make_segments.sh`: 3 trechos de 60 s por partida (início = 30 s, meio, fim = duração − 90 s), 15 fps, `videos/paulista/trechos/<jogo>_<inicio>s.mp4`.
- [ ] Para cada trecho: `run_game.py ... prepare/calibrate/detect/pose/sheets`. `sheets` gera folhas de recortes em 5 instantes fixos (frames 300, 352, 405, 457, 510: janela de ~14 s, como os 15 s do Thiago).
- [ ] Anotar identidades olhando só as folhas → `task4/references/<trecho>.json` (formato do Thiago). Commit das referências **antes** de rodar o tracking.

### Task 6: Tracking antes/depois e métricas

- [ ] `features`, `reid`, `track --name before` (parâmetros de `selected_tracking.json`, quota da config) em todos os trechos; `evaluate` com `assess_tracking_v2.assess`.
- [ ] Ajustes ("depois") escolhidos só no trecho de desenvolvimento (E2 238 s, o primeiro com inferência pronta); rodar `track --name after` em todos; medir. Consolidar em `docs/task4-chaves/tracking.json`.

### Task 7: Análise do Carlos, relatório e rascunho da issue

- [ ] `CourtFilterStep` × retângulo com margem: contagem de detecções descartadas nos trechos.
- [ ] `docs/task4-chaves/README.md`: tabelas de calibração, times, tracking antes/depois; decisões adota/não adota; o que generalizou, quebrou, precisa de ajuste; limites (anotação única sem segunda conferência, trechos).
- [ ] Rascunho do comentário da issue em `docs/task4-chaves/comentario-issue-23.md`. Rodar todos os testes. Commit.
