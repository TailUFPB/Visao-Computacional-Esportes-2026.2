# backend/ai — pipeline de visão computacional

A parte pesada do SpotAI. Lê o vídeo de um jogo 3x3, encontra e acompanha os jogadores, projeta cada
um na quadra em metros, separa os times, detecta arremessos e calcula as estatísticas. O resultado é um
`results.json` por jogo, que `scripts/publish_results.py` envia para a API do site.

Roda **no PC com GPU da equipe**, não na nuvem: torch e os modelos não cabem numa função da Vercel e
não há GPU gratuita lá (ver [ADR 0001](../../docs/adr/0001-ia-local.md)).

Este é um projeto Python independente (uv). A API (`backend/api`) não importa nada daqui: as duas
partes só combinam o formato do [`results.json`](../../docs/contrato-resultados.md).

## Instalação

```bash
cd backend/ai
uv sync                          # Python 3.12, torch com CUDA 12.8
cp .env.example .env             # só para publicar no site
```

Sem GPU NVIDIA, troque o PyTorch pela versão CPU (bem menor):

```bash
uv pip install torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cpu
uv run python -c "import torch; print('CUDA disponível:', torch.cuda.is_available())"
```

A homografia vem da biblioteca [`libs/homography`](../../libs/homography/README.md), instalada em modo
editável pelo `uv sync`: mudanças nela valem aqui na hora.

### Pesos dos modelos

Herdados da rotação anterior (CV_2026.1, basquete 5x5), no
[Drive da equipe](https://drive.google.com/drive/folders/1qmdY6Vd8N2TU-Cf6S4XmHXMsv9E8jW3b?usp=sharing).
Coloque exatamente assim, dentro de `backend/ai/` (tudo no `.gitignore`):

```
models/
├── detector/rfdetr-m-basketball.pth      # jogadores, árbitros, bola, aro
├── seg/yolo26m-seg.pt                    # segmentação (recorte do uniforme)
├── court_keypoint/yolo26l-court-v1a-teste.pt   # só no pipeline 5x5
├── pose/yolo11n-pose.pt                  # pose para o classificador de arremesso
├── shooting/shot_gbm.joblib              # classificador de arremesso (docs/modelos/arremesso.md)
├── shooting/outcome_gbm.joblib           # acerto/erro do arremesso
└── shooting/outcome_params.json          # parâmetros do acerto/erro no pipeline
fashionclip_trained/best_model/           # opcional, --teams fashionclip
```

#### Versões dos modelos treinados aqui

Métricas na validação, detalhes em [`docs/modelos/arremesso.md`](../../docs/modelos/arremesso.md)
e no [relatório da Task 4](../../docs/relatorios/chaves/task4/README.md).

| Arquivo em `models/` | O que é | Autor | Métrica |
|---|---|---|---|
| `shooting/shot_gbm.joblib` | arremesso **v6** (CNN + GBM), o padrão | Carlos | F1 por evento 0,65 (dataset v2); 0,72 retreinado na v4 |
| `shooting/shot_gbm_v3.joblib` … `_v6.joblib` | versões anteriores, para comparação | Carlos | v3 + refratário 0,65; v5 0,52 |
| `shooting/shot_gbm_joao_v4.joblib`, `_joao_v5.joblib` | variantes do João (não são o v4 e o v5 do Carlos) | João Sampaio | 0,644 e 0,533 |
| `shooting/outcome_gbm.joblib` | acerto/erro (bola + rede + fluxo óptico) | João Sampaio, Pedro | acurácia 0,92 (v7); 0,91 no teste final |
| `shooting/shot_gbm_sarah_v6v9.joblib` | receita do v6 treinada nos 11 jogos de treino do dataset v9 (`cnn_pw1_blend50_v9train`) | Sarah | validação F1 0,62 no v9 (o v6 original dá 0,56 no v9) |
| `shooting/outcome_gbm_sarah_v9.joblib` | o GBM de acerto/erro retreinado no dataset v9 | Sarah | acurácia 0,91, F1 cesta 0,88 na validação do v9 |
| `shooting/outcome_params.json` | offset release - evento e corte da bola para o pipeline (`predict_shot_outcomes.py --save-params`) | — | refazer ao trocar o modelo de arremesso |
| `reid/osnet_x1_0_msmt17.pth` | Re-ID do tracking da Task 4 (HuggingFace `kaiyangzhou/osnet`) | — | só em `experiments/` |

Modelo novo ganha arquivo novo com o autor no nome (`shot_gbm_<autor>_v<N>.joblib`) e uma linha
nesta tabela. Nunca reaproveite o nome de outra pessoa: o v4 e o v5 do João já sobrescreveram os
do Carlos uma vez.

### Vídeos

Os jogos da LPB já cortados por partida estão no
[Drive de vídeos](https://drive.google.com/drive/folders/15YOSKSP0Mk9FFCk6YIpDnGTZhyWk_wnR?usp=sharing).
Salve em `backend/ai/videos/`. Vídeos nunca vão para o git; só os trechos `*_30s.mp4` de teste.

## Do vídeo ao site, em 4 comandos

```bash
# 1. Calibrar a quadra uma vez por vídeo (janela interativa; tecla 'a' marca o aro, para dizer se foi cesta)
uv run python scripts/calibrate_3x3_court.py --video videos/jogo.mp4

# 2. Testar em 10 s de vídeo (300 frames)
uv run python main_3x3.py --video videos/jogo.mp4 --calibration assets/calibration/jogo.json \
    --team-names "IFPB,BSL" --start-frame 3000 --max-frames 300

# 3. Processar o jogo inteiro (~6 frames/s numa RTX 4050)
uv run python main_3x3.py --video videos/jogo.mp4 --calibration assets/calibration/jogo.json --team-names "IFPB,BSL"

# 4. Publicar no site (grava em frontend/src/data/games/)
uv run python scripts/publish_results.py outputs/jogo/stats/results.json \
    --title "IFPB x BSL" --league "LPB 3x3" --date 2026-09-20 --team 0=IFPB --team 1=BSL --to-site
```

Use `--dry-run` no passo 4 para conferir o jogo sem gravar nada. Com `--to-site`,
o script grava `frontend/src/data/games/<slug>.json` e atualiza o `index.ts` da pasta;
depois é só fazer commit desses arquivos numa branch, abrir o PR e fazer o merge na
`main`: o workflow `deploy-site.yml` publica o site sozinho em cerca de 1 minuto.
Rodar de novo com o mesmo título substitui o jogo. Sem `--to-site`, o script envia
para a API (`SPOTAI_API_URL` + `SPOTAI_INGEST_TOKEN`), caminho que só funciona com a
API e o Supabase no ar.

## O pipeline em 8 etapas

```mermaid
flowchart LR
    V[Vídeo] --> D[Detecção<br/>RF-DETR] --> T[Tracking<br/>BoT-SORT] --> H[Homografia<br/>calibração fixa]
    H --> F[Filtro de quadra] --> E[Times<br/>cor do uniforme] --> A[Arremessos<br/>pose + GBM] --> S[Estatísticas]
    S --> O[(results.json<br/>CSV, heatmaps)]
```

| # | Etapa | Código | O que faz |
|---|---|---|---|
| 1 | Vídeo | `src/core/video_processor.py` | lê os frames e passa cada um pela lista de *steps* |
| 2 | Calibração | `scripts/calibrate_3x3_court.py` + `libs/homography` | pontos, linhas e arcos clicados uma vez; câmera fixa = uma matriz para o vídeo todo |
| 3 | Detecção e tracking | `src/detectors/players/rfdetr_detector.py` | RF-DETR detecta; BoT-SORT mantém o mesmo ID entre quadros |
| 4 | Homografia | `src/homography/static_homography_step.py` | ponto do pé de cada caixa → metros na quadra |
| 5 | Filtro de quadra | `src/core/court_filter_step.py` | descarta quem está fora da área de jogo (banco, torcida, aquecimento) |
| 6 | Times | `src/teams/` | agrupa as cores dos uniformes do próprio jogo em claro/escuro, com votação por ID |
| 7 | Arremessos | `src/actions/` | features de pose numa janela de frames + classificador GBM |
| 8 | Estatísticas | `src/stats/stats_step.py`, `src/export/results.py` | distância, velocidade, área, tempo ativo, heatmaps, shotmap e o `results.json` |

Cada etapa é uma classe `PipelineStep` (`src/core/pipeline_step.py`) com `process(frame_data)`; o
`main_3x3.py` monta a lista. Para testar uma ideia, escreva um step novo e coloque-o na lista.

### O que sai em `outputs/<video>/`

| Arquivo | Conteúdo |
|---|---|
| `<video>_3x3.mp4` | vídeo anotado (caixas, IDs, times, minimapa) |
| `stats/stats_summary.csv` | uma linha por ID com as métricas |
| `stats/results.json` | o que vai para o site ([contrato](../../docs/contrato-resultados.md)) |
| `stats/heatmap_whole.png`, `teams/`, `players/` | heatmaps em imagem |
| `stats/shotmap.png` | arremessos na quadra |
| `stats/teams_check.png` | amostra dos jogadores por time, para conferir a separação |

## Opções do `main_3x3.py` que mais importam

| Opção | Quando usar |
|---|---|
| `--team-names "Claro,Escuro"` | nomes dos times, **o de uniforme mais claro primeiro** |
| `--start-frame N --max-frames M` | testar um trecho |
| `--play-depth 11 --court-margin 0.5` | tamanho da área de jogo no filtro (m) |
| `--color-groups 3` | arbitragem lida como jogador: os 2 maiores grupos de cor viram times |
| `--referee-by-color` | com `--color-groups 3`, quem sobra conta como árbitro |
| `--roster-limit` | regra do 3x3 por frame: no máximo 3 por time e 2 árbitros |
| `--segments emendas.json` | vídeo é colagem de trechos: reinicia o tracking em cada emenda (`Corte_videos/listar_emendas.py`) |
| `--filter-before-tracking` | tira do rastreador quem está fora da quadra |
| `--detector-resolution 704` | jogadores pequenos na imagem (múltiplo de 32) |
| `--dump-every N` | salva frames e previsões para avaliar contra anotação do CVAT |
| `--teams fashionclip` | usa o modelo treinado em vez das cores do jogo |
| `--shot-model none` | arremesso pela regra de pose; o padrão é o v6 em `models/shooting/shot_gbm.joblib` (sem o arquivo, cai na regra) |

`uv run python main_3x3.py --help` lista todas.

## Mapa da pasta

```
main_3x3.py          ponto de entrada do pipeline 3x3
src/
  core/              VideoProcessor, FrameData, PipelineStep, filtro de quadra, desenho
  detectors/         players/ (RF-DETR + BoT-SORT), court/ (keypoints do 5x5)
  trackers/          tracker ByteTrack (alternativo) e step de tracking
  homography/        adaptadores finos da libs/homography para o pipeline
  teams/             classificadores de time (cor, HSV, CLIP, FashionCLIP), votação, limite de elenco
  actions/           detecção de arremesso (regra, modelo aprendido, dataset de clipes)
  pose/              estimador de pose (YOLO-pose)
  segmentation/      segmentação de jogadores
  stats/             métricas, heatmaps e shotmap
  export/            results.json (contrato com a API)
scripts/             ferramentas de linha de comando (ver scripts/README.md)
tests/               pytest
assets/              calibrações por jogo, imagens de quadra e pontos de homografia
Corte_videos/        preparo de vídeo: detectar plano aberto, listar emendas
experiments/         experimentos isolados (ver experiments/README.md)
diagnostico/         varreduras de parâmetros (quadra e homografia)
```

## Testes

```bash
uv run pytest          # rápidos, sem GPU nem pesos
```

Os testes que dependem de arquivos locais (vídeos, `outputs/`) são pulados quando eles não existem.

## Documentação relacionada

- [Calibração e avaliação da homografia](../../docs/guias/calibracao-e-avaliacao-homografia.md)
- [Trazer vídeo de outra liga](../../docs/guias/video-externo.md)
- [Modelo de arremesso](../../docs/modelos/arremesso.md)
- [Relatórios das duplas](../../docs/relatorios/README.md)
