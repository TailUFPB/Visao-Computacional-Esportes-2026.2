# Detecção de rebote (quem pegou, quando)

> Todos os comandos rodam de dentro de `backend/ai/`. O fluxo reaproveita o
> do [modelo de arremesso](arremesso.md): cache por jogo, replay do step de
> produção, split por jogo e avaliação por evento.

**Rebote** = o jogador **toma posse da bola** depois de um arremesso de
**outro** jogador. Disputar sem pegar não é rebote (`n`).

## Como funciona

```
cache do jogo ─► replay do modelo de arremesso ─► eventos de arremesso ─┐
      │                                                                  ▼
      └─► janela de pose (36 features) + contexto do lance ─► GBM ─► histerese ─► REBOTE on/off
```

- **Pose:** as mesmas 36 features do `WindowFeatureBuilder`.
- **Contexto** (`src/actions/shot_dataset/rebound.py`, `CONTEXT_FEATURES`):
  distância ao aro (`rims.json`, em alturas do box), posse segundo o detector
  (`player-in-possession`), frames desde o último arremesso de outro jogador
  e a distância até quem arremessou.
- **Os arremessos vêm do modelo, não dos rótulos.** Assim, o treino vê o
  mesmo sinal que a produção vê. Os eventos ficam em cache por jogo e por
  modelo em `outputs/rebound/shot_events/`.
- **Filtro de custo:** sem arremesso de outro jogador nos últimos 5 s, o
  modelo nem roda (score 0). O treino mostra quantos rebotes rotulados o
  filtro perde (arremessos que o modelo de arremesso não pegou).
- **Baseline:** o detector vê o jogador com a bola de 0,5 a 5 s depois do
  arremesso de outro jogador. O modelo precisa superar isso.

## Passo a passo

### 1. Anotar com a posse marcada

```bash
uv run python scripts/annotate_shot_clips.py --annotator seu_nome --game LPB1_Jogo6
```

O `e` funciona como o `a`. O **primeiro `e` pausa** o vídeo; ajuste com `,`
e `.` até o frame em que o jogador **pega a bola** e aperte `e` de novo. Esse
frame vira o centro do clipe (`moment_marked=True` em `clips.csv`) e é a
âncora do treino e da avaliação. Se o rebote é de outro jogador, use `t`.

Rebotes rotulados antes desta versão não têm a posse marcada e ficam fora do
treino e do gabarito. O `shot_dataset.py status` mostra quantos são. Para
revisá-los: `--label rebound --game <jogo>`.

### 2. Gerar candidatos de rebote

A mineração de arremesso quase não pega rebotes. Depois de anotar os
arremessos de um jogo (e marcar o aro no `--outcome`):

```bash
uv run python scripts/shot_dataset.py mine-rebounds --games LPB1_Jogo6
uv run python scripts/annotate_shot_clips.py --annotator seu_nome --game LPB1_Jogo6
```

Para cada arremesso rotulado, o comando cria um clipe (`source=post_shot`)
para cada um dos 3 jogadores mais perto do aro (`--max-players`), de 0,5 a
4 s depois do release. Jogadores que já têm clipe nessa janela ficam de fora.

### 3. Treinar

```bash
uv run python scripts/train_rebound_model.py
```

Positivos são as janelas a ±3 frames da posse; negativos, os clipes
`no_shot` e `shot`. A validação cruzada é agrupada por jogo e o limiar é
escolhido pelo F1 por evento, como no arremesso. O script recusa um modelo
de arremesso treinado com jogos de validação. Saída:
`models/rebound/rebound_gbm.joblib` e o `.json` ao lado.

### 4. Avaliar por evento

```bash
uv run python scripts/eval_rebound_events.py --sweep
uv run python scripts/eval_rebound_events.py --export-unlabeled   # anote os disparos sem rótulo
```

Uma previsão acerta se cai no mesmo track e a até 1 s da posse marcada. Um
disparo num clipe `shot` conta como falso positivo, e um disparo num rebote
sem posse marcada é ignorado. Resultado em `outputs/rebound/eval_events.json`.

## Resultados

### Dataset v13 (nov/2026)

A v13 tem 165 rebotes com a posse marcada em 14 jogos. O treino usa 11
jogos, e a avaliação usa os 3 jogos de validação com posse marcada
(LPB1_Jogo11, 12 e 7), que somam 36 rebotes. A medida é por evento: mesmo
track, até 1 s da posse.

O detector de rebote só procura rebote de 0,5 a 5 s depois de um arremesso,
então o resultado depende de qual detector de arremesso dá o contexto. A
tabela mostra três opções. A primeira é o modelo de arremesso de produção
(v3), que é o pipeline real. A segunda é o detector pose + aro. A
terceira são os arremessos rotulados, um oráculo que mostra o teto do
detector de rebote com o contexto perfeito. Um arquivo de eventos com
`"fixed": true` vale como contexto para qualquer modelo de arremesso.

```bash
# contexto do v3 (cache em outputs/rebound/shot_events/)
uv run python scripts/train_rebound_model.py
uv run python scripts/eval_rebound_events.py --split val --sweep
# pose + aro: eventos fora da amostra gravados pelo detector do aro
uv run python scripts/eval_rim_attempts.py --rim-k 3 --pose-enter 0.97 --rim-threshold 0.7 \
    --export-events outputs/rebound/shot_events_pose_aro
uv run python scripts/train_rebound_model.py --shot-events-dir outputs/rebound/shot_events_pose_aro \
    --output models/rebound/rebound_gbm_pose_aro.joblib
# oráculo: outputs/rebound/shot_events_oracle/<jogo>.json com os clipes shot (score 1, "fixed": true)
uv run python scripts/train_rebound_model.py --shot-events-dir outputs/rebound/shot_events_oracle \
    --output models/rebound/rebound_gbm_oraculo.joblib
uv run python scripts/eval_rebound_events.py --split val --model models/rebound/rebound_gbm_oraculo.joblib \
    --shot-events-dir outputs/rebound/shot_events_oracle
```

| Contexto de arremesso | Validação cruzada (P / R / F1) | Jogos de validação (P / R / F1) | Linha de base (F1) |
|---|---|---|---|
| Modelo de produção (v3) | 0,13 / 0,17 / 0,15 | 0,07 / 0,03 / 0,04 (1 de 36) | 0 |
| Detector pose + aro (fora da amostra, pose 0,97 + aro 0,7) | 0,17 / 0,21 / 0,18 | 0,13 / 0,06 / 0,08 (2 de 36) | 0 |
| Arremessos rotulados (oráculo) | 0,22 / 0,27 / 0,24 | 0,17 / 0,17 / 0,17 (6 de 36) | 0,05 |

Na v12, com 132 rebotes, os números eram parecidos. Com o v3 foram 0 de 36,
e com o oráculo 4 de 36 (F1 0,13).

- **O contexto pose + aro ajuda pouco.** Na validação cruzada, o F1 sobe de
  0,15 para 0,18, e as janelas de rebote sem arremesso antes caem de 650
  para 484. Nos jogos de validação, ele acerta 2 de 36. Nesses jogos, o
  pose + aro dispara só 46 vezes, para 129 arremessos rotulados. Com isso,
  só 13 dos 36 rebotes têm arremesso detectado de 0,5 a 5 s antes, contra
  6 com o v3 e 32 com o oráculo. São os jogos assistidos inteiros pelo
  Carlos, em que o detector de arremesso vai pior: recall de 0,18 no
  LPB1_Jogo11 e de 0,24 no LPB1_Jogo12.
- **No pipeline real, o gargalo é o detector de arremesso.** Com o v3, 650
  das 953 janelas de rebote não têm arremesso detectado antes e saem do
  treino. Com o oráculo, são 169.
- **Mesmo com o contexto perfeito, o modelo de rebote é fraco.** Na
  validação ele acerta 6 de 36.
- **Próximos passos:**
  - melhorar o recall do detector de arremesso nesses jogos, com bola
    detectada no recorte do aro, e só então voltar ao contexto do rebote;
  - marcar a posse nos cerca de 158 rebotes antigos sem posse, o que quase
    dobra o treino;
  - criar features de bola depois do aro: quem fica com a bola quando ela
    sai da região do aro.
