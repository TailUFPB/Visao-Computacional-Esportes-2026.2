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

Ainda sem resultados: a anotação da Task 8 (#34) está em andamento.
