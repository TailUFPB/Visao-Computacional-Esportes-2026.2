# Detecção de tentativa de arremesso (quem, quando, de onde)

> Todos os comandos deste documento rodam de dentro de `backend/ai/` (`cd backend/ai`). Os
> modelos de quadra `assets/court_3x3_*.json` agora ficam na biblioteca
> [`libs/homography`](../../libs/homography/README.md); os caminhos antigos continuam aceitos.

Modelo que detecta **tentativas de arremesso** por jogador rastreado para
alimentar o shotmap. Acerto/erro fica fora do escopo: exigiria rastrear
bola e aro, e a pose sozinha não resolve.

- **Quem:** o `track_id` do jogador (e o time, via `TeamAssignmentStep`).
- **Quando:** o frame da borda de subida do estado `SHOOTING`.
- **De onde:** a posição do jogador nesse frame projetada pela homografia
  (`PlayerHeatmapTracker.recorded_shots`).

## Como funciona
§
vídeo ─► RF-DETR ─► ByteTrack ─► YOLO-pose ─► PoseFeatureExtractor ─┐
                                                                    ▼
          janela dos últimos N frames do track (ShootingStateManager)
                                                                    ▼
      WindowFeatureBuilder (36 features agregadas + score da regra)
                                                                    ▼
     LearnedShootingClassifier (GBM) ─► histerese ─► SHOOTING on/off ─► shotmap
                  │
                  └─ fallback: RuleBasedShootingClassifier
```

- **Features:** as séries por frame do `PoseFeatureExtractor` (punho,
  cotovelo, joelho, altura do quadril) viram agregados da janela: média,
  mínimo, máximo, desvio, último valor, variação entre metades, velocidade
  do punho e do quadril, set point e extensão do cotovelo. Entram também a
  fração de frames com `player-jump-shot`/`player-layup-dunk` no detector e o
  **score da regra** (o modelo parte do baseline e aprende a corrigi-lo).
- **Modelo:** `HistGradientBoostingClassifier` do scikit-learn, que trata
  NaN nativamente (pose ausente) e não adiciona dependência nova.
- **Janela completa:** o modelo só classifica janelas cheias (default 30
  frames ≈ 1 s). O treino só vê janelas cheias; uma janela curta, como a do
  início de um track, está fora da distribuição e fazia o modelo disparar
  no começo de todo track.
- **Filtro de custo:** o modelo custa ~6 ms por janela, contra ~1 ms da
  regra. No release o punho está acima da linha dos ombros; uma janela em
  que isso não acontece em nenhum frame recebe score 0 sem passar pelo
  modelo. O treino imprime quantos arremessos rotulados o filtro
  descartaria. Se não for zero, desligue com `min_wrist_height=None`.
- **Fallback:** `create_shooting_state_manager()` usa o modelo se
  `models/shooting/shot_gbm.joblib` existir e for compatível. Caso
  contrário, usa a regra com os parâmetros de sempre (24 / 0.6 / 0.35). Um
  frame isolado de track sem ID sempre usa a regra.

### Treino e produção veem as mesmas janelas

Detectar, rastrear e estimar pose é caro, então roda **uma vez por vídeo**
e fica em cache (`data/shooting/tracks/<jogo>.npz`). Mineração, treino e
avaliação fazem *replay* do cache pelo **próprio `ShootingDetectionStep`**,
trocando o `PoseEstimator` por um `CachedPoseEstimator`. Janela, padding,
altura mínima do crop, descarte de tracks e histerese são literalmente o
código de produção. Um teste garante que o replay reproduz, score a score,
o pipeline ao vivo.

O replay em si também é caro (pose, janela e features em Python, jogador a
jogador), e nada disso depende do modelo. Por isso ele roda **uma vez por
jogo e por janela** e fica em `data/shooting/window_cache/`
(`src/actions/shot_dataset/window_cache.py`). Depois disso, pontuar um
modelo é uma previsão em lote: a escolha do limiar no treino, a avaliação e
o contexto do rebote passam de minutos para segundos por jogo. O resultado
é idêntico ao do replay (há testes comparando score a score). O cache se
refaz sozinho quando o `.npz` do jogo, a janela ou as features mudam, e
`--workers N` monta o de vários jogos em paralelo (padrão 2; use 1 se a
memória estiver curta).

## Passo a passo

Pré-requisitos: `uv sync`, pesos do detector em
`models/detector/rfdetr-m-basketball.pth` (Drive, ver README) e os vídeos
em `videos/`. O `yolo11n-pose.pt` vai em `models/pose/`; o ultralytics
baixa sozinho se você rodar `YOLO('yolo11n-pose.pt')` dentro dessa pasta.

### 1. Extrair o cache de cada jogo

```bash
uv run python scripts/extract_shot_tracks.py \
    --video "videos/Jogo11_IMPERIAL_vs_MNC.mp4" --game-id LPB1_Jogo11 \
    --debug-video outputs/shooting/LPB1_Jogo11_ids.mp4
```

- O **`--game-id` identifica o jogo, não o arquivo.** O mesmo jogo aparece
  em várias pastas do Drive (bruto, `partidas_limpas/Dupla N`, `Limpos -
  Dupla 3`). Se cada cópia ganhar um id diferente, o split por jogo vaza.
  Padrão: `LPB<torneio>_Jogo<n>` (ex.: `LPB3_Jogo1`).
- Prefira os vídeos **limpos** (sem tempo morto): mais arremessos por
  minuto de processamento.
- Velocidade medida: ~7 fps num Apple M5 sem CUDA, ou seja, ~35 min por
  jogo de 8 min. Rode em segundo plano.
- **Vários jogos de uma vez:** `--queue fila.txt` (um `GAME_ID=VIDEO` por
  linha) ou `--job GAME_ID=VIDEO` repetido, com `--debug-dir
  outputs/shooting` para o vídeo de IDs de cada jogo. Os modelos carregam
  uma vez, jogos com cache são pulados e a tela mostra a fila, uma barra por
  jogo com fps e um resumo no fim.
- **GPU NVIDIA no Windows:** o `uv.lock` traz o torch de CPU (~2 fps num
  Ryzen 7). Para usar CUDA (~10 fps numa RTX 4050) sem mexer no lock:
  `uv pip install --reinstall torch==2.8.0 torchvision==0.23.0 --index-url
  https://download.pytorch.org/whl/cu126` e rode com `uv run --no-sync`
  (sem isso o `uv` volta o torch de CPU). A tela mostra o dispositivo usado.
- O `--debug-video` desenha os IDs de track **desta** extração. É o que você
  usa para adicionar à mão arremessos que nenhum candidato pegou (passo 3).

### 2. Definir o split por jogo e gerar candidatos

```bash
uv run python scripts/shot_dataset.py split --val-games LPB1_Jogo11 LPB3_Jogo4
uv run python scripts/shot_dataset.py mine
```

- O **split é por jogo** e fixo: `splits.json` não é regerado sem
  `--force`, e um jogo novo sem split interrompe o treino em vez de cair
  num dos lados por acidente. Sugestão: valide em jogos de torneios
  diferentes dos de treino.
- **Jogos novos num split existente:** `split --add --val-games X Y` mantém
  todos os jogos onde estão, põe X e Y na validação e os demais jogos novos
  no treino. Assim a comparação com os modelos anteriores continua valendo
  nos jogos antigos.
- O `mine` é o **pré-anotador**. Ele roda a regra sobre cada cache e cria
  candidatos de três fontes:
  - `rule`: picos do score da regra acima de 0.45, abaixo do limiar de
    produção (0.6) para ganhar recall;
  - `prior`: sequências em que o detector marcou `player-jump-shot` ou
    `player-layup-dunk`, sinal independente da pose;
  - `random`: amostras aleatórias (~2 por minuto). São os negativos
    "comuns" do treino e medem o que as outras fontes deixam passar.

  Rodar `mine` de novo só acrescenta candidatos novos, sem apagar rótulos.

### 3. Anotar

```bash
uv run python scripts/annotate_shot_clips.py --annotator seu_nome
```

Cada clipe tem ~2 s. O jogador alvo fica marcado pelos cantos amarelos,
com a quadra em volta escurecida, e aparece ampliado (e estabilizado) no
painel lateral. A linha do tempo embaixo mostra onde o alvo é detectado:
uma faixa vermelha no instante do lance indica troca de ID, ou seja, `u`.
Clique ou arraste nela para ir a um frame.

Teclas: `a` arremesso, `n` não arremesso, `e` rebote (2x, marca a posse), `u` incerto, `p` pula
(mantém o rótulo), `z` desfaz o último rótulo, `t` troca o jogador, espaço reproduz/pausa, `←` `→`
(ou `,` `.`) andam frame a frame, `-` `+` mudam a velocidade, `b` volta, `h`
abre a ajuda, `q` sai. `f`, `o` e `k` ligam e desligam o escurecimento, os
boxes dos outros jogadores e o esqueleto. Todas as teclas válidas ficam
visíveis na tela. Tudo é salvo a cada rótulo, e o terminal lista cada
rótulo com o id do clipe. Em tela pequena, use `--width 1280`.

A interface (`scripts/annotation_ui.py`) segue heurísticas de usabilidade
de Nielsen: o estado fica sempre visível (progresso, play/pausa, modo de
release em laranja, aviso a cada rótulo salvo), as opções aparecem na tela
em vez de exigir memória, e todo rótulo pode ser desfeito. O rodapé conta
o tempo de sessão e sugere uma pausa depois de 50 min, porque a qualidade
dos rótulos cai com a fadiga.

Para revisar: `--label shot` mostra só os clipes com aquele rótulo, e
`--clip <id> [<id> ...]` mostra só os clipes indicados. `--rebound-review`
mostra os clipes `n` que podem ser rebote: os que caem de 0,5 a 4 s depois
de um arremesso de outro jogador e os que receberam um falso positivo do
modelo (lidos de `outputs/shooting/error_analysis.json`).

- **Critério:** *este* jogador (caixa amarela) tenta um arremesso no
  clipe? Passe, toco e finta são `n`. Rebote (pegar a bola depois de um
  arremesso de outro jogador) é `e`, e o `e` também pede o frame da posse
  (2x, como o `a`). Para o modelo de arremesso, o rebote é um negativo igual
  ao `n`; o [detector de rebote](rebote.md) usa esse rótulo como positivo.
  Troca de ID no meio do clipe, ou jogador escondido no instante do
  arremesso, é `u`.
- **Arremesso pede o release:** o primeiro `a` pausa o vídeo. Ajuste com
  `,` e `.` até o frame em que a bola sai da mão e confirme com o tipo:
  `1` arremesso, `2` bandeja, `3` enterrada ou `l` lance livre (vai para
  `shot_type`, e o `--outcome` já abre com ele marcado). Um segundo `a`
  grava o arremesso sem tipo.
  Esse frame vira o centro do clipe: o treino ancora as janelas positivas
  nele e a avaliação mede o acerto no tempo a partir dele. Os candidatos
  `prior` e `random` não têm o centro no release, por isso a marcação
  importa.
- A origem do candidato e o score da regra ficam escondidos, para o
  pré-anotador não influenciar o rótulo.
- **Jogador errado em destaque:** se o lance é de outro jogador (ex.: quem
  pega o rebote ou quem de fato arremessa), aperte `t` e clique nele (os
  outros jogadores aparecem com box laranja e número). Ele ganha um clipe
  próprio, com a mesma janela e `source=manual`, que entra logo depois do
  atual. O clipe atual continua valendo para o jogador dele (em geral `n`).
- **Arremessos perdidos:** use a varredura do jogo inteiro (abaixo).
- Acompanhe o progresso com `uv run python scripts/shot_dataset.py status`.

### 3a. Varredura do jogo inteiro (arremessos que nenhum candidato pegou)

```bash
uv run python scripts/annotate_game_shots.py --annotator seu_nome --game LPB1_Jogo2 --video-dir videos/lpb_corte/limpas/LPB1
```

Os candidatos só cobrem o que a regra, o detector e as amostras aleatórias
acharam. No v9, o LPB1_Jogo2 (7 min) tinha 14 arremessos rotulados e
nenhum nos primeiros 2 min, com o placar em 5 a 0. A varredura passa o vídeo
inteiro com os boxes de todos os jogadores:

- `a` pausa e pede o release: ajuste com `,` `.`, **clique no arremessador**
  e confirme com `1` arremesso, `2` bandeja, `3` enterrada ou `l` lance livre
  (`a` de novo grava sem tipo).
- `e` faz o mesmo para o rebote: frame da posse, clique em quem pegou a bola,
  `e` de novo.
- Se um candidato do mesmo jogador já cobre o frame, ele é rotulado (ou
  corrigido, se era `no_shot`); se não, nasce um clipe `source=manual` de 2 s.
  A regra fica em `src/actions/shot_dataset/sweep.py`.
- Lances já rotulados aparecem na linha do tempo (verde = arremesso, azul =
  rebote) e com box colorido no jogador. Marcar um lance que já está em outro
  track a ±0,5 s mostra o aviso `duplicata?` (troca de ID).
- `j` `k` pulam 5 s, `z` desfaz, `q` sai. O ponto em que você parou fica em
  `data/shooting/sweeps.json` (vai junto no `freeze`), e a próxima sessão do
  jogo recomeça dali (`--start-s 0` volta ao início).
- Depois da varredura, o acerto/erro vai no `--outcome` como antes.

### 3b. Anotar o resultado (acerto/erro)

```bash
uv run python scripts/annotate_shot_outcomes.py --annotator seu_nome --outcome --game LPB1_Jogo1 LPB1_Jogo2
```

Passa pelos clipes `label=shot` que ainda não têm resultado e mostra de
0,3 s antes do release até 3 s depois (`--outcome-seconds`). O painel da
direita tem o **aro ampliado** em cima e o arremessador embaixo. As barras
de texto ficam fora da imagem, para o placar da transmissão continuar
visível.

| Tecla | Ação |
|---|---|
| `m` (2x) | acertou |
| `e` (2x) | errou (no modo `--outcome`, `e` é *errou*, não rebote) |
| `n` (depois do 1º `m`/`e`) | a bola não chegou ao aro (air ball, toco) |
| `u` | incerto |
| `1` | tipo: arremesso (`shot_type=jump_shot`) |
| `2` | tipo: bandeja (`shot_type=layup`) |
| `3` | tipo: enterrada (`shot_type=dunk`) |
| `l` | tipo: lance livre (`shot_type=free_throw`) |
| `k` | remarca o aro com um clique |
| `Esc` | cancela a marcação do frame do aro |
| `z` `,` `.` espaço `r` `b` `p` `q` | como na anotação de arremesso |

- **Frame do aro:** o primeiro `m`/`e` pausa. Ajuste com `,` e `.` até o
  frame em que a bola chega ao aro (entra, ou bate e sai) e aperte `m`/`e`
  de novo. Esse frame (`rim_frame`) é a âncora da avaliação de
  acerto/erro. A borda fica vermelha no release e verde no `rim_frame`.
  A ferramenta só aceita a confirmação depois de pelo menos um `,`/`.` e
  num frame depois do release. Marcado com o vídeo rodando, o frame saía
  em média 0,9 s atrasado e variava de −1 a +2,7 s.
- **Critério:** é `make` se a bola passa pela cesta. Se o aro ou a bola
  estão escondidos, ou o vídeo corta antes, é `unsure`. Na dúvida, confira
  o placar.
- **Tipo:** é obrigatório, e sem ele o resultado não é gravado. Apertar de
  novo a tecla do tipo escolhido limpa a escolha.
  - **Arremesso:** tentativa de fora, com a bola saindo da mão antes de
    chegar ao aro.
  - **Bandeja:** tentativa em movimento perto do aro, soltando a bola com a
    mão acima da cabeça, sem empurrá-la para dentro.
  - **Enterrada:** a mão leva a bola para dentro do aro.
  - **Lance livre:** arremesso da linha, com o jogo parado.
  - **Rebote:** não é tipo de arremesso. Continua sendo o rótulo `rebound`,
    dado em `annotate_shot_clips.py` (tecla `e`).
- **Arremessos já anotados:** `annotate_shot_outcomes.py --annotator <nome>
  --type-review --game X` mostra os que têm resultado e não têm tipo. Cada
  tecla de tipo grava e passa para o próximo, sem mudar o resultado.
- **Aro por jogo:** a câmera é parada e o 3x3 tem uma cesta só, então a
  posição do aro é um ponto por jogo em `data/shooting/rims.json`. Na
  primeira vez em cada jogo, a ferramenta pede um clique no centro do aro
  (`+`/`-` ajustam a largura, Enter confirma). O palpite inicial é a
  mediana das poucas detecções `rim` do cache.
- **Troca de câmera:** algumas transmissões trocam de câmera ou de zoom no
  meio do jogo (no LPB3_Jogo5b, os primeiros 18 s são mais fechados). Na
  primeira vez em cada jogo, a ferramenta acha os cortes no vídeo
  (`camera_cuts.py`, uns 40 s, guardados em `data/shooting/camera_cuts.json`)
  e pede o aro de cada trecho de câmera. No `rims.json`, o jogo vira uma
  lista de posições com `from_frame`. `k` corrige só o trecho do frame na tela.
- **Duplicatas:** se outro clipe `shot` do mesmo jogo tem o release a ±15
  frames (troca de ID no mesmo arremesso), o cabeçalho mostra
  `DUPLICATA?`. Anote os dois igual; a avaliação conta um só.
- **Auditoria de duplicatas** (`shot_dataset.py audit-duplicates`, etapa 7
  do `rotular_jogo.ps1`): lista arremessos e rebotes do mesmo jogo a até
  2 s um do outro. Caixa sobreposta na mesma pessoa sai do CSV com
  `remove-clips`; vizinho (outro jogador) pede o vídeo, e `--accept A B`
  grava o par como conferido. No rebote, a sobreposição é medida no
  instante marcado: na disputa de bola o tracker troca as caixas por alguns
  frames, e o candidato da etapa 3 pode mostrar o mesmo rebote de novo. A
  etapa 3 não filtra essas caixas: o filtro testado tirava 10 de 32
  rebotes de verdade.
- Colunas novas em `clips.csv`: `outcome` (`make`/`miss`/`unsure`/vazio),
  `rim_frame` (-1 se não marcado), `shot_type`, `outcome_annotator` e
  `outcome_at`. CSVs antigos carregam sem elas, e os rótulos de arremesso
  não mudam.
- Para revisar: `--outcome --relabel --game X`, ou `--outcome --clip <id>`.
  No fim, o terminal mostra acerto/erro/incerto/pendente e o FG% por jogo.
- O resultado só vale em clipes `shot`: se um clipe é rotulado de novo
  como não arremesso, ele perde o resultado. `shot_dataset.py status`
  mostra o resultado por jogo e se o aro já foi marcado.
- **Várias pessoas anotando:** cada uma anota numa cópia do dataset, em
  jogos diferentes. Para juntar, quem tem a cópia mais nova (do Drive) põe
  cada outra cópia em outra pasta e roda, uma de cada vez,
  `uv run python scripts/shot_dataset.py merge-outcomes --from <pasta> --dry-run`
  e, se estiver tudo certo, sem `--dry-run`. O comando acrescenta os clipes
  e os caches que faltam (jogos novos entram inteiros) e preenche só
  rótulos, resultados e tipos pendentes. Os clipes casam pela janela, ou
  por `clip_id`, ou por mesmo jogo e track com release a ±15 frames. Nada é
  sobrescrito, e as divergências aparecem como conflito. A única exceção é
  `no_shot` aqui e `rebound` lá, que vira `rebound`. Aros entram só para
  jogos que ainda não têm. Depois, inclua os jogos novos com `split --add`
  e rode `freeze` numa versão nova.

### 4. Treinar

```bash
uv run python scripts/train_shooting_model.py
```

- Usa só os jogos de **treino**. Arremessos rendem janelas terminando a
  ±3 frames do release. Clipes `no_shot` rendem janelas **ao longo do
  clipe todo**: não há arremesso em nenhum ponto dele, então as transições
  (ex.: defensor começando a levantar o braço) entram como negativos
  difíceis.
- A validação cruzada é agrupada por jogo. O **limiar de entrada da
  histerese é escolhido por evento**: cada jogo de treino é reprocessado
  inteiro com o modelo do fold que não o viu, e o limiar com maior F1 por
  evento é o escolhido (em empate, o meio da faixa). É a mesma medida da
  avaliação. Escolher pelo F1 por janela, só nos clipes candidatos, dava um
  limiar baixo demais (0,09), porque essas janelas não representam o resto
  do jogo. O exit segue a mesma razão da regra (0.35/0.6).
- O modelo final treina em todos os jogos de treino e é salvo em
  `models/shooting/shot_gbm.joblib`. Ao lado fica um `.json` com a
  impressão digital do dataset, os jogos usados e as métricas da validação
  cruzada.

### 5. Avaliar por evento (regra x modelo)

```bash
uv run python scripts/eval_shooting_events.py --sweep
```

- **Evento** = borda de subida do estado `SHOOTING` (é o que vai para o
  shotmap). Uma previsão é verdadeiro positivo se cai no **mesmo track** e
  a até 1 s de um arremesso rotulado. Cada arremesso casa com uma previsão
  só; a segunda conta como falso positivo.
- Previsões em clipes `unsure` são ignoradas. Previsões fora de qualquer
  clipe rotulado contam como **FP sem rótulo**: podem ser arremessos que
  nenhum candidato pegou. Enquanto houver FP sem rótulo, a precisão é um
  limite inferior. Feche o ciclo assim:
  ```bash
  uv run python scripts/eval_shooting_events.py --split train --export-unlabeled  # negativos para o treino
  uv run python scripts/eval_shooting_events.py --export-unlabeled                # gabarito da validação
  uv run python scripts/annotate_shot_clips.py --annotator seu_nome
  ```
  Essa rodada é parte do processo, não um detalhe. Os candidatos iniciais
  vêm da regra, então o modelo só via negativos parecidos com os da regra,
  e o gabarito só tinha os arremessos que a regra (ou o detector) achou.
  Na v1, 19 dos 86 disparos exportados eram arremessos de verdade.
- `--games` avalia só alguns jogos do split (ex.: os que já estão anotados).
- A regra é avaliada no ponto de operação de produção (24 / 0.6 / 0.35) e
  o modelo no ponto escolhido no treino. A varredura (`--sweep`) mostra as
  curvas precision/recall dos dois. O script recusa um modelo treinado com
  jogos de validação.
- Resultado em `outputs/shooting/eval_events.json`.

### 5b. Diagnosticar os erros

```bash
uv run python scripts/analyze_shooting_errors.py
```

Responde **onde** o modelo perde antes de mexer nele. Para cada arremesso
perdido, aponta a primeira causa que vale, nesta ordem:

| Causa | Significa | Onde atacar |
|---|---|---|
| `track_absent` | o track rotulado não aparece perto do release | tracker (troca de ID) |
| `small_player` | aparece, mas o crop tem menos de `min_crop_height_px` | pose / resolução |
| `short_track` | menos frames avaliados que a janela até o release | janela parcial / tracker |
| `fired_outside_tolerance` | passou do enter, mas a borda de subida caiu longe do release | histerese |
| `low_valid_pose` / `wrist_gate` | o modelo nem rodou (pose ruim, punho nunca acima do ombro) | pose / filtro |
| `low_score` | o modelo rodou e deu score abaixo do enter | features / modelo |

A coluna `outro_track` marca quando outro track disparou no mesmo lugar
(IoU ≥ 0,5), o sinal de troca de ID. Os falsos positivos são separados em
`duplicate`, `id_switch_twin` (o gêmeo de uma troca de ID), `no_shot` e
`unlabeled`, e contados pela classe do detector no disparo. No fim, sai a
importância por permutação das features nas janelas do split (queda de
average precision). Resultado em `outputs/shooting/error_analysis.json`.

### 6. Usar no pipeline

```bash
uv run python scripts/run_shooting_detection_on_video.py --input videos/x.mp4
uv run python scripts/run_shooting_detection_on_video.py --input videos/x.mp4 --shot-model none  # só a regra
```

Em código: `create_shooting_state_manager()` devolve o `ShootingStateManager`
pronto para o `ShootingDetectionStep`.

## Resultados (dataset v2, out/2026)

Treino: LPB1_Jogo1, 2, 3, 13, 15 e LPB3_Jogo1 (90 arremessos).
Validação: LPB1_Jogo4, 11, 12 e 16 (55 arremessos), nunca vistos no
treino nem na escolha do limiar. Tolerância de 1 s, mesmo track.

| Método | Ponto de operação | Precisão | Recall | F1 |
|---|---|---|---|---|
| Regra (baseline) | 24 / 0,6 / 0,35 | 0,33 | 0,25 (14/55) | 0,29 |
| Modelo v2 (4 jogos de treino) | 30 / 0,9 / 0,525 | 0,65 | 0,40 (22/55) | 0,49 |
| Modelo v3 (6 jogos de treino) | 30 / 0,9 / 0,525 | 0,70 | 0,58 (32/55) | 0,63 |
| **Modelo v3 + refratário** | 30 / 0,9 / 0,525 / 45 | **0,74** | **0,58** (32/55) | **0,65** |

- No ponto de operação, **todos os disparos dos três métodos estão
  rotulados**, então a precisão é exata.
- O **recall é relativo ao gabarito**: tudo o que alguma fonte encontrou
  (regra, prior do detector, amostras aleatórias e disparos dos modelos) e
  foi conferido à mão. Um arremesso que nenhuma fonte pegou não entra.
- Na varredura de limiares (`--sweep`), o v3 vence em todos os pontos:
  com a precisão da regra (~0,3), ele acha 76% dos arremessos, contra 25%.
- Histórico: o v1 (treinado só com candidatos da regra) disparava muito em
  trechos que nunca tinha visto. A rodada de "ensinar com os erros" (v2) e
  mais 2 jogos de treino (v3) é que levaram ao resultado acima.
- **Refratário (out/2026).** Depois que um track sai do estado de
  arremesso, ele não dispara de novo por 45 frames (~1,5 s;
  `refractory_frames` no `ShootingStateManager` e no `detect_events`).
  O score oscila em volta do limiar no fim do arremesso e gerava um
  segundo evento: o refratário tirou os 3 falsos positivos duplicados
  da validação sem perder nenhum acerto. O valor fica salvo no bundle
  (`refractory_frames`) e `train_shooting_model.py --refractory` o
  ajusta; bundles antigos carregam com 0.
- O v3 + refratário é o `models/shooting/shot_gbm.joblib` (padrão do
  pipeline). Os arquivos `_v0` a `_v3` ficam ao lado para comparação.
- Limitação: todos os jogos de validação são 360p do mesmo torneio. Para
  medir a generalização, inclua jogos de outros torneios e em 720p.

## Versionamento do dataset (fora do git)

`data/`, `models/` e `videos/` estão no `.gitignore` (regra do README).
Para congelar uma versão:

```bash
uv run python scripts/shot_dataset.py freeze --version v1
```

Isso grava `data/shooting/MANIFEST.json` com o sha256 de cada arquivo, os
rótulos por jogo e o commit do código. Suba a pasta `data/shooting/`
inteira para o Drive do projeto em `datasets/shooting/v1/`. Para
reproduzir, baixe a pasta de volta para `data/shooting/` e confira os
hashes contra o manifesto. Cada modelo guarda a impressão digital do
dataset em que foi treinado (`dataset_fingerprint` no `.json` ao lado do
`.joblib`).

## Achados durante a implementação

- **Ids de classe do RF-DETR estavam deslocados.** O checkpoint
  `rfdetr-m-basketball.pth` tem 10 classes indexadas a partir de 1 (0 é a
  supercategoria do export COCO do Roboflow) e não tem `player-box-out`.
  Já o `classes.py` segue o dataset de 11 classes indexado a partir de 0.
  Com isso, `player-in-possession` era lido como `player-jump-shot` (e
  entrava no prior de arremesso da regra), e `number` era lido como
  `player`. O `RFDETRDetector` agora traduz os ids pelo nome
  (`canonical_class_map`). Isso afeta qualquer código que filtre classes
  do RF-DETR, não só o arremesso.
- **Jogadores pequenos.** No vídeo 360p (LPB1_Jogo11), 50% dos boxes de
  jogador têm menos de 64 px (`min_crop_height_px`) e não são avaliados.
  No 720p (LPB3_Jogo1) são 3%. Os caches guardam a pose de todos os
  tamanhos, então dá para testar outro limiar no replay sem reextrair.
- **A regra não dispara no 360p.** No LPB1_Jogo11, o maior score da regra
  no jogo inteiro foi 0,59, abaixo do enter de produção (0,6). Em produção,
  esse jogo teria zero arremessos no shotmap.
- **Primeira mineração (set/2026).** LPB3_Jogo1 (720p, 8 min) rendeu 204
  candidatos; LPB1_Jogo11 (360p, 10,5 min) rendeu 60. A maioria dos
  candidatos da regra é jogador com braço alto sem arremessar
  (contestação, corrida, gesto), ou seja, a precisão da regra é baixa e o
  dataset terá muitos negativos difíceis. O ByteTrack fragmenta muito os
  IDs (1414 tracks de jogador em 8 min): um arremesso só é casado se o ID
  do track se mantiver no release.
- **Dependências.** `ultralytics` e `rfdetr` puxam `opencv-python` e
  `opencv-python-headless`, que brigam com o `opencv-contrib-python` pelo
  mesmo `import cv2` e quebravam o import. O `pyproject.toml` agora exclui
  os dois. O pacote `trackers`, usado pelo `RFDETRDetector`, foi adicionado.
- **Filtro de quadra (medido em 2026-11-22, ainda não integrado).** O cache
  do arremesso guarda todo mundo que o detector vê; o `main_3x3.py` descarta
  quem tem o pé fora da área de jogo (`CourtFilterStep`).
  `scripts/measure_court_filter.py` mede o efeito nos 3 jogos com calibração
  (modelo `shot_atual`, margem 0,5 m):

  | Jogo | Detecções fora | Rotulados fora | FP do modelo fora | Acertos fora |
  |---|---|---|---|---|
  | LPB3_Jogo8 (treino) | 46% | 0/33 | 5/22 | 0/29 |
  | PAU3x3_Etapa2 (teste) | 3,5% | 0/35 | 0/45 | 0/12 |
  | PAU3x3_Final (teste) | 0,2% | 0/15 | 0/27 | 0/6 |

  Nenhum lance rotulado cai fora, então o filtro não corta arremesso. Nas
  câmeras da LPB (aberta, com torcida e a outra meia quadra) quase metade das
  detecções está fora e um quarto dos falsos positivos também; nas do
  Paulista (fechada) não muda nada. Falta medir nos jogos de validação da
  LPB, que ainda não têm calibração.

## Próximos passos e alternativas

- **Modelo temporal (1D-CNN/LSTM sobre a sequência de keypoints).** Vale
  testar se o GBM saturar com o dataset maior. O cache e o replay já
  entregam as janelas brutas (`ReplayResult.windows`); falta só o modelo.
  Critério para adotar: ganho de F1 por evento no mesmo split de
  validação.
- **Features da bola: testadas e não adotadas (out/2026).** Distância
  bola–punho (série com as 6 estatísticas), fração de frames com bola
  perto do punho, altura da bola, confiança dos keypoints do braço e
  altura do outro punho (47 features). No cache, perto do release a bola
  fica a 0,82 torso do punho nos arremessos contra 3,38 nos `no_shot`, e
  as features da bola viraram a 2ª e a 4ª mais importantes. Na validação
  os `no_shot` caíram de 11 para 3, mas o limiar escolhido no treino subiu
  para 0,95 e o recall caiu (28/55): F1 0,615 contra 0,653 do v3 +
  refratário. Vale retestar com mais jogos de treino ou com uma escolha de
  limiar mais estável. A bola só é detectada em ~9% dos frames no 360p
  (19% no 720p).
- **Bola e aro do RF-DETR para acerto/erro (out/2026).** Rodei o detector
  com `conf 0.05` em release → release + 3 s nos 18 arremessos do
  LPB1_Jogo4 (1620 frames): `ball-in-basket` aparece, mas **nunca passa
  de 0,22** de confiança (50 detecções ≥ 0,1 e 1 ≥ 0,2). Os `rim` ficam em
  366 ≥ 0,1 e 24 ≥ 0,3, e em 5 dos 18 arremessos a confiança máxima do aro
  não passa de 0,1. Com isso a regra "ball-in-basket perto do aro" não
  tem sinal neste detector. A posição do aro passou a ser marcada à mão
  por jogo (`rims.json`, ver 3b), e a bola (579 detecções ≥ 0,3 nos 1620
  frames) é o sinal disponível.
- **Aro como feature: indisponível no cache.** O RF-DETR quase nunca
  detecta o aro com `--conf 0.5` (12 detecções num jogo inteiro). Exigiria
  reextrair os vídeos com outro limiar ou marcar o aro à mão.
- **Posse de bola como feature.** O detector tem `player-in-possession`,
  e quem arremessa quase sempre estava com a bola no instante anterior.
  Seria uma mudança pequena no prior do `ShootingStateManager`: guardar a
  classe em vez de um booleano.
- **Action recognition pré-treinado** (ex.: VideoMAE/X3D no Kinetics-400,
  que tem as classes *shooting basketball* e *dribbling basketball*). Não
  foi adotado agora por três motivos: roda por jogador e por janela sobre
  crops de ~100 px (muito abaixo da resolução de treino desses modelos),
  exige GPU para ficar em tempo razoável, e não reaproveita a pose que o
  pipeline já extrai. Se for testado, entra como mais um
  `BaseShootingClassifier` e é comparado com o mesmo
  `eval_shooting_events.py`.
