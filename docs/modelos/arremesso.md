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
- O **teste** (`"test"` no `splits.json`) é o conjunto final: fica fora do
  treino, da validação cruzada e de qualquer ajuste, e é olhado só para o
  número final. O `split` não sorteia nem mexe nele; para incluir um jogo,
  edite o `splits.json` à mão. Hoje: LPB3_Jogo6b, LPB3_Jogo7 e os dois
  cortes do Paulista (`PAU3x3_Etapa2`, `PAU3x3_Final`), o único torneio
  com outra câmera, quadra e resolução (720p).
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

### 5c. Acerto/erro: cache de bola e avaliação

```bash
uv run python scripts/extract_ball_windows.py      # cache de bola e aro (incremental)
uv run python scripts/eval_shot_outcome.py         # regras x GBM no split por jogo
```

- **Cache de bola e aro** (`data/shooting/ball/<jogo>.npz`): roda o RF-DETR
  de novo com `--conf 0.05`, só de release − 0,3 s a release + 3 s de cada
  clipe `shot`, e guarda `ball`, `ball-in-basket` e `rim`. São ~1,4 min
  por jogo, contra ~35 min da extração completa. Fica separado de
  `tracks/` para não invalidar os caches de jogador. É incremental: depois
  de anotar mais arremessos, rode de novo e só as janelas novas são
  processadas.
- **Bolas paradas são descartadas:** com limiar baixo, o detector acha
  "bolas" fixas no cenário. No LPB1_Jogo4 há uma logo abaixo do centro do
  aro (a rede) em 19% dos frames, o que fazia qualquer regra de "bola
  abaixo do aro" disparar. Dentro da janela de cada arremesso, uma bola
  que aparece no mesmo lugar (±0,3 largura) por 1/3 s ou mais é ignorada.
- **Coordenadas do aro:** a bola é medida em relação ao aro de
  `rims.json`, em larguras de aro, com escala fixa de 1/18 da altura do
  frame (20 px no 360p). A largura marcada à mão varia de 13 a 20 px para
  o mesmo aro e não é usada como escala.
- **Métodos** (`src/actions/shot_dataset/outcome.py`):
  - *Regra ball-in-basket* (a proposta da issue): acerto se aparece
    `ball-in-basket` com conf ≥ X a até 2 larguras do aro depois do
    release.
  - *Regra da trajetória*: acerto se a bola aparece acima do aro e, até
    `max_gap_s` depois, abaixo dele com `|dx|` ≤ `half_width`.
  - *GBM* (`HistGradientBoostingClassifier` raso, profundidade 2, limiar
    fixo 0,5 com `class_weight="balanced"`) com 15 features da janela:
    fração de frames com bola, perto do aro, menor distância, passagem de
    cima para baixo, frames abaixo/acima do aro, movimento depois da menor
    distância, `ball-in-basket` e visibilidade do aro.
- **Sem vazamento:** os parâmetros das regras (X, `min_conf`,
  `half_width`, `max_gap_s`) são escolhidos só nos jogos de treino, e o
  GBM é treinado só no treino. A validação só mede. `unsure` fica de fora, e o mesmo arremesso em dois tracks
  conta uma vez. Os lances livres são reportados à parte.
- Resultado em `outputs/shooting/eval_outcome.json`, com a varredura de X
  da regra ball-in-basket na validação. `--save-model` grava o GBM.

### 5d. Acerto/erro pelo movimento da rede

```bash
uv run python scripts/shot_dataset.py outcome-features \
    --video LPB1_Jogo15=outputs/shooting/Jogo15_realinhado.mp4
uv run python scripts/eval_outcome_rule.py --sweep
```

A regra proposta na task, `ball-in-basket` perto do aro, não tem sinal
(ver 5c). O cache de tracks só guarda detecções com confiança ≥ 0,5, e a bola aparece
em ~10% dos frames pós-release, só ~2 vezes perto do aro: "cruzou o aro de
cima para baixo" aparece em 6 de 37 acertos e em 7 de 84 erros. A regra
usa os pixels: a câmera é parada e o aro está em `rims.json`, e quando a
bola entra, a rede balança.

- Código em `src/actions/shot_dataset/net_motion.py`.
- `outcome-features` lê, para cada arremesso, do release até release + 3 s,
  e mede o fluxo óptico na rede (`flow_peak`, `flow_active`, ver os
  resultados) e a diferença média entre frames numa caixa sobre a rede (0,2 a 1,3
  larguras de aro abaixo do centro) e numa caixa de controle ao lado do aro.
  Grava `data/shooting/outcome_features.csv`, que vai para o Drive: quem
  não tem os vídeos consegue avaliar e treinar. Jogos sem vídeo são pulados
  e as linhas de outros jogos ficam, então cada pessoa roda nos vídeos que
  tem.
- O comando recusa um vídeo com número de frames diferente do cache (outra
  versão, com outros cortes, desalinha tudo sem dar erro). Para esses
  jogos, passe a versão realinhada com `--video JOGO=caminho`.
- `eval_outcome_rule.py` escolhe o limiar de `net_peak` no treino (maior
  acurácia balanceada) e mede na validação: acurácia, F1 de make, matriz de
  confusão e FG% real x previsto por jogo, sem os `unsure`. Resultado em
  `outputs/shooting/eval_outcome_rule.json`.

Primeiro resultado (v4, só os jogos com vídeo: treino 13, 14 e 15 com 22
arremessos; validação 11, 12 e 16 com 32): limiar 8,35, **acurácia 0,81,
F1 de make 0,70**, FG% previsto 31% contra 31% real. Os acertos perdidos
ficaram logo abaixo do limiar (7,7–7,9); os falsos acertos têm pico alto
(9–14), provavelmente bola que bate no aro e mexe a rede. O treino tem só
5 acertos, então o limiar ainda é instável: faltam os jogos 1–4.

### 6. Usar no pipeline

```bash
uv run python scripts/run_shooting_detection_on_video.py --input videos/x.mp4
uv run python scripts/run_shooting_detection_on_video.py --input videos/x.mp4 --shot-model none  # só a regra
```

Em código: `create_shooting_state_manager()` devolve o `ShootingStateManager`
pronto para o `ShootingDetectionStep`.

O `main_3x3.py` usa o mesmo modelo (`--shot-model`, padrão o v6). No fim do
vídeo, `src/actions/shot_outcome.py` faz com cada arremesso o que o
`predict_shot_outcomes.py` faz no dataset: acha a bola com limiar 0,05 na
janela do arremesso, descarta o evento se a bola não chega perto do aro e
passa bola + rede pelo GBM de acerto/erro, que preenche `shots[].result`.
Os quadros são reduzidos a 360p, a resolução em que as features foram
medidas. Precisa de três coisas; sem qualquer uma, `result` fica `null`:

1. o aro marcado na calibração (`calibrate_3x3_court.py`, tecla `a`: borda
   esquerda e borda direita);
2. `models/shooting/outcome_gbm.joblib`;
3. `models/shooting/outcome_params.json`, com a diferença release - evento e
   o corte da bola medidos no treino para o detector em uso. Gere com
   `predict_shot_outcomes.py --save-params models/shooting/outcome_params.json`
   e refaça sempre que trocar o modelo de arremesso.

O vídeo anotado é gravado antes dessa etapa, então o minimapa dele ainda
mostra os eventos que a checagem da bola tira; o shotmap e o `results.json`,
não.

## Resultados (dataset v2, out/2026)

Treino: LPB1_Jogo1, 2, 3, 13, 15 e LPB3_Jogo1 (90 arremessos).
Validação: LPB1_Jogo4, 11, 12 e 16 (55 arremessos), nunca vistos no
treino nem na escolha do limiar. Tolerância de 1 s, mesmo track.

| Método | Ponto de operação | Precisão | Recall | F1 |
|---|---|---|---|---|
| Regra (baseline) | 24 / 0,6 / 0,35 | 0,33 | 0,25 (14/55) | 0,29 |
| Modelo v2 (4 jogos de treino) | 30 / 0,9 / 0,525 | 0,65 | 0,40 (22/55) | 0,49 |
| Modelo v3 (6 jogos de treino) | 30 / 0,9 / 0,525 | 0,70 | 0,58 (32/55) | 0,63 |
| Modelo v3 + refratário | 30 / 0,9 / 0,525 / 45 | 0,74 | 0,58 (32/55) | 0,65 |
| Modelo v5 (10 jogos de treino) | 30 / 0,95 / 0,554 / 45 | 0,70 | 0,42 (23/55) | 0,52 |
| **Modelo v6 (CNN + GBM, 6 jogos)** | 30 / 0,8 / 0,467 / 45 | **0,69** | **0,62** (34/55) | **0,65** |

- **v6 (out/2026), em produção.** Média das probabilidades de dois
  modelos (`BlendedShootingModel`, peso 0,5): o GBM de sempre, sem
  `early_stopping` (determinístico), e uma 1D-CNN que vê a janela inteira,
  frame a frame (`temporal_features.window_tensor`: 50 canais com pose
  normalizada pelo torso, ângulos e o deslocamento do corpo, o salto). Treino
  nos mesmos 6 jogos do v3; o limiar sai da CV por evento (GroupKFold por
  jogo). No mesmo protocolo com 3 seeds: CV por evento 0,49 ± 0,01 (o GBM
  estável sozinho dá 0,37) e validação 0,64 ± 0,01. O F1 na validação
  empata com o v3, mas o 0,65 do v3 foi sorte do `early_stopping`
  (retreinado de forma estável ele dá ~0,57); o v6 é estável e acha mais
  arremessos. Há 8 FP sem rótulo no ponto de operação: a precisão é limite
  inferior (`eval_shooting_events.py --export-unlabeled` e anote).
  Treino e experimentos: `scripts/shooting_temporal.py` (`run` e `save`),
  sobre os caches de features e sequências (`data/shooting/features/`,
  `data/shooting/sequences/`). A inferência usa torch (GPU se houver) só
  nas janelas que passam no filtro do punho.
- A meta de F1 ≥ 0,70 não foi atingida: nenhuma variação (peso do blend,
  ensemble de CNNs, mais épocas, rede mais larga, dropout) passou de ~0,65.
  Os 4 jogos novos pioram a validação com qualquer modelo (0,64 → 0,56),
  o que sugere diferença de critério de rótulo entre anotadores. Próximos
  passos: alinhar o critério e anotar validação de outros torneios.

- **v5 (out/2026), não adotado.** Treinado com todas as anotações: os 6
  jogos do v3 mais LPB1_Jogo5, 7, 8 e 9 (130 arremessos). Ficou abaixo do
  v3, e não é só o limiar: com enter 0,9 ele acerta 30, mas os FP sobem
  de 10 para 32. O retreino com os **mesmos** 6 jogos do v3, mudando só a
  ordem das janelas, dá F1 0,55 a 0,58: com mais de 10 000 janelas o
  `HistGradientBoostingClassifier` liga o `early_stopping` e separa 10% das
  janelas, e quais 10% depende da ordem. Antes de comparar versões, fixe
  `early_stopping` e meça a variância com várias seeds. A análise completa
  está em `notebooks/arremesso_evolucao.ipynb` (curva de aprendizado em
  `scripts/shooting_learning_curve.py`).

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
- O v6 é o `models/shooting/shot_gbm.joblib` (padrão do pipeline). Os
  arquivos `_v3` a `_v6` ficam ao lado para comparação (o v3 + refratário
  é o `shot_gbm_v3.joblib`).
- **Nomes:** os dois itens abaixo são do João Sampaio e foram numerados
  antes de ele ver os modelos do Carlos. O "v4 do João" e o "v5 do João"
  **não** são os modelos do Carlos com o mesmo número. Para um arquivo não
  sobrescrever o outro, eles ficam em `shot_gbm_joao_v4.joblib` e
  `shot_gbm_joao_v5.joblib` (`verify_shot_events.py joao_v4 joao_v5`).
  Quando o texto do João diz que "o v3 continua o padrão", ele compara só
  com os modelos dele; o padrão do pipeline é o v6.
- **v4 do João (out/2026, 10 jogos de treino: + LPB3_Jogo5a, 5b, 6a e 8).**
  Validação cruzada por janela: AUC 0,90 → 0,94, precisão média
  0,48 → 0,60. Na validação, por evento: F1 0,644 (P ≥ 0,60, R 0,69;
  38 TP, 25 FP, dos quais 10 sem rótulo) contra 0,653 do v3 (P 0,74,
  R 0,58). Acha 6 arremessos a mais. A precisão é um limite inferior até
  os 10 disparos sem rótulo serem anotados (exportados com
  `--export-unlabeled`). Algumas bandejas desses jogos foram rotuladas
  como `no_shot` e serão revisadas. Por isso o v4 do João fica em
  `shot_gbm_joao_v4.joblib` e não substitui o padrão.
- **v5 do João (out/2026, depois da revisão das bandejas: ~30 `no_shot` viraram
  `shot`).** Pior que o v3. O limiar escolhido por evento no treino subiu
  para 0,95 (F1 fora da amostra 0,43, recall 0,33), e na validação ficou
  em F1 0,533 (P 0,77, R 0,41) contra 0,647 do v3 (P 0,77, R 0,56; a
  validação agora tem 59 arremessos). As bandejas são arremessos de pose
  diferente (corrida, um braço só), e o GBM de janela parece pagar por
  misturá-las com o arremesso parado. Entre os modelos do João, o v3 continua o melhor.
- Limitação: todos os jogos de validação são 360p do mesmo torneio. Para
  medir a generalização, inclua jogos de outros torneios e em 720p.

## Resultados de acerto/erro (dataset v7, out/2026)

Validação: LPB1_Jogo4, 11, 12 e 16, com 51 arremessos (35% acertos;
`unsure` fora, duplicatas contadas uma vez). Treino: os outros 7 jogos,
com 94 arremessos, incluindo o LPB3_Jogo1 (720p).

| Método | Acurácia | F1 make | Precisão | Recall | Confusão [[VN FP] [FN VP]] |
|---|---|---|---|---|---|
| Sempre erro (referência) | 0,65 | 0 | – | 0 | [[33, 0], [18, 0]] |
| Regra ball-in-basket (X = 0,1) | 0,65 | 0,10 | 0,50 | 0,06 | [[32, 1], [17, 1]] |
| Regra da trajetória | 0,69 | 0,62 | 0,54 | 0,72 | [[22, 11], [5, 13]] |
| Regra da rede (Pedro, 5d; limiar 8,22) | 0,82 | 0,74 | 0,76 | 0,72 | [[29, 4], [5, 13]] |
| GBM só bola | 0,84 | 0,79 | 0,75 | 0,83 | [[28, 5], [3, 15]] |
| GBM bola + rede | 0,88 | 0,84 | 0,80 | 0,89 | [[29, 4], [2, 16]] |
| **GBM bola + rede + fluxo** | **0,92** | **0,90** | 0,82 | 1,00 | [[29, 4], [0, 18]] |

| FG% por jogo | Real | Regra da trajetória | Regra da rede | GBM bola + rede + fluxo |
|---|---|---|---|---|
| LPB1_Jogo11 (9 arremessos) | 11% | 22% | 0% | 11% |
| LPB1_Jogo12 (16) | 50% | 56% | 56% | 62% |
| LPB1_Jogo16 (9) | 56% | 56% | 56% | 67% |
| LPB1_Jogo4 (17) | 24% | 47% | 18% | 29% |

- A **regra da issue** (`ball-in-basket` perto do aro) não funciona
  com este detector: a classe quase nunca passa de 0,2 de confiança e
  pega 1 dos 18 acertos.
- **Os dois sinais se completam.** A regra da rede (Pedro) é um limiar
  só, escolhido no treino, sem nenhum ajuste olhando a validação: é o
  baseline mais confiável. O GBM com as 15 features da bola e as 4 da
  rede (`net_peak`, `net_active`, `control_peak`, `peak_offset`) sobe a
  AUC para 0,80 fora da amostra no treino e 0,94 na validação. Os erros
  da regra da rede que viram cesta têm pico alto (9–14): bola que bate no
  aro e mexe a rede, que a trajetória da bola ajuda a separar.
- **Fluxo óptico na rede (out/2026).** O fluxo (Farneback) na caixa da
  rede, com o recorte ampliado 4x, não mede a direção (no 360p a rede tem
  ~20 px e pouca textura: a velocidade vertical média fica perto de zero
  nas cestas e nos erros), mas mede **quanto tempo a rede balança**
  (`flow_active`: 18 frames na mediana das cestas contra 13 nos erros) e
  o pico (`flow_peak`). As duas entram no `outcome_features.csv` e no
  GBM: AUC fora da amostra no treino 0,80 → 0,85, e na validação 0,88 →
  0,92 (todas as 18 cestas encontradas; os 4 erros vistos como cesta são
  os mesmos). As features foram definidas antes de olhar os resultados e
  comparadas só no treino; a validação foi vista uma vez no protótipo e
  uma vez no código final, sem ajuste entre as duas.
- O **GBM bola + rede + fluxo** é o `models/shooting/outcome_gbm.joblib`,
  retreinado em out/2026 com os 4 jogos LPB3 novos e as bandejas
  revisadas (204 arremessos de treino). Na validação, agora com 55
  arremessos, dá 0,91 (F1 0,88; [[32, 4], [1, 18]]). Com tão poucos
  arremessos, ±0,1 é ruído. A estimativa que vale é a da validação
  cruzada abaixo.
- **Como o GBM foi escolhido:** o limiar escolhido pelo F1 fora da
  amostra caía em ~0,1 e quase tudo virava acerto (acurácia 0,59). Com
  ~100 arremessos, fixar 0,5 e usar profundidade 2 (melhor AUC fora da
  amostra no treino) foi mais estável. Nessa exploração a AUC da
  validação também foi vista, então leia o 0,84 como um pouco otimista.
- **Incerteza:** com 51 arremessos, ±0,1 de acurácia é ruído. O teste no
  Paulista (abaixo) é a primeira medida em outro torneio.
- Relatório completo em `outputs/shooting/eval_outcome.json`; figuras em
  `outputs/shooting/AAacerto_*.png` (`scripts/plot_shooting_figures.py`).

### Checagem da bola nos disparos do detector

```bash
uv run python scripts/verify_shot_events.py
```

Um arremesso leva a bola até o aro (a não ser air ball e toco), e passe,
drible e finta não. Para cada disparo do detector, mede a menor distância
bola-aro nos 3 s seguintes e descarta o disparo se ela passar de 2,2
larguras do aro. O corte mantém 97% dos 226 arremessos de treino e foi
escolhido só neles. Na validação (59 arremessos, depois da revisão das
bandejas):

| Detector | Precisão | Recall | F1 |
|---|---|---|---|
| v3 | 0,77 → 0,91 | 0,56 → 0,54 | 0,647 → 0,681 |
| v5 do João | 0,77 → 0,84 | 0,41 → 0,36 | 0,533 → 0,500 |

No v3, os falsos positivos caem de 10 para 3, ao custo de 1 acerto. Antes
da revisão, com 2,3 larguras, o v4 do João ia de 0,644 para 0,693. A checagem
está ligada no
`predict_shot_outcomes.py` (`--no-ball-check` desliga).

### De ponta a ponta, sem anotação (validação)

```bash
uv run python scripts/predict_shot_outcomes.py
```

Com o detector v3, o refratário, a checagem da bola e o GBM de
acerto/erro, nos 4 jogos de validação (55 arremessos rotulados, depois da
revisão das bandejas):

| Jogo | Arremessos reais | Disparos (antes da checagem) | Verdadeiros | FG% real | FG% previsto |
|---|---|---|---|---|---|
| LPB1_Jogo11 | 11 | 6 (7) | 5 | 9% | 0% |
| LPB1_Jogo12 | 16 | 10 (13) | 10 | 50% | 70% |
| LPB1_Jogo16 | 11 | 7 (8) | 5 | 55% | 57% |
| LPB1_Jogo4 | 17 | 12 (15) | 12 | 24% | 33% |
| **Total** | **55** | **35 (43)** | **32** | **35%** | **43%** |

O detector acha 32 dos 55 arremessos, com 3 disparos falsos. Nos 32
arremessos detectados, o acerto/erro acerta 88%. O FG% previsto fica 8
pontos acima do real: o modelo prevê mais cestas do que houve, sobretudo
no LPB1_Jogo12 (70% contra 50%). A maior perda está no recall do detector, não no
acerto/erro. Antes da revisão das bandejas, o total era 35% real contra
38% previsto. Relatório em `outputs/shooting/predict_outcomes.json`.

### Teste final (LPB3_Jogo6b e LPB3_Jogo7)

```bash
uv run python scripts/eval_shot_outcome.py --final-test
```

Treina em treino + validação (15 jogos) e mede uma vez nos jogos de
teste (`outputs/shooting/eval_outcome_test.json`). Nada é escolhido
olhando o teste. Só rode com o modelo e os rótulos fechados.

**Resultado (out/2026, medido uma vez):** 33 arremessos (61% acertos;
`unsure` fora, duplicatas contadas uma vez), modelo treinado nos 259
arremessos de treino + validação.

| Método | Acurácia [IC 95%] | F1 make | Precisão | Recall | Confusão [[VN FP] [FN VP]] |
|---|---|---|---|---|---|
| Sempre erro | 0,39 | 0 | – | 0 | [[13, 0], [20, 0]] |
| Regra ball-in-basket | 0,42 | 0,10 | 1,00 | 0,05 | [[13, 0], [19, 1]] |
| Regra da trajetória | 0,64 | 0,62 | 0,83 | 0,50 | [[11, 2], [10, 10]] |
| Regra da rede | 0,82 [0,66–0,91] | 0,86 | 0,82 | 0,90 | [[9, 4], [2, 18]] |
| GBM bola | 0,85 [0,69–0,93] | 0,86 | 0,94 | 0,80 | [[12, 1], [4, 16]] |
| **GBM bola + rede + fluxo** | **0,91 [0,76–0,97]** | **0,92** | 0,95 | 0,90 | [[12, 1], [2, 18]] |

AUC 0,95. FG% por jogo: LPB3_Jogo6b real 58% contra 50% previsto (12
arremessos); LPB3_Jogo7 real 62% contra 62% previsto (21). O intervalo é
de Wilson por arremesso (com 2 jogos, não dá para sortear jogos). Nos
jogos de teste, a maioria dos arremessos é cesta (61%, contra 39% no
resto), e o modelo, treinado com mais erros que cestas, continuou bem: a
ordem dos métodos e o nível do GBM batem com a validação cruzada
(0,85 [0,81–0,91]). O teste final está consumido: mudanças daqui em
diante precisam de jogos de teste novos.

### Validação cruzada por jogo (15 jogos, 259 arremessos)

```bash
uv run python scripts/cv_shot_outcome.py
```

Cada um dos 15 jogos de treino e validação é testado uma vez com o modelo
treinado nos outros 14 (as regras escolhem os parâmetros em cada rodada
só no treino). O intervalo de 95% vem de sortear jogos inteiros (bootstrap
por jogo). É a estimativa mais confiável: usa 259 arremessos, não 55, e
não depende da validação que já foi vista várias vezes. Os jogos de teste
final (LPB3_Jogo6b e LPB3_Jogo7) ficam de fora.

| Método | Acurácia [IC 95%] | F1 make [IC 95%] |
|---|---|---|
| Sempre erro | 0,61 [0,54–0,67] | 0 |
| Regra da trajetória | 0,69 [0,63–0,74] | 0,52 [0,43–0,59] |
| Regra da rede | 0,77 [0,72–0,82] | 0,75 [0,71–0,78] |
| GBM bola | 0,78 [0,74–0,81] | 0,73 [0,68–0,77] |
| **GBM bola + rede + fluxo** | **0,85 [0,81–0,91]** | **0,83 [0,78–0,89]** |

AUC do GBM bola + rede + fluxo: 0,93. Por jogo, a acurácia dele vai de
0,69 (LPB1_Jogo2) a 1,00. O número para apresentar é 0,85. Na validação
fixa (55 arremessos), o modelo salvo dá 0,91 (F1 0,88;
[[32, 4], [1, 18]]).

**Os 4 jogos novos (LPB3_Jogo5a, 5b, 6a e 8) são mais difíceis que os
11 anteriores.** Com 11 jogos, a validação cruzada dava 0,86 [0,82–0,90]
em 145 arremessos. Com 15, antes da revisão das bandejas, deu 0,84; nos
mesmos 11 jogos antigos, o modelo treinado com os outros 14 subia para
0,876, então mais dados ajudaram. Depois da revisão: 5a 0,81, 5b 0,80,
6a 1,00, 8 0,73 (era 0,61, com 15 bandejas a mais). No LPB3_Jogo8, a
câmera vê a cesta quase de lado, contra a tabela branca e a arquibancada,
e a rede quase não aparece. A regra da rede acerta 0,63 ali (antes da
revisão, a mediana de `net_peak` era 12,8 nas cestas contra 9,3 nos
erros; nos outros jogos, os erros ficam em 2–6).

**Curva de aprendizado** (GBM bola + rede + fluxo; treino com k jogos
sorteados, teste no jogo de fora; `AAacerto_curva_aprendizado.png`):

| Jogos no treino | 2 | 4 | 6 | 8 | 10 | 12 | 14 |
|---|---|---|---|---|---|---|---|
| Acurácia no jogo de fora | 0,75 | 0,81 | 0,82 | 0,85 | 0,86 | 0,86 | 0,87 |

A curva está achatando: de 10 para 14 jogos ganha ~1 ponto. Mais jogos
do mesmo tipo ajudam pouco agora. Ângulos de câmera em que a rede quase
não aparece, como no LPB3_Jogo8, pedem mais sinal da bola, não mais
dados.

### Teste no Paulista (outro torneio, out/2026)

```bash
uv run python scripts/extract_ball_windows.py --games PAU3x3_Etapa2 PAU3x3_Final
uv run python scripts/shot_dataset.py outcome-features --games PAU3x3_Etapa2 PAU3x3_Final
```

Os dois cortes do Paulista (720p, outra câmera e quadra; o `PAU3x3_Final`
tem 16,5% dos frames congelados) estão no conjunto de teste. São 29
arremessos anotados: 6 cestas, 22 erros e 1 `unsure` (fora da conta).
A regra da rede foi aplicada com o limiar do treino na LPB (8,22), sem
nenhum ajuste:

| Jogo | Arremessos | Acertos da regra | Cestas achadas | Erros vistos como cesta | FG% real | FG% previsto |
|---|---|---|---|---|---|---|
| PAU3x3_Etapa2 | 20 | 18 | 5/5 | 2 | 25% | 35% |
| PAU3x3_Final | 8 | 8 | 1/1 | 0 | 12% | 12% |
| **Total** | **28** | **26 (0,93)** | **6/6** | **2** | 21% | 29% |

- O limiar transfere da LPB (360p) para o Paulista (720p): as cestas têm
  pico de 9,8 a 18 e os erros sem contato com a rede ficam abaixo de 5,6;
  nenhum arremesso cai perto do limiar.
- Os 2 erros (`PAU3x3_Etapa2:2869:13129`, `3542:14249`, picos 13,9 e
  14,2) são o mesmo caso da LPB: bola que bate no aro e mexe a rede.
- **Incerteza:** com 6 cestas, 0,93 não é melhor que o 0,77 [0,72–0,82]
  da validação cruzada de 15 jogos (que deixa o Paulista de fora); mostra
  só que a regra não piora em outro torneio.

**GBM bola + rede + fluxo no Paulista (nov/2026, medido uma vez).** Os
dados do Paulista entraram com `juntar_paulista.py --so-paulista-no-teste`
(só o Paulista em `test` nesta rodada, para não somar com o LPB3), e o
modelo foi treinado nos 259 arremessos de treino + validação:

```bash
uv run python scripts/eval_shot_outcome.py --final-test --out outputs/shooting/eval_outcome_test_paulista.json
```

| Método | Acurácia [IC 95%] | F1 make | Confusão [[VN FP] [FN VP]] |
|---|---|---|---|
| Sempre erro | 0,79 | 0 | [[22, 0], [6, 0]] |
| Regra ball-in-basket | 0,75 | 0,63 | [[15, 7], [0, 6]] |
| Regra da trajetória | 0,79 | 0,57 | [[18, 4], [2, 4]] |
| Regra da rede (limiar 7,65 do treino) | 0,93 [0,77–0,98] | 0,86 | [[20, 2], [0, 6]] |
| GBM bola | 0,86 | 0,67 | [[20, 2], [2, 4]] |
| **GBM bola + rede + fluxo** | **0,96 [0,82–0,99]** | **0,91** | [[22, 0], [1, 5]] |

- O GBM corrige os 2 erros que a regra da rede via como cesta (bola no
  aro mexendo a rede), mas perde 1 das 6 cestas. AUC 1,00: a ordem dos
  scores separa tudo, e a cesta perdida ficou só abaixo do corte de 0,5.
- FG% por jogo: PAU3x3_Etapa2 25% real contra 20% previsto (20
  arremessos); PAU3x3_Final 12% contra 12% (8).
- O IC é de Wilson por arremesso. Com 6 cestas, 0,96 e 0,93 não se
  distinguem. O que o teste mostra é que o modelo treinado só na LPB
  (360p) **transfere para outro torneio, outra câmera e 720p** sem perder
  qualidade: fica no nível da validação cruzada (0,85 [0,81–0,91]) e do
  teste na LPB3 (0,91 [0,76–0,97]).
- Atenção à referência: aqui só 21% dos arremessos são cesta, então
  "sempre erro" já dá 0,79. O F1 de cesta (0,91) é a medida mais justa.
- O resultado do LPB3 está em `outputs/shooting/eval_outcome_test_lpb3.json`.
  Depois da rodada, o `splits.json` voltou a ter os quatro jogos em `test`.

## Tipos e enterrada (issue #33, nov/2026)

Dez jogos reanotados com o critério novo (bandeja e enterrada são
arremesso, rebote à parte, tipo em todo arremesso): LPB1_Jogo1, 4, 8, 16,
LPB2_Jogo1, 2, LPB3_Jogo3, 6a, 7 e PAU3x3_Etapa2. São 245 arremessos:
152 arremessos de média/longa distância, 55 bandejas, 32 lances livres e
**6 enterradas**. Medida por evento (mesmo track, até 1 s), com validação
deixando um jogo de fora: o modelo de cada jogo é treinado sem ele.

```bash
uv run python scripts/eval_shot_types.py --pools todos   # detecção e tipo por tipo
uv run python scripts/eval_rim_attempts.py               # detector do aro + combinação
uv run python scripts/eval_rim_attempts.py --save-model models/shooting/rim_attempt_gbm.joblib
```

| Detector | Precisão | Recall | F1 | Enterradas | Bandejas |
|---|---|---|---|---|---|
| v3 (produção), 9 jogos que ele não viu | 0,57 | 0,34 | 0,43 | 2/6 | 9/54 |
| Pose (GBM retreinado, enter 0,95) | 0,58 | 0,47 | 0,52 | 1/6 | 14/55 |
| **Pose (enter 0,97) + aro (0,5)** | **0,70** | **0,54** | **0,61** | **5/6** | **32/55** |

- **O detector de pose não vê enterrada.** O gesto é curto, debaixo do aro,
  e a pose em 360p falha ali.
- **Detector do aro.** Episódio = frames com a bola (do cache de tracks,
  conf 0,5) a até 1,5 largura de aro do aro marcado (`rims.json`). Os 2
  jogadores com o punho mais perto do aro no segundo anterior viram
  candidatos; o evento fica no frame do punho mais alto. Um GBM decide se
  o par (episódio, jogador) é arremesso. Os eventos dele entram quando não
  há evento de pose a até 1 s.
- A combinação melhora o F1 nos 10 jogos (0,39 a 0,74 por jogo). O recall
  de enterrada é 5/6 (IC 95% 0,44–0,97): com 6 casos o intervalo é largo.
- **Tipo.** Um GBM multiclasse com posição em relação ao aro, altura do
  punho, salto, deslocamento e classe do detector separa bem arremesso
  (F1 0,84) e lance livre (0,75), razoável bandeja (0,64), mas **não
  separa enterrada de bandeja** (enterrada: P 0,19, R 0,50, F1 0,27). As
  features das duas coincidem; em 360p o aro tem ~15 px e o punho não
  aparece acima dele. Juntas, "bandeja/enterrada" fica em torno de 0,75.
- Ciclo de anotação: os 68 disparos da combinação fora de qualquer clipe
  foram exportados e anotados: 29 eram arremessos (11 dos 20 do aro). Os
  números acima já são com eles.
- O limiar foi escolhido nos mesmos dados fora da amostra (como no
  treino): o número é levemente otimista.
- **Ainda não está no pipeline.** O detector do aro existe como
  avaliação e `rim_attempt_gbm.joblib`; falta um step que leia a bola e o
  aro do jogo em produção. Para separar enterrada, faltam exemplos (6) e
  resolução (720p).

### Dataset v12: 21 jogos com tipo, lance livre no detector do aro

A v12 soma os jogos da #34 (Carlos) e o LPB1_Jogo14. São 21 jogos com tipo
em todo arremesso: 485 arremessos de média/longa distância, 203 bandejas,
106 lances livres e 14 enterradas. Validação deixando um jogo de fora.

```bash
uv run python scripts/eval_shot_types.py --pools todos
uv run python scripts/eval_rim_attempts.py --rim-k 3
uv run python scripts/eval_rim_attempts.py --rim-k 3 --rim-threshold 0.7 --pose-enter 0.97 \
    --save-model models/shooting/rim_attempt_gbm.joblib
```

| Detector (21 jogos) | Precisão | Recall | F1 | Lances livres | Enterradas | Bandejas |
|---|---|---|---|---|---|---|
| Pose (enter 0,95) | 0,50 | 0,35 | 0,41 | 54/106 | 1/14 | 30/203 |
| Pose + aro da #33 (k 1,5, punho) | 0,48 | 0,44 | 0,46 | 54/106 | 9/14 | 83/203 |
| **Pose (0,97) + aro (k 3, punho + posse, 0,7)** | **0,61** | **0,45** | **0,52** | **70/106** | **10/14** | **81/203** |
| Pose (0,95) + aro (k 3, punho + posse, 0,5) | 0,46 | 0,57 | 0,51 | 81/106 | 11/14 | 101/203 |

- **A régua ficou mais dura.** Os jogos da #34 foram assistidos inteiros
  e têm à mão os arremessos que nenhum candidato achava (`source=manual`,
  ex.: 40 de 55 no LPB1_Jogo2). Nos jogos antigos só entrava o que algum
  candidato achou, e o recall saía otimista. Nos mesmos 10 jogos da #33,
  o resultado quase não mudou: F1 0,58 contra 0,61.
- **Lance livre perdia no detector do aro por dois motivos.** (1) O
  arremessador quase nunca estava entre os 2 punhos mais perto do aro (1
  de 53): quem fica perto do aro são os que esperam o rebote. Agora os
  candidatos são a união dos 2 punhos mais perto do aro com os 2
  jogadores mais perto da bola no 1,5 s antes do episódio, com a bola
  longe do aro (`ball_holders`, features `holder_rank`/`holder_dist`). (2)
  Metade dos lances livres não gerava episódio: a bola detectada passava a
  1,5–3 larguras do aro (mediana 2,1). Com `--rim-k 3` eles entram.
- **Tipo dado o arremesso.** Cinco features de "jogo parado" (movimento
  dos outros jogadores e do arremessador no 1 s antes do release, quantos
  estão perto dele) levam o lance livre de F1 0,91 para **0,94** (P 0,95,
  R 0,93). Arremesso 0,86, bandeja 0,71. Enterrada continua inseparável
  de bandeja (1 de 14): no cache, o punho de quem enterra aparece em
  mediana 2,3 larguras de aro *abaixo* do aro, ou seja, a pose se perde ali.
  Separar enterrada pede pose e bola num recorte do aro na resolução
  original, não mais features sobre o cache.
- Os limiares saem da varredura nos mesmos jogos: o número é levemente
  otimista, igual nas três linhas.

### Dataset v13: 30 jogos com tipo, candidato pelo braço erguido

A v13 junta as anotações do Pedro às da v12. São 5 jogos novos: LPB1_Jogo9,
LPB2_Jogo3, LPB2_Jogo6, LPB2_Jogo8 e LPB3_Jogo4. Há também tipos
preenchidos em jogos antigos. Ao todo são 30 jogos com tipo em todo
arremesso: 594 de média e longa distância, 252 bandejas, 129 lances livres
e 15 enterradas.

O LPB1_Jogo12 ficou com a versão do Carlos. A cópia do Pedro trazia de
volta 70 clipes do cache antigo desse jogo, e 59 deles apontam para tracks
que não existem no cache atual. O LPB1_Jogo14 ficou com a reanotação de
24/11.

```bash
uv run python scripts/eval_rim_attempts.py --rim-k 3
uv run python scripts/eval_rim_attempts.py --rim-k 3 --rim-threshold 0.7 --pose-enter 0.97 \
    --save-model models/shooting/rim_attempt_gbm.joblib
```

| Detector (30 jogos, pose 0,97 + aro 0,7) | Precisão | Recall | F1 | Lances livres | Enterradas | Bandejas | Média/longa |
|---|---|---|---|---|---|---|---|
| Candidatos punho + posse (como na v12) | 0,57 | 0,47 | 0,52 | 86/129 | 9/15 | 106/252 | 264/594 |
| **Punho + posse + braço erguido** | **0,55** | **0,52** | **0,53** | **103/129** | **9/15** | **109/252** | **289/594** |

- **Por que o lance livre ainda escapava.** 33 dos 129 lances livres
  tinham episódio no aro, mas o arremessador não estava entre os
  candidatos. O candidato por posse depende da bola detectada na mão, e no
  1,5 s antes do episódio o cache tem de 0 a 4 detecções de bola,
  geralmente longe do arremessador.
- **Candidato pelo braço erguido** (`arm_raisers`, features
  `raise_rank`/`raise_val`). Os jogadores são ordenados pelo quanto erguem
  os dois punhos acima da cabeça nos 2 s antes do episódio, e os 2
  primeiros entram como candidatos. Isso não depende da bola, e quem espera
  o rebote fica de braço baixo. Com ele, o arremessador fica fora dos
  candidatos em 5 lances livres, contra 33 antes, e em 52 arremessos de
  média e longa distância, contra 135.
- **Lances livres que faltam.** São 26: 22 não geram episódio, porque o
  cache de tracks quase não tem a bola perto do aro. O cache de bola com
  confiança baixa tem a bola, mas cobre só os frames em volta dos clipes
  rotulados. Usar esse cache na avaliação vazaria o rótulo, e em produção
  seria preciso rodar o detector de bola no jogo todo.
- **Tipo dado o arremesso.** Lance livre tem F1 0,94, arremesso 0,86,
  bandeja 0,73. Enterrada fica em 0 de 15.
- **Enterrada continua sem solução com o cache.** Um classificador
  balanceado só para enterrada × bandeja tem AUC 0,72 na validação deixando
  um jogo de fora. As features que mais ajudam são: episódio curto, poucos
  frames de bola no aro, jogador mais perto do aro na horizontal, chegada
  rápida e defensor longe. Mesmo escolhendo as features nos mesmos dados,
  o melhor ponto acha 5 de 12 enterradas ao custo de 17 bandejas trocadas.
  Com 15 exemplos, o caminho continua sendo um recorte do aro na resolução
  original, que hoje tem vídeo local para 12 das 15, e mais enterradas
  anotadas.

### Dataset v12 na cópia do Pedro: arremesso e bandeja em 25 jogos (nov/2026)

Esta é a medida feita na cópia do Pedro, antes de a v13 juntar as três
cópias. A v12 do João (seção acima, 21 jogos) é outra cópia.

Dez vídeos foram anotados com todos os tipos e unidos à v11 do Carlos:
LPB1_Jogo3, 9, 11, 13, LPB2_Jogo3, 6, 8, LPB3_Jogo1, 4 e PAU3x3_Final.
Depois vieram a auditoria de duplicatas (5 arremessos repetidos
removidos), o cache de bola e as features de acerto/erro dos jogos novos.
Os jogos novos entraram no `train`. A `val` e o `test` são os da v11.

- **v12:** 988 arremessos, 323 rebotes, 5296 negativos e 22 incertos.
- **Com tipo:** 929 arremessos: 548 arremessos (média/longa distância),
  235 bandejas, 133 lances livres e 13 enterradas.

```bash
uv run python scripts/eval_shot_types.py --pools todos \
    --group task=LPB1_Jogo3,LPB1_Jogo9,LPB1_Jogo11,LPB1_Jogo13,LPB2_Jogo3,LPB2_Jogo6,LPB2_Jogo8,LPB3_Jogo1,LPB3_Jogo4,PAU3x3_Final
uv run python scripts/eval_rim_attempts.py --group task=...   # mesmo grupo
```

Validação deixando um jogo de fora, em 25 jogos com tipo em todo
arremesso. É a mesma medida por evento da #33.

| Detector | P | R | F1 | Arremesso | Bandeja | Enterrada |
|---|---|---|---|---|---|---|
| Só pose (enter 0,95) | 0,43 | 0,38 | 0,41 | 211/479 | 38/206 | 2/5 |
| **Pose (0,95) + aro (0,5)** | **0,42** | **0,48** | **0,45** | **230/479** | **92/206** | **4/5** |

Nos 10 jogos novos, o F1 fica em 0,39 só com pose e 0,40 combinado. O
recall sobe de 0,41 para 0,47, e a precisão cai de 0,38 para 0,34.

**Ponta a ponta por tipo** (detectar e acertar o tipo), só pose, enter 0,95:

| Tipo | P | R | F1 |
|---|---|---|---|
| Arremesso | 0,40 | 0,40 | 0,40 |
| Bandeja | 0,16 | 0,13 | 0,14 |
| Lance livre | 0,84 | 0,48 | 0,61 |

**Tipo, dado o arremesso certo** (fora da amostra):

| Tipo | P | R | F1 |
|---|---|---|---|
| Arremesso | 0,90 | 0,81 | 0,86 |
| Bandeja | 0,70 | 0,83 | 0,76 |
| Lance livre | 0,88 | 0,91 | 0,90 |
| Enterrada | 0,17 | 0,40 | 0,24 |

**Comparação com a v11:** `eval_shooting_events.py` nos 5 jogos de `val`,
mesmos rótulos.

| Modelo | P | R | F1 |
|---|---|---|---|
| v11 (enter 0,9) | 0,43 | 0,24 | 0,31 |
| v12 (enter 0,95) | 0,54 | 0,24 | 0,33 |

- **O gargalo da bandeja é a detecção, não o tipo.** A pose acha 18% das
  bandejas. Com o aro, o recall de bandeja chega a 45%. Quando a bandeja
  é detectada, o tipo sai certo em 83% dos casos.
- **Por que o F1 é menor que o da #33 (0,61):** a medida agora cobre 25
  jogos em vez de 10. Entraram jogos com pose fraca (recall de pose de 9 a
  14% nos jogos da v11), e os 68 disparos fora de clipe da #33 não foram
  repetidos aqui. Os FP sem rótulo são 307 na combinação, então a precisão
  é um limite inferior.
- **Modelos salvos:** `models/shooting/shot_gbm.joblib`, treinado nos 21
  jogos de `train`, com enter 0,95 e F1 por evento de 0,41 na validação
  cruzada, e `models/shooting/rim_attempt_gbm.joblib`, treinado com 1874
  pares (episódio, jogador). Os modelos da v11 ficaram em
  `models/checkpoint_v11_antes_v12/` (fora do git).
- **Pendências:**
  - exportar e anotar os disparos sem rótulo
    (`eval_shooting_events.py --export-unlabeled`), que é o que mais deve
    mover a precisão;
  - revisar os 32 pares de `audit-duplicates` nos jogos da v11.

#### Acerto/erro na v12 (dez/2026)

```bash
uv run python scripts/eval_shot_outcome.py --save-model models/shooting/outcome_gbm.joblib
uv run python scripts/eval_shot_outcome.py --final-test --out outputs/shooting/eval_outcome_test_v12.json
```

O GBM bola + rede + fluxo foi retreinado nos 21 jogos de `train` (694
arremessos, 39% acertos). A receita é a mesma: profundidade 2, limiar
0,5 e as mesmas features. Nada foi escolhido olhando a validação ou o
teste. O modelo da v11 ficou em `models/checkpoint_v11_antes_v12/`.

**Movimento da rede incompleto.** O `outcome_features.csv` não tinha
linha para 70 arremessos. Calculei os do LPB1_Jogo16 (2) e do
PAU3x3_Etapa2 (39). Os outros 29 continuam fora de todas as medidas, porque
o vídeo do cache não está na máquina: LPB1_Jogo12 (13; o vídeo local é
outro corte, com 14971 frames contra 17161 no cache), LPB3_Jogo7 (9, no
teste), LPB1_Jogo4 (3), LPB3_Jogo6a (3) e LPB1_Jogo2 (1).

**Validação** (5 jogos, 153 arremessos, 33% acertos). Os dois GBMs foram
medidos no mesmo conjunto:

| Método | Acurácia | F1 make | Precisão | Recall | AUC | Confusão [[VN FP] [FN VP]] |
|---|---|---|---|---|---|---|
| Sempre erro | 0,67 | 0 | – | 0 | – | [[103, 0], [50, 0]] |
| Regra da rede (limiar 8,06) | 0,82 | 0,72 | 0,72 | 0,72 | – | [[89, 14], [14, 36]] |
| GBM v11 | 0,82 | 0,72 | 0,76 | 0,68 | 0,91 | [[92, 11], [16, 34]] |
| **GBM v12** | **0,86** | **0,79** | 0,76 | 0,82 | 0,91 | [[90, 13], [9, 41]] |

A AUC fora da amostra no treino é 0,93. A v12 acha mais cestas (34 →
41) com a mesma AUC. Com 153 arremessos, ±0,05 está perto do ruído.

**Teste final (dez/2026, medido uma vez).** O modelo foi treinado em
treino + validação (847 arremessos) e medido em 84 dos 93 arremessos de
`test` (46% acertos; sem os 9 do LPB3_Jogo7):

| Método | Acurácia [IC 95%] | F1 make | Precisão | Recall | Confusão [[VN FP] [FN VP]] |
|---|---|---|---|---|---|
| Sempre erro | 0,54 | 0 | – | 0 | [[45, 0], [39, 0]] |
| Regra ball-in-basket | 0,54 | 0,26 | 0,50 | 0,18 | [[38, 7], [32, 7]] |
| Regra da trajetória | 0,63 | 0,47 | 0,70 | 0,36 | [[39, 6], [25, 14]] |
| Regra da rede (limiar 7,65) | 0,88 [0,79–0,93] | 0,88 | 0,82 | 0,95 | [[37, 8], [2, 37]] |
| GBM bola | 0,82 | 0,82 | 0,76 | 0,90 | [[34, 11], [4, 35]] |
| **GBM bola + rede + fluxo** | **0,94 [0,87–0,97]** | **0,94** | 0,95 | 0,92 | [[43, 2], [3, 36]] |

AUC 0,98. Os intervalos são de Wilson por arremesso.

| FG% por jogo | Arremessos | Real | GBM |
|---|---|---|---|
| LPB3_Jogo6b | 12 | 58% | 50% |
| LPB3_Jogo7 | 21 | 62% | 62% |
| PAU3x3_Etapa2 | 43 | 42% | 42% |
| PAU3x3_Final | 8 | 12% | 12% |

- **Comparação com a v11:** nos testes anteriores, deu 0,91 [0,76–0,97]
  no LPB3 (33 arremessos) e 0,96 [0,82–0,99] no Paulista (28). Agora a
  medida cobre 84 arremessos de uma vez, com o intervalo mais estreito.
  O nível é o mesmo, sem sinal de piora.
- **O teste não é intocado:** os mesmos jogos já passaram por um
  `--final-test` em out–nov/2026. Nenhum deles entra no treino, mas
  outra rodada depois desta não vale como teste.
- O detector de arremesso não entra nesta medida: é acerto/erro dado o
  arremesso rotulado. O `rim_attempt_gbm.joblib` atual foi treinado com
  3 jogos de teste e não serve para medir nada no teste.
- Relatórios em `outputs/shooting/eval_outcome.json` (validação) e
  `outputs/shooting/eval_outcome_test_v12.json` (teste).

#### Acerto/erro na v14 (dez/2026)

```bash
uv run python scripts/eval_shot_outcome.py --save-model models/shooting/outcome_gbm.joblib   # com a v14 em data/shooting/
uv run python scripts/predict_shot_outcomes.py --games LPB1_Jogo16 --save-params models/shooting/outcome_params.json
```

O modelo foi retreinado nos 21 jogos de `train` da v14, com 640 arremessos
(39% de cestas). A receita é a da v12. LPB2_Jogo1 e LPB3_Jogo3 ficam de
fora porque não têm aro nem cache de bola.

| Validação (152 arremessos, 33% cestas) | Acurácia | F1 make | AUC | Confusão [[VN FP] [FN VP]] |
|---|---|---|---|---|
| Regra da rede (limiar 8,06) | 0,82 | 0,72 | – | [[88, 14], [14, 36]] |
| **GBM bola + rede + fluxo** | **0,85** | **0,78** | 0,91 | [[88, 14], [9, 41]] |

- **O nível é o mesmo da v12 (0,86).** As trocas de jogos no treino não
  mexeram no modelo.
- **A v14 corrige o LPB1_Jogo12.** Ele fica com a versão do Carlos, que
  tem movimento da rede em 55 dos 58 arremessos. Na cópia do Pedro, 13
  arremessos vinham do cache antigo. Ficam fora 5 arremessos sem vídeo
  local: LPB1_Jogo16 (2) e LPB1_Jogo4 (3).
- **Não houve teste na v14.** O teste foi consumido na v12.
- **Arquivos no Drive** (`datasets/shooting/v14/modelos/shooting/`):
  - `outcome_gbm_pedro_v14.joblib`;
  - `outcome_params_pedro_v14.json`, com `offset_frames` 2 (na v11 era 3)
    e `ball_check_max_dist` 20,0.
- **O offset depende do detector de arremesso.** Ele foi medido com o
  `shot_gbm` treinado na v12 (25/11). Com o `shot_gbm_sarah_v6v9`, que é o
  padrão do pipeline, rode de novo o `--save-params` com
  `--shot-model models/shooting/shot_gbm_sarah_v6v9.joblib`.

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
- **Corrigir os erros da regra da rede: testado e não adotado (out/2026).**
  No treino, a regra da rede erra 10 arremessos dizendo cesta: em 7 a
  bola bate no aro e a rede mexe, com o pico no mesmo tempo de uma cesta
  (0,2–0,6 s depois do contato); em 3 a rede mexe sem a bola chegar ao
  aro (air ball). Duas correções foram testadas:
  - *Movimento dos jogadores* (cache de tracks, de 0,5 a 4 s depois do
    release): distância mediana ao aro, jogadores perto do aro, o mais
    próximo, velocidade e saltos. Nada separa: a AUC entre cestas e erros
    da rede fica entre 0,36 e 0,67, com 10 erros só. A única medida acima
    de 0,7 (saltos perto do aro, 0,75) é maior nas *cestas*: mede o tipo
    de arremesso (bandeja), não o rebote. No 3x3 o time que pega a bola
    leva para trás do arco depois da cesta *e* depois do rebote, então o
    movimento é parecido nos dois casos.
  - *Veto pela bola* (cesta só se a bola chegou a até 1,5 larguras do
    aro, limiar escolhido no treino): 0,82 → 0,84 no treino, mas 0,82 →
    0,80 na validação (perde uma cesta e não tira nenhum erro). Na bola
    que bate no aro, ela chega perto do aro de qualquer jeito.
  - O GBM bola + rede já combina os dois sinais (0,88). O próximo passo
    que ataca direto a bola no aro é a *direção* do movimento da rede
    (fluxo óptico na caixa da rede: a cesta empurra a rede para baixo; a
    bola no aro dá um tremor curto).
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
