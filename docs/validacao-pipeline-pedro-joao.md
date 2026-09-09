# Validação do pipeline herdado (CV_2026.1) nos vídeos 3x3

**Data:** 09/09/2026
**Branches:** `feature/validacao-pipeline/thiago-marco` (teste primário) e
`feature/validacao-pipeline/pedro-joao` (replicação)
**Máquinas de teste:**
- Windows 11, CPU Intel, GPU Intel UHD (sem CUDA), 8 GB RAM
- Windows, CPU, sem GPU NVIDIA

## Objetivo

Verificar se o pipeline herdado da rotação anterior (basquete 5x5, quadra
inteira) funciona nos jogos 3x3 já limpos pelas duplas, e registrar o que
funciona e o que quebra.

Por atribuição duplicada, o mesmo recorte e o mesmo teste foram feitos por duas
duplas. O teste primário (Jogo1 e Jogo3) traz o diagnóstico; a segunda rodada
(Jogo14) é **replicação independente**, em vídeos diferentes e com outro modelo
de detecção de quadra.

## Vídeos usados

Saídas da task A.1 (`Corte_videos/partidas_limpas/` do repositório de corte),
já sem tempo morto:

| vídeo | duração | resolução | fps | por que foi escolhido |
|---|---|---|---|---|
| `Jogo1_ICP_vs_JICS.mp4` | 08:35 | 640x360 | 30 | uniformes de alto contraste (preto vs branco) — caso fácil |
| `Jogo3_FÚRIA_vs_ABPB.mp4` | 10:20 | 640x360 | 30 | ABPB preto/vermelho vs Fúria vermelho — caso difícil |
| `Jogo14_GUARANI_vs_GUARANI_B.mp4` | 08:00 | — | — | replicação; verde vs verde escuro — pior caso de uniforme |

Os outros cinco jogos limpos da segunda dupla (11, 12, 13, 15, 16) somam mais
44 minutos e estão disponíveis para novos testes. O Jogo12 (branco vs preto)
serve como caso fácil de controle adicional.

## Resultado do teste

Comando efetivamente executado no teste primário (o do README não roda — ver
"Quebras de ambiente" abaixo):

```powershell
$env:PYTHONPATH = "."
uv run python scripts/test_stats.py --video videos/Jogo1_ICP_vs_JICS.mp4 --max-frames 300 --no-display --detector-weights models/detector/rfdetr-m-basketball.pth --court-weights models/court_keypoint/yolo26l-court-v1a-teste.pt
```

Comando da replicação, **sem flags de peso** — usando os padrões do script:

```powershell
$env:PYTHONPATH = "."
.venv\Scripts\python.exe scripts/test_stats.py --video videos/Jogo14_GUARANI_vs_GUARANI_B.mp4 --max-frames 300 --no-display
```

Os três jogos deram o mesmo resultado (300 frames = 10 s de vídeo cada):

| métrica | Jogo1 (fácil) | Jogo3 (difícil) | Jogo14 (replicação) |
|---|---|---|---|
| Frames processados | 300 | 300 | 300 |
| Tempo total | 599,67 s | 634,41 s | 539,81 s |
| Velocidade | 0,5 fps | 0,5 fps | 0,6 fps |
| Homografia OK | **0 (0,0%)** | **0 (0,0%)** | **0 (0,0%)** |
| Homografia NONE | 300 (100%) | 300 (100%) | 300 (100%) |
| Detecções totais | 4362 (14,5/frame) | 5152 (17,2/frame) | 4144 (13,8/frame) |
| Estatísticas registradas | nenhuma | nenhuma | nenhuma |
| Modelo de quadra | `yolo26l-court-v1a-teste.pt` | idem | **`yolo26m-court-v8a.pt`** |

A falha é idêntica nos três, então não é característica de um vídeo — é o
modelo de quadra não servir para o 3x3.

O pipeline **roda até o fim e sai com código 0**, entregando um relatório
vazio. Não há erro nem aviso destacado: a falha é fácil de passar batida por
quem só olhar o código de saída.

### O que funcionou

- **Detecção de jogadores (RF-DETR).** 4362, 5152 e 4144 detecções em 300
  frames, médias de **14,5**, **17,2** e **13,8 por frame**. O modelo 5x5
  generaliza para o 3x3 mesmo a 640x360. As três médias são altas para 6
  jogadores em quadra — incluem árbitro, banco e provavelmente pessoas da
  outra metade da quadra, que entra no enquadramento. Vale medir precisão
  depois.
- **Tracking (BoT-SORT).** Roda sem erro e mantém IDs ao longo dos frames.
- **Carregamento dos modelos.** Detector e keypoints da quadra carregam
  normalmente com os pesos do Drive, nas duas variantes testadas.

### O que quebrou

**1. Detecção de quadra: 0 keypoints em 100% dos frames.** É a falha central —
sem keypoints não há homografia, e sem homografia o `StatsStep` não registra
nada.

A cadeia é direta:

```
detector de quadra devolve 0 keypoints
        ↓
HomographyStep não tem os 4 pares mínimos → H fica None
        ↓
update_from_frame() faz return antes de olhar as detecções
        ↓
nenhuma posição registrada → relatório vazio
```

O `PlayerHeatmapTracker.update_from_frame` começa com
`if not self._is_valid_homography(homography_matrix): return`. As 4362
detecções de jogador existem e estão corretas, mas o frame inteiro é
descartado por falta de calibração — as estatísticas do pipeline são
posicionais (mapa de calor, distância, velocidade) e precisam converter pixel
em metro na quadra.

Causa medida: o `YOLOCourtDetector` usa o **mesmo** `confidence=0.7` em dois
filtros diferentes (`src/detectors/court/yolo_court_detector.py`):

- como limiar da *bounding box* em `model.predict(conf=self.confidence)`
  (linha 40)
- como limiar de *cada keypoint* em `if kpt_conf > self.confidence` (linha 66)

Varrendo os dois vídeos do teste primário com `conf=0.01` para ver o que o
modelo realmente produz (12 frames amostrados por vídeo, 33 keypoints cada):

| vídeo | box_conf máx | box_conf média | kpt_conf >= 0.7 | kpt_conf >= 0.3 |
|---|---|---|---|---|
| Jogo1 | 0.356 | 0.104 | 14/396 | 61/396 |
| Jogo3 | 0.269 | 0.112 | 20/396 | 62/396 |

A confiança da box **nunca chega perto de 0.7** (máximo 0.356). O
`predict(conf=0.7)` descarta a quadra inteira antes de olhar keypoint algum.
O modelo até "vê" a quadra — alguns keypoints passam de 0.9 — mas o portão da
box mata tudo antes.

Baixar o limiar destrava, mas só num valor muito baixo. Rodando só quadra +
homografia no Jogo1 (150 frames por limiar), contra os 4 pares que a
`HomographyStep` exige (`min_keypoints=4`):

| confidence | keypoints/frame | pares casados/frame | "H OK" reportado |
|---|---|---|---|
| 0.70 (padrão) | 0.00 | 0.00 | 0/150 (0%) |
| 0.40 | 0.00 | 0.00 | 0/150 (0%) |
| 0.25 | 0.37 | 0.29 | 51/150 (34%) |
| 0.15 | 1.60 | 1.27 | 107/150 (71%) |
| 0.05 | 6.98 | 5.48 | 132/150 (88%) |

Só em **conf=0.05** a média de pares (5,48) passa do mínimo de 4. Ou seja, o
pipeline volta a produzir homografia — mas ancorada em keypoints com 5% de
confiança, e ainda contra um template de quadra inteira (item 2). É um
paliativo para destravar experimentação, **não** uma calibração confiável:
antes de usar os números, é preciso inspecionar visualmente se a projeção faz
sentido.

**O "H OK" desta tabela é enganoso** — ver item 6 abaixo.

> **Replicação:** o mesmo zero absoluto aparece com o
> **`yolo26m-court-v8a.pt`**, modelo mais recente, variante `m`, e padrão do
> script. Zero keypoints em 300 de 300 frames. Isso descarta "é só esse modelo
> antigo" como explicação — o problema não está numa versão específica dos
> pesos.

**2. Template de homografia é de quadra inteira 5x5.** O `assets/dst_homo.json`
tem 33 pontos com bounding box de proporção **1.92**. Quadra FIBA 5x5 (28x15 m)
tem proporção 1.87; meia quadra 3x3 (15x11 m) tem **1.36**. O template descreve
uma quadra inteira. Mesmo que os keypoints passassem a ser detectados, a
homografia mapearia a meia quadra 3x3 num modelo de quadra 5x5.

> **Replicação:** o segundo template do repositório também foi medido, e
> também não serve:
>
> | template | pontos | bounding box | proporção |
> |---|---|---|---|
> | `dst_homo.json` | 33 | 860,7 x 448,0 | **1,92** |
> | `dst_homo_2.json` | 33 | 614,0 x 346,0 | **1,77** |
> | *FIBA 5x5 (28x15 m)* | — | — | *1,87* |
> | *3x3 meia quadra (15x11 m)* | — | — | *1,36* |
>
> **Não há template 3x3 utilizável no repositório.** Trocar o `--template` é
> tentativa perdida — o template precisa ser criado, não escolhido.

**3. Escala física fixa em 28 m.** O `StatsStep` tem
`court_length_meters: float = 28.0` e o `test_stats.py` instancia
`StatsStep(tracker=tracker)` sem sobrescrever. Toda distância e velocidade sai
multiplicada por 28/15 ≈ **1,87x** para o 3x3. Confirmado na saída das duas
rodadas: `[StatsStep] Calibrated scale: 10.71 pixels/meter (using length=28.0m)`.

**4. `--court-width` e `--court-length` não fazem nada.** Estão declarados no
argparse do `test_stats.py` (linhas 51-52) e na docstring, mas **nunca são
lidos** no resto do script. Passar `--court-length 15` não muda o
comportamento — é preciso corrigir o item 3 no código.

**5. Desempenho inviável em CPU.** 0,5 a 0,6 fps nas três rodadas — cerca de
**60x mais lento que tempo real**. Os 300 frames (10 segundos de vídeo) levaram
entre 9 e 10 minutos. Um jogo limpo de 8 minutos levaria cerca de 8 horas, e os
jogos das duas duplas passariam de 36 horas cada conjunto. Sem GPU o pipeline
não escala para o dataset.

**6. A métrica "Homography OK" não significa que o frame está calibrado.** A
última linha do `HomographyStep.process` é
`data.homography_matrix = self._H_prev` (linha 130) — ela devolve **sempre** a
última homografia calculada com sucesso, mesmo quando o frame atual não
produziu keypoint nenhum. Não há invalidação por tempo nem marcação de
"obsoleta".

Consequência prática: basta **um** frame fechar a homografia para todos os
frames seguintes reportarem `H=OK` para sempre, reusando uma matriz que pode
ser de outro enquadramento de câmera. Foi isso que produziu os 34% e 71% da
tabela do item 1 — não são frames calibrados, são reuso de uma matriz antiga.
Nos nossos vídeos, no limiar padrão nenhum frame chega a calibrar, então o
efeito não aparece; mas quando o detector de quadra for corrigido, esse
mascaramento vai esconder falhas reais. Vale reportar `H=OK` só quando o frame
corrente tiver calculado uma homografia própria.

**7. Possível divergência no número de classes do detector (a confirmar).** Ao
carregar os pesos, o RF-DETR avisa:

```
[WARNING] rf-detr - Reinitializing detection head with 10 classes based on
pretrained weights, configured for 90.
```

O `src/detectors/players/classes.py` define **11** classes (ids 0 a 10, de
`BALL` a `RIM`), enquanto os pesos trazem uma cabeça de **10**. Pode ser
apenas a convenção do RF-DETR de reservar um índice para fundo, mas se não
for, os `class_id` das detecções estão deslocados em relação ao `CLASS_NAMES`
— o que afetaria `PLAYER_CLASS_IDS` e `SHOOTING_CLASS_IDS`. Vale conferir
imprimindo o histograma de classes detectadas e comparando com o esperado.

Este item não foi verificado na replicação.

### O que não deu para avaliar

O `test_stats.py` **não executa** classificação de time, pose nem detecção de
arremesso — ele monta apenas detector → quadra → homografia → estatísticas.
As perguntas do enunciado sobre "time errado" e "arremesso não detectado" não
são respondíveis por esse comando. Isso exigiria o
`scripts/run_shooting_detection_on_video.py` (que usa `PoseEstimator` e
`shooting_detection_step`), mais os pesos `pose/` e `fashionclip_trained/`.

Quando alguém for testar classificação de time, o **Jogo14** é o caso de
estresse útil: GUARANI (vermelho e verde) contra GUARANI B (verde escuro),
verde nos dois uniformes.

## Quebras de ambiente (antes de chegar no pipeline)

Nenhum destes é específico do 3x3 — são problemas de setup que qualquer pessoa
do time vai encontrar.

**1. `requires-python = ">=3.12"` é aberto demais.** O uv escolhe CPython 3.14
e o `torch==2.8.0` não tem wheel para `cp314`:

```
error: Distribution `torch==2.8.0` can't be installed because it doesn't have
a source distribution or wheel for the current platform
hint: You're using CPython 3.14 (`cp314`), but `torch` (v2.8.0) only has
wheels with the following Python ABI tags: `cp312`, `cp313`, `cp313t`
```

Contorno: `uv sync --python 3.12`. Sugestão: fixar `>=3.12,<3.14`.

**2. `ModuleNotFoundError: No module named 'src'`.** O comando do README falha
porque o projeto não é instalado como pacote e a raiz não entra no path.
Contorno: `PYTHONPATH=.`. Sugestão: declarar o pacote no `pyproject.toml`, que
hoje não tem seção de build:

```toml
[tool.setuptools.packages.find]
include = ["src*"]
```

Reproduzido nas duas máquinas, com o mesmo contorno.

**3. Dependência `trackers` não declarada.** O `rfdetr_detector.py` faz
`from trackers import BoTSORTTracker`, mas `trackers` não está no
`pyproject.toml`. Depois de um `uv sync` limpo o import falha. Foi preciso
`uv pip install trackers` (instalou 2.6.0).

**4. README só documenta instalação do uv em Linux.** O
`curl -LsSf https://astral.sh/uv/install.sh | sh` falha no Windows
(`'sh' não é reconhecido`). Falta o equivalente:
`powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"`.

**5. `.gitignore` — situação divergente entre as duplas.** No teste primário o
arquivo não foi encontrado e foi adicionado um na branch. Na replicação, o
arquivo **existe** em `CV_2026.1-main/.gitignore` e já cobre o essencial:

```
*.pt
*.pth
videos/
outputs/
players_dataset/
**/fashionclip_trained/**
```

O que de fato não existe é `.gitignore` na **raiz** do repositório
`visao-computacional-3x3`. As duas duplas podem estar em repositórios
diferentes ("antigo" e "novo" do enunciado). **Alinhar antes de commitar um
`.gitignore` duplicado.**

**6. Caminhos padrão do script divergem do README.**

| argumento | padrão no `test_stats.py` | estrutura do README |
|---|---|---|
| `--detector-weights` | `models/rfdetr-m-basketball.pth` | `models/detector/rfdetr-m-basketball.pth` |
| `--court-weights` | `models/court_keypoint/yolo26m-court-v8a.pt` | `models/court_keypoint/yolo26l-court-v1a-teste.pt` |

Seguindo o README, o script não acha nenhum dos dois pesos. Na replicação foram
usados os padrões do script, com os arquivos renomeados para bater — daí o
modelo de quadra diferente entre as duas rodadas.

**7. Pesos que o README pede não existem no Drive.** A pasta do Drive tem
`Detecção de Jogadores`, `Detecção de pontos da quadra`, `Segmentação` e
`videos`. Não há `pose/yolo11n-pose.pt` nem `fashionclip_trained/`, que o
README manda colocar em `models/`.

**8. `uv.lock` não parseia em uma das máquinas.** Na replicação o `uv sync` não
chegou a rodar:

```
error: Failed to parse `uv.lock`
  Caused by: Dependency `stringzilla` has missing `source` field
             but has more than one matching package
```

Foi preciso instalar a partir do `requirements.txt` — que por sua vez fixa **15
pacotes inexistentes para Windows**, as 14 bibliotecas `nvidia-*-cu12` e o
`triton`:

```
Because nvidia-cufile-cu12==1.13.1.3 has no wheels with a matching platform
tag (e.g., `win_amd64`) ... your requirements are unsatisfiable.
```

Contorno: copiar o `requirements.txt` sem as linhas `nvidia-*` e `triton` e
instalar a partir da cópia. O `torch` para Windows já embute o runtime CUDA no
próprio wheel, então a remoção não quebra nada.

Como na outra máquina o `uv sync --python 3.12` funcionou, a diferença é
provavelmente de versão do `uv`. **As duas duplas chegaram ao ambiente por
caminhos incompatíveis entre si** — convém fixar um único e testá-lo em Windows
antes de publicar as instruções.

## Recomendações para a próxima reunião

Em ordem de impacto:

1. **Retreinar o detector de keypoints da quadra para 3x3.** É o bloqueio real
   — nada a jusante funciona sem ele, e a falha se repete em duas versões
   diferentes do modelo. Como paliativo para destravar experimentação,
   `confidence=0.05` já produz pares suficientes (5,48/frame), e vale
   **separar** o limiar da box do limiar de keypoint, que hoje compartilham o
   mesmo número. Mas 5% de confiança não é calibração confiável: o caminho
   certo é anotar keypoints de meia quadra 3x3 e retreinar.
2. **Criar um template de homografia de meia quadra 3x3** (proporção ~1.36) em
   `assets/`. Os dois templates existentes são de quadra inteira — não há o que
   reaproveitar.
3. **Parametrizar a escala física.** Ligar `--court-length` ao
   `StatsStep(court_length_meters=...)` — hoje o argumento é ignorado e o valor
   fica fixo em 28 m.
4. **Resolver o desempenho.** A 0,5-0,6 fps em CPU o dataset é inviável. Ou
   GPU, ou processar com amostragem de frames.
5. **Fazer o pipeline falhar alto.** Hoje ele sai com código 0 e relatório
   vazio quando a homografia nunca fecha. Um aviso destacado (ou código de
   saída diferente de zero) evitaria que alguém interpretasse isso como
   sucesso.
6. **Fixar um caminho único de setup** e resolver os itens 1 a 8 acima, para o
   resto do time não repetir a mesma investigação — e porque hoje as duas
   duplas instalaram de maneiras diferentes.

## Como reproduzir

Teste primário:

```powershell
uv sync --python 3.12
uv pip install trackers
$env:PYTHONPATH = "."
uv run python scripts/test_stats.py --video videos/Jogo1_ICP_vs_JICS.mp4 --max-frames 300 --no-display --detector-weights models/detector/rfdetr-m-basketball.pth --court-weights models/court_keypoint/yolo26l-court-v1a-teste.pt
```

Replicação (onde o `uv sync` falhou):

```powershell
Get-Content requirements.txt | Where-Object { $_ -notmatch '^(nvidia-|triton)' } | Set-Content requirements-win.txt
uv pip install -r requirements-win.txt
$env:PYTHONPATH = "."
.venv\Scripts\python.exe scripts/test_stats.py --video videos/Jogo14_GUARANI_vs_GUARANI_B.mp4 --max-frames 300 --no-display
```
