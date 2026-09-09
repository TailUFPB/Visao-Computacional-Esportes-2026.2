# Validação do pipeline herdado (CV_2026.1) nos vídeos 3x3 — dupla Pedro/João

**Data:** 09/09/2026
**Branch:** `feature/validacao-pipeline/pedro-joao`
**Máquina de teste:** Windows 11, CPU Intel, GPU Intel UHD (sem CUDA), 8 GB RAM

## Objetivo

Verificar se o pipeline herdado da rotação anterior (basquete 5x5, quadra
inteira) funciona nos jogos 3x3 já limpos pela dupla, e registrar o que
funciona e o que quebra.

## Vídeos usados

Saídas da task A.1 (`Corte_videos/partidas_limpas/` do repositório de corte),
já sem tempo morto:

| vídeo | duração | resolução | fps | por que foi escolhido |
|---|---|---|---|---|
| `Jogo1_ICP_vs_JICS.mp4` | 08:35 | 640x360 | 30 | uniformes de alto contraste (preto vs branco) — caso fácil |
| `Jogo3_FÚRIA_vs_ABPB.mp4` | 10:20 | 640x360 | 30 | ABPB preto/vermelho vs Fúria vermelho — caso difícil |

## Resultado do teste

Comando efetivamente executado (o do README não roda — ver "Quebras de
ambiente" abaixo):

```powershell
$env:PYTHONPATH = "."
uv run python scripts/test_stats.py --video videos/Jogo1_ICP_vs_JICS.mp4 --max-frames 300 --no-display --detector-weights models/detector/rfdetr-m-basketball.pth --court-weights models/court_keypoint/yolo26l-court-v1a-teste.pt
```

Os dois jogos deram o mesmo resultado (300 frames = 10 s de vídeo cada):

| métrica | Jogo1 (fácil) | Jogo3 (difícil) |
|---|---|---|
| Frames processados | 300 | 300 |
| Tempo total | 599,67 s | 634,41 s |
| Velocidade | 0,5 fps | 0,5 fps |
| Homografia OK | **0 (0,0%)** | **0 (0,0%)** |
| Homografia NONE | 300 (100%) | 300 (100%) |
| Detecções totais | 4362 (14,5/frame) | 5152 (17,2/frame) |
| Estatísticas registradas | nenhuma | nenhuma |

A falha é idêntica nos dois, então não é característica de um vídeo — é o
modelo de quadra não servir para o 3x3.

O pipeline **roda até o fim e sai com código 0**, entregando um relatório
vazio. Não há erro nem aviso destacado: a falha é fácil de passar batida por
quem só olhar o código de saída.

### O que funcionou

- **Detecção de jogadores (RF-DETR).** 4362 e 5152 detecções em 300 frames,
  médias de **14,5** e **17,2 por frame**. O modelo 5x5 generaliza para o 3x3
  mesmo a 640x360. Ambas as médias são altas para 6 jogadores em quadra —
  incluem árbitro, banco e provavelmente pessoas da outra metade da quadra,
  que entra no enquadramento. Vale medir precisão depois.
- **Tracking (BoT-SORT).** Roda sem erro e mantém IDs ao longo dos frames.
- **Carregamento dos modelos.** Detector e keypoints da quadra carregam
  normalmente com os pesos do Drive.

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
- como limiar de *cada keypoint* em `if kpt_conf > self.confidence`

Varrendo os dois vídeos com `conf=0.01` para ver o que o modelo realmente
produz (12 frames amostrados por vídeo, 33 keypoints cada):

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

**2. Template de homografia é de quadra inteira 5x5.** O `assets/dst_homo.json`
tem 33 pontos com bounding box de proporção **1.92**. Quadra FIBA 5x5 (28x15 m)
tem proporção 1.87; meia quadra 3x3 (15x11 m) tem **1.36**. O template descreve
uma quadra inteira. Mesmo que os keypoints passassem a ser detectados, a
homografia mapearia a meia quadra 3x3 num modelo de quadra 5x5.

**3. Escala física fixa em 28 m.** O `StatsStep` tem
`court_length_meters: float = 28.0` e o `test_stats.py` instancia
`StatsStep(tracker=tracker)` sem sobrescrever. Toda distância e velocidade sai
multiplicada por 28/15 ≈ **1,87x** para o 3x3.

**4. `--court-width` e `--court-length` não fazem nada.** Estão declarados no
argparse do `test_stats.py` mas **nunca são lidos** no resto do script. Passar
`--court-length 15` não muda o comportamento — é preciso corrigir o item 3 no
código.

**5. Desempenho inviável em CPU.** 0,5 fps nos dois jogos — **60x mais lento
que tempo real**. Os 300 frames (10 segundos de vídeo) levaram 10 minutos. Um
jogo limpo de 8 minutos levaria cerca de 8 horas, e os quatro jogos da dupla
(36 min de vídeo) passariam de 36 horas. Sem GPU o pipeline não escala para o
dataset.

**6. A métrica "Homography OK" não significa que o frame está calibrado.** A
última linha do `HomographyStep.process` é
`data.homography_matrix = self._H_prev` — ela devolve **sempre** a última
homografia calculada com sucesso, mesmo quando o frame atual não produziu
keypoint nenhum. Não há invalidação por tempo nem marcação de "obsoleta".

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

### O que não deu para avaliar

O `test_stats.py` **não executa** classificação de time, pose nem detecção de
arremesso — ele monta apenas detector → quadra → homografia → estatísticas.
As perguntas do enunciado sobre "time errado" e "arremesso não detectado" não
são respondíveis por esse comando. Isso exigiria o
`scripts/run_shooting_detection_on_video.py` (que usa `PoseEstimator` e
`shooting_detection_step`), mais os pesos `pose/` e `fashionclip_trained/`.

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

**3. Dependência `trackers` não declarada.** O `rfdetr_detector.py` faz
`from trackers import BoTSORTTracker`, mas `trackers` não está no
`pyproject.toml`. Depois de um `uv sync` limpo o import falha. Foi preciso
`uv pip install trackers` (instalou 2.6.0).

**4. README só documenta instalação do uv em Linux.** O
`curl -LsSf https://astral.sh/uv/install.sh | sh` falha no Windows
(`'sh' não é reconhecido`). Falta o equivalente:
`powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"`.

**5. Repositório sem `.gitignore`.** O README afirma que pesos e vídeos "já
estão no `.gitignore`", mas o arquivo não existe. Um `git add -A` distraído
commitaria os `.pth` e os `.mp4`. Adicionei um `.gitignore` nesta branch.

**6. Caminhos padrão do script divergem do README.**

| argumento | padrão no `test_stats.py` | estrutura do README |
|---|---|---|
| `--detector-weights` | `models/rfdetr-m-basketball.pth` | `models/detector/rfdetr-m-basketball.pth` |
| `--court-weights` | `models/court_keypoint/yolo26m-court-v8a.pt` | `models/court_keypoint/yolo26l-court-v1a-teste.pt` |

Seguindo o README, o script não acha nenhum dos dois pesos.

**7. Pesos que o README pede não existem no Drive.** A pasta do Drive tem
`Detecção de Jogadores`, `Detecção de pontos da quadra`, `Segmentação` e
`videos`. Não há `pose/yolo11n-pose.pt` nem `fashionclip_trained/`, que o
README manda colocar em `models/`.

## Recomendações para a próxima reunião

Em ordem de impacto:

1. **Retreinar o detector de keypoints da quadra para 3x3.** É o bloqueio real
   — nada a jusante funciona sem ele. Como paliativo para destravar
   experimentação, `confidence=0.05` já produz pares suficientes (5,48/frame),
   e vale **separar** o limiar da box do limiar de keypoint, que hoje
   compartilham o mesmo número. Mas 5% de confiança não é calibração
   confiável: o caminho certo é anotar keypoints de meia quadra 3x3 e
   retreinar.
2. **Criar um template de homografia de meia quadra 3x3** (proporção ~1.36) em
   `assets/`, no lugar do `dst_homo.json` de quadra inteira.
3. **Parametrizar a escala física.** Ligar `--court-length` ao
   `StatsStep(court_length_meters=...)` — hoje o argumento é ignorado e o valor
   fica fixo em 28 m.
4. **Resolver o desempenho.** A 0,5 fps em CPU o dataset é inviável. Ou GPU, ou
   processar com amostragem de frames.
5. **Fazer o pipeline falhar alto.** Hoje ele sai com código 0 e relatório
   vazio quando a homografia nunca fecha. Um aviso destacado (ou código de
   saída diferente de zero) evitaria que alguém interpretasse isso como
   sucesso.
6. **Arrumar o setup** (itens 1 a 7 acima) para o resto do time não repetir a
   mesma investigação.

## Como reproduzir

```powershell
uv sync --python 3.12
uv pip install trackers
$env:PYTHONPATH = "."
uv run python scripts/test_stats.py --video videos/Jogo1_ICP_vs_JICS.mp4 --max-frames 300 --no-display --detector-weights models/detector/rfdetr-m-basketball.pth --court-weights models/court_keypoint/yolo26l-court-v1a-teste.pt
```
