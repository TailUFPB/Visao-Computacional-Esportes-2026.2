# Validação do pipeline herdado (CV_2026.1) nos vídeos 3x3 — dupla Pedro/João

**Data:** 09/09/2026
**Branch:** `feature/validacao-pipeline/pedro-joao`
**Máquina de teste:** Windows, CPU, sem GPU NVIDIA

## Objetivo

Esta dupla recebeu o mesmo recorte e o mesmo teste atribuídos à dupla
Thiago/Marco. O relatório deles é o diagnóstico primário; **este documento é
uma replicação independente**, feita em vídeos diferentes e com um modelo de
detecção de quadra diferente, para verificar se os achados se sustentam fora
do conjunto original.

## Vídeos usados

Saídas da task A.1 desta dupla (`Corte_videos/partidas_limpas/`), já sem tempo
morto — jogos 11 a 16 do vídeo 1, `Torneio 3X3 - LPB`.

| vídeo | duração limpa | por que foi escolhido |
|---|---|---|
| `Jogo14_GUARANI_vs_GUARANI_B.mp4` | 08:00 | mais curto dos seis; uniformes verde vs verde escuro — pior caso para classificação de time |

Os outros cinco jogos limpos da dupla (11, 12, 13, 15, 16) somam mais 44
minutos e estão disponíveis para novos testes. O Jogo12 (branco vs preto)
serve como caso fácil de controle.

## Resultado do teste

Comando efetivamente executado:

```powershell
$env:PYTHONPATH = "."
.venv\Scripts\python.exe scripts/test_stats.py --video videos/Jogo14_GUARANI_vs_GUARANI_B.mp4 --max-frames 300 --no-display
```

Sem flags de peso: foram usados os **padrões do script**,
`models/rfdetr-m-basketball.pth` e
`models/court_keypoint/yolo26m-court-v8a.pt`.

```
Frames processed      : 300
Total time            : 539.81s  (0.6 fps avg)
Homography OK         : 0  (0.0%)
Homography NONE       : 300  (100.0%)
Total detections      : 4144
[AVISO] Nenhuma estatística foi registrada.
```

Diagnóstico repetido em todos os frames, sem uma única exceção:

```
[DIAG] keypoints=0    matched_pairs=0    need>=4  H=NONE
[StatsStep] Calibrated scale: 10.71 pixels/meter (using length=28.0m)
```

O pipeline **roda até o fim e sai com código 0**, entregando relatório vazio —
comportamento idêntico ao relatado pela outra dupla.

## Achados confirmados

| achado do relatório primário | resultado aqui |
|---|---|
| Detecção de jogadores funciona | 4144 detecções em 300 frames (13,8/frame) |
| Quadra: 0 keypoints em 100% dos frames | idêntico |
| Homografia 0% | idêntico |
| Nenhuma estatística registrada | idêntico |
| Escala física fixa em 28 m | confirmado na saída do `StatsStep` |
| `--court-width` / `--court-length` ignorados | confirmado por inspeção do código |
| Desempenho inviável em CPU | 0,6 fps (vs. 0,5 relatado) |
| Falha silenciosa, código de saída 0 | idêntico |

A média de 13,8 detecções por frame fica na mesma faixa das 14,5 e 17,2
relatadas, e pela mesma razão: são mais que os 6 jogadores em quadra porque
incluem árbitro, bola, cesto e provavelmente pessoas da outra metade da
quadra, que entra no enquadramento (registrado nas observações dos jogos 11-16).

## O que esta replicação acrescenta

### 1. A falha não é específica de uma versão do modelo de quadra

O teste primário usou `yolo26l-court-v1a-teste.pt`. Este usou
**`yolo26m-court-v8a.pt`** — modelo mais recente, variante `m`, e o **padrão do
script**. Resultado idêntico: zero keypoints em 300 de 300 frames.

Isso descarta "é só esse modelo antigo" como explicação e reforça que o
problema está na inadequação ao 3x3, não numa versão específica dos pesos.

### 2. O template alternativo também é de quadra inteira

O relatório primário mede o `assets/dst_homo.json` em proporção **1,92**.
Existe um segundo template no repositório, `assets/dst_homo_2.json`, que
poderia ser um candidato a substituto. Medido:

| template | pontos | bounding box | proporção |
|---|---|---|---|
| `dst_homo.json` | 33 | 860,7 x 448,0 | **1,92** |
| `dst_homo_2.json` | 33 | 614,0 x 346,0 | **1,77** |
| *referência FIBA 5x5 (28x15 m)* | — | — | *1,87* |
| *referência 3x3 meia quadra (15x11 m)* | — | — | *1,36* |

Os dois descrevem quadra inteira. **Não há template 3x3 utilizável no
repositório** — trocar o `--template` não resolve, e isso economiza uma
tentativa para quem for repetir o teste.

### 3. O `.gitignore` existe dentro de `CV_2026.1-main`

O relatório primário registra que o repositório não tem `.gitignore` e que foi
adicionado um na branch. No repositório que esta dupla clonou, o arquivo
**existe** em `CV_2026.1-main/.gitignore` e já cobre o essencial:

```
*.pt
*.pth
videos/
outputs/
players_dataset/
**/fashionclip_trained/**
```

O que **não** existe é `.gitignore` na raiz do repositório
`visao-computacional-3x3`. Provavelmente as duas duplas estão olhando
repositórios diferentes ("repositório antigo" e "repositório novo" do
enunciado). **Vale alinhar isso antes de commitar um `.gitignore` duplicado.**

### 4. Divergência na instalação

O `uv sync` não chegou a rodar nesta máquina:

```
error: Failed to parse `uv.lock`
  Caused by: Dependency `stringzilla` has missing `source` field
             but has more than one matching package
```

Foi preciso instalar a partir do `requirements.txt`, que por sua vez fixa **15
pacotes inexistentes para Windows** — as 14 bibliotecas `nvidia-*-cu12` e o
`triton`:

```
Because nvidia-cufile-cu12==1.13.1.3 has no wheels with a matching platform
tag (e.g., `win_amd64`) ... your requirements are unsatisfiable.
```

Contorno: gerar uma cópia do `requirements.txt` sem as linhas `nvidia-*` e
`triton`, e instalar a partir dela. O `torch` para Windows já embute o runtime
CUDA no próprio wheel, então a remoção não quebra nada.

Como no relatório primário o `uv sync --python 3.12` funcionou, a diferença é
provavelmente de versão do `uv` entre as máquinas. **Vale resolver antes de
padronizar as instruções de setup para o time**, porque as duas duplas
encontraram caminhos de instalação incompatíveis entre si.

O `ModuleNotFoundError: No module named 'src'` também apareceu aqui, com o
mesmo contorno (`$env:PYTHONPATH = "."`).

## Confirmações por inspeção de código

Os pontos abaixo foram verificados lendo o código, e batem com o relatório
primário:

- `src/detectors/court/yolo_court_detector.py` usa `self.confidence` (padrão
  **0.7**) tanto em `model.predict(conf=...)` na linha 40 quanto no filtro de
  keypoint individual `if kpt_conf > self.confidence` na linha 66. Um único
  número governando dois filtros de natureza diferente.
- `src/homography/homography_step.py` exige `min_keypoints = 4` e encerra com
  `data.homography_matrix = self._H_prev` (linha 130) — devolve sempre a
  última homografia bem-sucedida, sem invalidação por tempo.
- `src/stats/stats_step.py` tem `court_length_meters: float = 28.0`, e o
  `test_stats.py` instancia `StatsStep(tracker=tracker)` sem sobrescrever.
- `--court-width` e `--court-length` aparecem apenas no `add_argument` (linhas
  51-52) e na docstring; **não são lidos em nenhum outro ponto do script**.

## O que não foi verificado por esta dupla

- A varredura de `box_conf` / `kpt_conf` e a tabela de limiares (conf 0.70 a
  0.05). As conclusões desses itens vêm do relatório primário.
- O aviso do RF-DETR sobre 10 vs 11 classes.
- Classificação de time, pose e detecção de arremesso — o `test_stats.py` não
  executa nenhum dos três, conforme já registrado.

## Conclusão

Os achados do relatório primário se sustentam integralmente em vídeos
diferentes, com equipes diferentes e com um modelo de quadra mais recente. A
detecção de jogadores é aproveitável; a detecção de quadra não é, e ela
bloqueia toda a cadeia a jusante.

Dois pontos operacionais para a reunião, que saem especificamente desta
replicação:

1. **Não há template 3x3 no repositório.** Nenhum dos dois arquivos em
   `assets/` serve — ambos são de quadra inteira. O template precisa ser
   criado, não escolhido.
2. **As instruções de setup divergem entre as máquinas do time.** Uma dupla
   instalou por `uv sync`, a outra precisou contornar o `uv.lock` e o
   `requirements.txt`. Convém fixar um caminho único e testá-lo em Windows
   antes de publicar.
