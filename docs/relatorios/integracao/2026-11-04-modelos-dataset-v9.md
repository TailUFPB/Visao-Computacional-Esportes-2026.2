# Modelos de arremesso e acerto/erro retreinados no dataset v9 (04/11/2026)

Branch `integracao/unificacao`. Responsável: Sarah.

Os `.joblib` não estavam em nenhuma branch nem no Drive; só o dataset. Os modelos foram retreinados
com as receitas que já estavam no repo, sem mudar nenhuma delas.

## Dataset

`datasets/shooting/v9` do Drive (João Sampaio, 04/11, commit `03ae9aa`), baixado em
`backend/ai/data/shooting/` (fora do git). Os 42 arquivos batem com o `MANIFEST.json`.

| | v4 (27/10) | v9 |
|---|---|---|
| Jogos | 11 | 19 (com LPB3 5 a 8 e as duas partidas do Paulista) |
| Arremessos anotados | 144 | 350 |
| Acerto/erro anotado | — | 337 (134 cestas, 203 erros) |
| Validação | LPB1 Jogo4, 11, 12, 16 | os mesmos |
| Teste final | — | LPB3 Jogo6b e 7, Paulista Etapa 2 e Final (não usados aqui) |

A validação usa os mesmos jogos, mas o v9 tem mais arremessos rotulados neles: 59 eventos de
arremesso e 55 com acerto/erro, contra 46. Por isso os números abaixo não se comparam um a um
com os do v4.

## Acerto/erro (`eval_shot_outcome.py`)

Treino 204 arremessos (11 jogos), validação 55:

| Método | Acurácia | F1 cesta | Precisão | Recall |
|---|---|---|---|---|
| Sempre erro | 0,65 | 0 | — | — |
| Regra da rede | 0,85 | 0,81 | 0,74 | 0,89 |
| GBM só bola | 0,82 | 0,75 | 0,71 | 0,79 |
| **GBM bola + rede + fluxo** | **0,91** | **0,88** | 0,82 | 0,95 |

No v4 o mesmo GBM dava 0,87 de acurácia e F1 0,79. AUC na validação: 0,96.

## Detecção de arremesso (receita do v6, `shooting_temporal.py`)

A receita do v6 (`cnn_pw1_blend50_v3games`) treina só nos 6 jogos do v3. Foi criada a variante
`cnn_pw1_blend50_v9train`, a mesma receita com os 11 jogos de treino do v9 (`V9_TRAIN` em
`shooting_experiments.py`):

| Receita | Jogos de treino | CV F1 | Validação F1 | Precisão | Recall |
|---|---|---|---|---|---|
| v6 original (`_v3games`) | 6 | 0,45 | 0,56 | 0,48 | 0,68 |
| **v6 no treino do v9 (`_v9train`)** | 11 | 0,55 | **0,62** | 0,73 | 0,54 |

O 0,72 do v6 no v4 foi medido com menos arremessos rotulados na validação; no v9, a mesma receita
dá 0,56. A comparação justa é entre as duas linhas da tabela: treinar nos 11 jogos ganha 0,06 de F1 e
troca recall por precisão. Uma semente só (`--seeds 1`).

## Parâmetros do pipeline (`predict_shot_outcomes.py --save-params`)

Medidos nos 11 jogos de treino: o evento do modelo vem 4 frames antes do arremesso anotado (mediana
de 185 eventos casados), e a checagem da bola corta a 2,2 larguras do aro (mantém 97% dos arremessos
de treino). Gravados em `models/shooting/outcome_params.json`.

## O que não foi medido

**De ponta a ponta (FG% previsto x real) não vale.** O script roda até o fim mesmo sem os vídeos dos
4 jogos de validação nesta máquina: o fluxo da rede sai vazio e o acerto/erro prevê 0 cestas em
todos os jogos. Para medir, é preciso pôr em `backend/ai/videos/` os vídeos com os nomes do cache
(tabela em `README.md` desta pasta) e rodar `predict_shot_outcomes.py` de novo.

O script não avisa quando o vídeo não existe; o resultado errado parece um resultado.

## Arquivos (fora do git)

Em `backend/ai/models/shooting/`, com cópia no nome da regra por autor:

| Arquivo | Cópia | sha256 |
|---|---|---|
| `shot_gbm.joblib` (+ `.json`) | `shot_gbm_sarah_v6v9.joblib` | `b19c68c5…6204fca` |
| `outcome_gbm.joblib` | `outcome_gbm_sarah_v9.joblib` | `d047eae0…dd1d5491` |
| `outcome_params.json` | — | `56956593…01302390d` |

## Reproduzir

Em `backend/ai`, com o v9 em `data/shooting/`:

```bash
uv run python scripts/eval_shot_outcome.py --save-model models/shooting/outcome_gbm.joblib
for g in LPB1_Jogo1 LPB1_Jogo13 LPB1_Jogo14 LPB1_Jogo15 LPB1_Jogo2 LPB1_Jogo3 LPB3_Jogo1 LPB3_Jogo5a \
         LPB3_Jogo5b LPB3_Jogo6a LPB3_Jogo8 LPB1_Jogo11 LPB1_Jogo12 LPB1_Jogo16 LPB1_Jogo4; do
  uv run python scripts/shooting_experiments.py cache $g          # ~3 a 8 min por jogo
done
uv run python scripts/shooting_temporal.py run cnn_pw1_blend50_v9train --seeds 1      # ~4 min
uv run python scripts/shooting_temporal.py save cnn_pw1_blend50_v9train models/shooting/shot_gbm.joblib
uv run python scripts/predict_shot_outcomes.py --save-params models/shooting/outcome_params.json   # ~20 min
```
