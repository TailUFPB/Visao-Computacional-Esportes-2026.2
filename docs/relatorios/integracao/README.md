# Branch de integração — situação atual

Branch: `integracao-auxiliar/issues20,23,24`. Responsável: Marco Filho.
Última atualização: 03/11/2026.

## Status: PR aberto para a `main`, aguardando revisão

A branch reúne o trabalho de todas as branches com commits fora da `main` (Carlos, João Sampaio e
Pedro, Chaves, Marco), incluindo os commits de 28/10 do João Sampaio e do Pedro
(ver [Merge de 28/10](#merge-de-2810-joão-sampaio-e-pedro-teste-em-0311)). Ela foi testada e está
funcionando. Ficam em aberto:

1. **Falta testar de ponta a ponta a Task 4 nos vídeos do Paulista (Chaves)**: os caches de
   inferência não estão no Drive. O acerto/erro (João e Pedro) e o modelo v6 (Carlos) já rodaram com
   o dataset do Drive (27/10), mas com ressalvas (ver [Teste com o dataset do Drive](#teste-com-o-dataset-do-drive-2710)).
2. **O fluxo de merge na `main` ainda vai ser combinado com a equipe**, para não bagunçar a `main`
   nem as branches de cada dupla.

Detalhes da integração (conflitos, correções e testes):
[`2026-10-22-issues-20-23-24.md`](2026-10-22-issues-20-23-24.md).

## O que já foi verificado

- **`backend/ai`:** 149 testes passando, nenhuma falha (a `main` tem 1 falha).
- **`backend/ai/experiments`:** 51 testes passando (Task 4 e homografia).
- **`frontend`:** `lint`, `build` e `tsc` passando.
- **Ponta a ponta:** vídeo do Jogo12 → `main_3x3.py` → `results.json` → API → site.
- **Tuner de homografia:** frame sem jogadores, ajuste automático (`A`) e vídeo com o minimapa.
- **Scripts novos:** os 18 comandos abrem na estrutura nova (`--help`).
- **Acerto/erro e modelo v6:** rodaram de ponta a ponta com o dataset do Drive (seção abaixo).

## O que falta para abrir o PR

| Pendência | Com quem | Situação |
|---|---|---|
| Dataset de arremessos | João Sampaio | **resolvido (26/10):** está no Drive em `datasets/shooting/` ([link na #20](https://github.com/TailUFPB/Visao-Computacional-Esportes-2026.2/issues/20)). A versão mais nova lá é a **v4**; os números da documentação são da v7 |
| Bug no `predict_shot_outcomes.py`: quebra ao gravar o JSON (`int64`) | João Sampaio, Pedro | **resolvido (28/10)** pelo João; conferido aqui em 03/11 |
| Nomes repetidos dos modelos de arremesso: o v4 e o v5 do João não são o v4 e o v5 do Carlos, mas usavam os mesmos arquivos `shot_gbm_v4/v5.joblib` | João Sampaio, Carlos | **resolvido (03/11):** os do João passam a ser `shot_gbm_joao_v4/v5.joblib`; quem tem os arquivos antigos na máquina precisa renomear |
| Dataset de 15 jogos com o conjunto de teste (LPB3_Jogo6b, LPB3_Jogo7, Paulista), usado nos números de 28/10 | João Sampaio, Pedro | não está no Drive (lá só há a v4, de 11 jogos); sem ele, o `--final-test` não roda |
| `shooting_temporal.py` exige os jogos 5, 7, 8 e 9, que não estão no Drive | Carlos | encontrado em 27/10 |
| Subir no Drive a v7 do dataset (com os jogos 5, 7, 8 e 9 e o aro do LPB3_Jogo1) | João, Pedro, Carlos | em aberto |
| Cortes do Paulista e caches de inferência, para rodar a Task 4 | Chaves (caches), Sarah e Chaves (cortes) | os cortes estão no Drive da Dupla 3; o local dos caches não está documentado |
| Testar a Task 4 de ponta a ponta nesta branch | Marco | depende dos caches do Chaves |
| Definir como a integração entra na `main` | equipe | em aberto |
| Trabalho novo do Thiago e da Sarah na #23 | Thiago, Sarah | nada novo até 22/10; se surgir, entra por merge nesta branch |
| Branch do Carlos (`arremesso-fila-diagnosticos`) | Carlos | sem PR, pode estar em andamento; commits novos entram por merge |

## Merge de 28/10 (João Sampaio e Pedro), teste em 03/11

Entraram os 6 commits de 28/10 da `feature/deteccao-arremesso-pedroejoao` (merge `0589129`):
`eval_shot_outcome.py --final-test`, o script novo `verify_shot_events.py` (movido para
`backend/ai/scripts/`), a checagem da bola ligada no `predict_shot_outcomes.py` (com a correção do
JSON) e os resultados no `docs/modelos/arremesso.md`, incluindo o teste da regra da rede no Paulista.
O merge não apagou nenhum arquivo e não mexeu em `src/` nem nos testes.

**Conflitos no `docs/modelos/arremesso.md`:**
- O texto do conjunto de teste entrou junto com o do `split --add` (os dois lados ficam).
- O padrão do pipeline continua o **v6 do Carlos**. O texto do João dizia "o v3 continua o padrão"
  porque comparava só com os modelos dele. O v4 e o v5 dele agora aparecem como "v4 do João" e "v5
  do João". Os arquivos deles usavam `shot_gbm_v4.joblib` e `shot_gbm_v5.joblib`, os mesmos nomes
  dos modelos do Carlos, e um sobrescrevia o outro. Em 03/11 os do João passaram a ser
  `shot_gbm_joao_v4.joblib` e `shot_gbm_joao_v5.joblib`. No código, só o `verify_shot_events.py`
  lê esses nomes; o padrão dele passou de `v3 v4` para `v3 v6`, com um comentário explicando.

**Testes depois do merge:** `backend/ai` 149 passando (1 pulado), `experiments` 51, `libs/homography`
19, `backend/api` 12. O frontend não mudou neste merge. Os três scripts mexidos abrem na estrutura
nova.

**Com o dataset v4 do Drive** (o de 15 jogos não está lá), nos 4 jogos de validação:

| O que | Antes do merge (27/10) | Depois do merge (03/11) |
|---|---|---|
| Acerto/erro (`eval_shot_outcome.py`), GBM | 0,87 | 0,87 (igual) |
| v6 retreinado, validação F1 | 0,72 | 0,72 (igual) |
| `predict_shot_outcomes.py`: grava o JSON | quebrava | **grava** |
| De ponta a ponta: detectados / casam com arremesso real (46 reais) | 56 / 38 | 50 / 36 com a checagem da bola; 56 / 38 com `--no-ball-check` |
| De ponta a ponta: FG% previsto x real | 27% x 30% | **30% x 30%** com a checagem; 27% x 30% sem |
| Acerto/erro certo nos casados | 90% | 89% com a checagem; 90% sem |
| `--final-test` | — | para com "splits.json sem jogos de teste" (esperado na v4) |

**Checagem da bola no v6** (`verify_shot_events.py v6`, corte de 2,4 larguras do aro tirado só do
treino): F1 0,717 → **0,727**. Os falsos positivos caem de 18 para 13, e 2 arremessos reais se
perdem (precisão 0,68 → 0,74, recall 0,76 → 0,72). O ganho é menor que no v3 do João
(0,647 → 0,681), porque o v6 já erra menos. Os modelos v3 e v4 do João não estão no Drive, então os
números dele para esses modelos não foram repetidos aqui.

Para repetir: os mesmos passos de "Como repetir este teste" (abaixo), mais
`uv run python scripts/verify_shot_events.py v6` com o v6 salvo também como
`models/shooting/shot_gbm_v6.joblib` (o padrão do script compara o v3 com o v6).

## Teste com o dataset do Drive (27/10)

Dataset `datasets/shooting/v4` do Drive (11 jogos, 144 arremessos; hashes conferidos com o
`MANIFEST.json`), baixado em `backend/ai/data/shooting/` (fora do git). Vídeos: os de
`partidas_limpas/Dupla 1` no Drive, que batem com os caches. Exceções: o Jogo13 vem da pasta da
Dupla 2, o Jogo15 já estava na máquina e o LPB3_Jogo1 vem de `Limpos - Dupla 3`.

**Acerto/erro (João e Pedro).** `extract_ball_windows.py` → `shot_dataset.py outcome-features` →
`eval_shot_outcome.py`. Validação (Jogo4, 11, 12 e 16), 46 arremessos:

| Método | Acurácia | F1 make |
|---|---|---|
| Sempre erro | 0,70 | 0 |
| Regra da rede (Pedro) | 0,80 | 0,67 |
| **GBM bola + rede + fluxo** | **0,87** | **0,79** |

A documentação registra 0,92 com a v7, que tem mais arremessos anotados. Na v4, 20 arremessos estão
sem resultado e o LPB3_Jogo1 não tem aro, então fica fora.

**Modelo v6 (Carlos).** `shooting_experiments.py cache` → `shooting_temporal.py run
cnn_pw1_blend50_v3games`: CV F1 0,47 e **validação F1 0,72** (P 0,68, R 0,76), contra 0,65 na
documentação (dataset v2).

**De ponta a ponta (`predict_shot_outcomes.py`, v6 + GBM de acerto/erro)**, sem anotação: 56
arremessos detectados para 46 reais (38 casam). O FG% previsto foi de **27%, contra 30% real**, e o
acerto/erro bateu em **90%** dos arremessos casados.

| Jogo | FG% real | FG% previsto |
|---|---|---|
| LPB1_Jogo11 | 12% | 0% |
| LPB1_Jogo12 | 43% | 44% |
| LPB1_Jogo16 | 43% | 27% |
| LPB1_Jogo4 | 24% | 21% |

**Problemas encontrados**, nenhum causado pela integração (os scripts são iguais aos das branches
de origem):

- **`predict_shot_outcomes.py` quebra no fim, ao gravar o JSON.** A tabela sai na tela, mas o
  arquivo não é gravado (`TypeError: int64 is not JSON serializable`). `right` (linha 170) é soma de
  `numpy.bool_`; resolve com `int(...)`. **Corrigido pelo João em 28/10 e conferido em 03/11.**
- **`extract_ball_windows.py` não confere se o vídeo é o do cache.** O `outcome-features` confere
  (pelo número de frames). Se `videos/` tiver outra versão do vídeo com o mesmo nome, o cache de bola
  sai errado sem aviso. Aconteceu aqui com o Jogo12: a versão local tem 17161 frames e a do cache
  14971.
- **Há várias versões do mesmo jogo no Drive.** Exemplo: Jogo12 com 24451 frames (cortadas), 14971
  (Dupla 1) e 17161 (Dupla 2). A do dataset é a de `partidas_limpas/Dupla 1`, exceto o Jogo13, que
  é a da Dupla 2.
- **`shooting_experiments.py` e `shooting_temporal.py` carregam sempre os jogos 5, 7, 8 e 9**
  (`NEW_GAMES`), mesmo nos experimentos que não os usam, e esses jogos não estão na v4. Para rodar,
  foi usado um script de apoio fora do repo que zera `NEW_GAMES`.
- **Não há script para montar o cache de sequências** (`data/shooting/sequences/`), que o v6 exige.
  Ele foi montado chamando `load_game_sequences(..., build=True)`, cerca de 30 s por jogo.

### Como repetir este teste

**Vídeos certos de cada jogo** (Drive "Jogos do Torneio 3x3", conferidos pelo número de frames do
cache em `tracks/`). Coloque cada um em `backend/ai/videos/` com o nome que o cache espera:

| Jogo | Frames | Pasta no Drive | Nome em `videos/` |
|---|---|---|---|
| LPB1_Jogo1 | 15451 | `partidas_limpas/Dupla 1/Torneio 3x3 - LPB - 2` | `Jogo1_ICP_vs_JICS.mp4` |
| LPB1_Jogo2 | 13321 | idem | `Jogo2_GUARANI_vs_FÚRIA_B.mp4` |
| LPB1_Jogo3 | 18601 | idem | `Jogo3_FÚRIA_vs_ABPB.mp4` |
| LPB1_Jogo4 | 18031 | idem | `Jogo4_GUARANI_vs_JICS.mp4` |
| LPB1_Jogo11 | 18901 | `partidas_limpas/Dupla 1/Torneio 3X3 - LPB` | `LPB1_Jogo11_IMPERIAL_vs_MNC.mp4` |
| LPB1_Jogo12 | 14971 | idem | `Jogo12_OLIMPO_vs_MANÍACOS.mp4` |
| LPB1_Jogo13 | 13681 | `partidas_limpas/Dupla 2/Torneio 3X3 - LPB` | `Jogo13_ICP_vs_FÚRIA_B.mp4` |
| LPB1_Jogo14 | 14371 | `partidas_limpas/Dupla 1/Torneio 3X3 - LPB` | `Jogo14_GUARANI_vs_GUARANI_B.mp4` |
| LPB1_Jogo15 | 16321 | `partidas_limpas/Dupla 2/Torneio 3X3 - LPB` (a da Dupla 1 tem 17161) | `Jogo15_ICP_vs_FÚRIA.mp4` |
| LPB1_Jogo16 | 14911 | `partidas_limpas/Dupla 1/Torneio 3X3 - LPB` | `Jogo16_GUARANI_vs_ICP.mp4` |
| LPB3_Jogo1 | 14310 | `Limpos - Dupla 3 (bola em jogo)` (`Jogo1_GUARANI_vs_MANIACAS.mp4`) | `LPB3_Jogo1_GUARANI_vs_MANIACAS.mp4` |

O Jogo15 que estava na máquina tem 16321 frames e serviu. A versão da Dupla 2 não foi baixada
para conferir; ela é a mais provável, porque o nome usa a mesma grafia.

**Comandos** (em `backend/ai`, com o dataset do Drive em `data/shooting/`):

```bash
# acerto/erro
uv run python scripts/extract_ball_windows.py                 # ~25 min nos 11 jogos (CPU)
uv run python scripts/shot_dataset.py outcome-features        # use --video JOGO=CAMINHO se o nome não bater
uv run python scripts/eval_shot_outcome.py --save-model models/shooting/outcome_gbm.joblib

# modelo v6 (precisa dos dois scripts de apoio abaixo)
for g in LPB1_Jogo1 LPB1_Jogo2 LPB1_Jogo3 LPB1_Jogo4 LPB1_Jogo11 LPB1_Jogo12 LPB1_Jogo13 LPB1_Jogo14 LPB1_Jogo15 LPB1_Jogo16 LPB3_Jogo1; do
  uv run python scripts/shooting_experiments.py cache $g     # ~1,5 a 6 min por jogo
done
uv run python build_sequences.py LPB1_Jogo1 LPB1_Jogo2 LPB1_Jogo3 LPB1_Jogo13 LPB1_Jogo15 LPB3_Jogo1 LPB1_Jogo4 LPB1_Jogo11 LPB1_Jogo12 LPB1_Jogo16
uv run python run_v6_v4data.py run cnn_pw1_blend50_v3games --seeds 1                         # ~10 min
uv run python run_v6_v4data.py save cnn_pw1_blend50_v3games models/shooting/shot_gbm.joblib

# de ponta a ponta (lê os vídeos de videos/ pelo caminho do cache)
uv run python scripts/predict_shot_outcomes.py               # ~6 min; checagem da bola ligada (--no-ball-check desliga)
```

**Scripts de apoio** (não estão no repo; crie em `backend/ai/`):

```python
# build_sequences.py: monta data/shooting/sequences/ (o v6 exige e nenhum script do repo monta)
import sys
from pathlib import Path
sys.path.insert(0, str(Path.cwd()))
from src.actions.shot_dataset import ShotDatasetLayout
from src.actions.shot_dataset.sequence_cache import load_game_sequences
layout = ShotDatasetLayout(Path("data/shooting"))
for g in sys.argv[1:]:
    load_game_sequences(layout, g)
```

```python
# run_v6_v4data.py: roda shooting_temporal.py sem os jogos 5, 7, 8 e 9 (ausentes na v4)
import runpy, sys
from pathlib import Path
scripts = Path.cwd() / "scripts"
sys.path.insert(0, str(scripts)); sys.path.insert(0, str(Path.cwd()))
import shooting_experiments as se
se.NEW_GAMES = []
se.ALL_TRAIN = list(se.V3_GAMES)
sys.argv = [str(scripts / "shooting_temporal.py")] + sys.argv[1:]
runpy.run_path(sys.argv[0], run_name="__main__")
```

Nesta rodada, o modelo v6 e o GBM de acerto/erro foram salvos fora do repo. Nenhum arquivo de
código foi alterado.

## Como manter a branch atualizada

Quando alguém subir trabalho novo na própria branch:

```bash
git fetch origin
git switch integracao-auxiliar/issues20,23,24
git log --oneline HEAD..origin/<branch-da-pessoa>      # o que ainda não entrou
git merge --no-ff -c merge.directoryRenames=true origin/<branch-da-pessoa>
```

Cuidados (aconteceram nesta integração):

- **Estrutura antiga:** branches criadas antes do PR #25 ainda usam `scripts/`, `src/` e
  `experiments/` na raiz. Os arquivos vão para `backend/ai/` e os documentos para `docs/`.
- **Arquivos apagados sem conflito:** depois de cada merge, confira com
  `git diff --stat --diff-filter=D HEAD^1 HEAD`. A detecção de renomeação do git já apagou 8
  calibrações de `backend/ai/assets/calibration/`.
- **Conflitos de lógica:** o git não acusa quando duas mudanças compatíveis no texto quebram juntas
  (ex.: `extend_game_split` × conjunto de teste). Rode os testes depois de cada merge.

Se a `main` andar, traga as mudanças com `git merge origin/main` e rode os testes de novo.

## Testes

```bash
(cd libs/homography && uv run pytest)
(cd backend/api && uv run pytest)
(cd backend/ai && uv sync --python 3.12 && uv run pytest)   # o torch 2.8 não tem versão para o Python 3.14
(cd backend/ai && for t in experiments/homography_improvement/test_*.py experiments/homography_improvement/task4/test_task4.py; do uv run pytest -q "$t"; done)
(cd frontend && npm ci && npm run lint && npm run build && npx tsc --noEmit)
```
