# Branch de integração — situação atual

Branch: `integracao-auxiliar/issues20,23,24`. Responsável: Marco Filho.
Última atualização: 22/10/2026.

## Status: aguardando, sem PR

A branch reúne o trabalho de todas as branches com commits fora da `main` (Carlos, João Sampaio e
Pedro, Chaves, Marco). Ela foi testada e está funcionando, mas **não tem PR e não deve ser mesclada
na `main` por enquanto**:

1. **Faltam dados para testar de ponta a ponta** o acerto/erro (João e Pedro), o modelo de arremesso
   v6 (Carlos) e a Task 4 nos vídeos do Paulista (Chaves). Dessas partes só rodaram os testes
   automáticos, que passaram.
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

## O que falta para abrir o PR

| Pendência | Com quem | Situação |
|---|---|---|
| Dataset de arremessos (`data/shooting/`) disponível, para rodar acerto/erro e o modelo v6 | João Sampaio, Pedro, Carlos | perguntado na [#20](https://github.com/TailUFPB/Visao-Computacional-Esportes-2026.2/issues/20); a #24 deixa "Dataset versionado fora do git" em aberto |
| Cortes do Paulista e caches de inferência, para rodar a Task 4 | Chaves (caches), Sarah e Chaves (cortes) | os cortes estão no Drive da Dupla 3; o local dos caches não está documentado |
| Testar acerto/erro, v6 e Task 4 de ponta a ponta nesta branch | Marco | depende dos dois itens acima |
| Definir como a integração entra na `main` | equipe | em aberto |
| Trabalho novo do Thiago e da Sarah na #23 | Thiago, Sarah | nada novo até 22/10; se surgir, entra por merge nesta branch |
| Branch do Carlos (`arremesso-fila-diagnosticos`) | Carlos | sem PR, pode estar em andamento; commits novos entram por merge |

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
