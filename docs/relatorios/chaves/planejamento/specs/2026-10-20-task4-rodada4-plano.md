# Plano — rodada 4 (spec: `2026-10-20-task4-rodada4-design.md`)

1. **Métrica de piscada.** `offline_refine.flicker(rows)`: piscadas, fração com ID, frames com 6 IDs.
   Teste com linhas sintéticas. Medir a rodada 2 congelada nos 14 trechos (linha de base).
2. **Preenchimento.** `offline_refine.fill(rows, features, max_gap)`: lacunas curtas recebem a detecção
   mais sobreposta à caixa interpolada (húngaro por frame) ou a posição interpolada marcada.
   Testes: lacuna com detecção `?`, lacuna sem detecção, detecção disputada por dois IDs, lacuna longa
   não preenchida, time oposto recusado.
3. **Religação.** `offline_refine.relink(rows, features, embeddings, ...)`: contatos entre companheiras,
   comparação antes/depois por média de embeddings, permutação com margem. Testes: troca sintética
   desfeita; sem troca, nada muda; margem segura empate.
4. **Etapa `refine` no `run_game.py`** (lê o tracking, grava `<nome>_refined.jsonl`), vídeo com as
   interpoladas desenhadas tracejadas. Script `task4/r4_refine.sh`.
5. **Rodada 4, teste 3:** trechos novos, folhas, anotação cega, commit antes de qualquer tracking.
6. **Desenvolvimento:** varrer parâmetros nos 6 trechos; congelar em `task4/r4_frozen.json` com commit.
7. **Testes:** rodar a congelada nos testes 1, 2 e 3; resumo (`r2_summary.py` com o grupo teste r4 e as
   métricas de piscada).
8. **Docs e vídeo:** README seção 9, comentário da issue, vídeo antes/depois.
