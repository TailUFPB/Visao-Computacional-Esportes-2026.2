# Identidade do tracking do pipeline e time híbrido (04/11/2026)

Branch `integracao/unificacao`, itens 2.3 e 2.5 do plano de unificação. Responsável: Sarah.

## 2.3 — Identidade do BoT-SORT do `main_3x3.py` nas referências cegas da Task 4

**Pergunta.** O `main_3x3.py` usa o BoT-SORT do RF-DETR. O tracking v2 do Chaves (rodada 4) acertou
144 de 182 referências cegas (79%). Vale levar o v2 para o pipeline (item 2.4)?

**Protocolo.** As mesmas 295 referências da Task 4 (`experiments/homography_improvement/task4/references/`),
anotadas às cegas pelo Chaves. O rastreador roda com a configuração do `main_3x3.py` (confiança 0,5,
buffer de 3 s, 3 frames para confirmar um ID) sobre o cache de detecções de cada trecho, e a medida é
o mesmo `assess()` da Task 4. Script: `task4/production_tracker_eval.py`.

**Cache.** As referências apontam para o índice da detecção no cache, então um cache diferente muda a
medida sem erro nenhum. A medida vale no cache original do Chaves (pacote
`task4-paulista-2026-11-03.tar.gz` no Drive de vídeos, 126 arquivos conferidos pelo manifesto): nele, o
`r4_eval.py testes --params task4/r4_frozen.json` reproduz exatamente os números do Chaves (144 certos,
17 trocas, 0 piscadas).

| Grupo | Refs | BoT-SORT do pipeline: certos / trocas | Tracking v2, rodada 4: certos / trocas |
|---|---|---|---|
| Desenvolvimento | 113 | 78 (69%) / 31 | 99 / 11 |
| Teste 1 | 58 | 39 / 18 | 45 / 7 |
| Teste 2 | 69 | 53 / 14 | 57 / 5 |
| Teste 3 | 55 | 42 / 11 | 42 / 5 |
| **Testes cegos** | **182** | **134 (74%) / 43** | **144 (79%) / 17** |

O tracking original do Thiago, na mesma conta, deu 106 (58%) e 31 trocas.

**Conclusão.** O v2 acerta 10 referências a mais e troca 2,5 vezes menos. A diferença em acertos é
pequena (empata no teste 3); a que importa para as estatísticas por jogadora é a de trocas, porque
cada troca mistura distância e arremessos de duas pessoas. O item 2.4 (`--tracker v2`) se justifica
pelas trocas.

**Antes do cache original, a medida saiu errada.** O cache foi refeito aqui com o mesmo comando do
`make_segments.sh` e não casa com as referências:

- A primeira conferência foi pela cor: a regra de cor do jogo concorda com o time da pessoa anotada
  em 230 de 281 referências (82%); com o índice deslocado em 1, cai para 46%. Isso pareceu suficiente,
  mas a cor não pega troca entre duas pessoas do mesmo time.
- A conferência visual desmente: na folha com os recortes de cada pessoa anotada no trecho E2 30 s,
  uns 4 dos 22 recortes são de outra pessoa (camisa preta em "W5", camisa 5 em "W19", camisa branca
  em "B06").
- Refazer a detecção na CPU, como no original, não resolve: no trecho E2 30 s, os recortes das
  referências saem iguais aos da GPU, embora os dois caches difiram em 158 de 900 frames.
- O `evaluate` do próprio `run_game.py` dá o mesmo número que o `assess()` deste script no trecho
  E2 30 s (15 certos, 7 trocas). A medida está certa; o que está errado é o cache.

- No cache refeito, o BoT-SORT deu 115 de 182 (63%) e o v2 da rodada 2 deu 109 de 182, os dois
  abaixo do que dão no cache original. Medida de identidade só vale no cache exato em que a
  referência foi anotada.

**Limites.**
- O cache só tem a classe `player`. No pipeline, árbitros e as outras classes de jogador também
  vão ao rastreador. A medida aproxima o pipeline, não o reproduz.
- Os trechos têm 15 fps; o pipeline roda a 30 fps. O buffer foi mantido em 3 s.
- Anotação única, de uma pessoa (como na Task 4).

**Reproduzir** (em `backend/ai`, com o pacote do Chaves extraído em `<pacote>`):

```bash
.venv/bin/python experiments/homography_improvement/task4/r4_eval.py testes \
    --params experiments/homography_improvement/task4/r4_frozen.json --root <pacote>/outputs/task4
.venv/bin/python experiments/homography_improvement/task4/production_tracker_eval.py testes --per-clip \
    --root <pacote>/outputs/task4 --videos <pacote>/videos/paulista/trechos
```

## 2.5 — Time híbrido: não entra

O híbrido do Chaves reconhece o árbitro por uma regra de cor da camisa e separa os 2 times só entre
os demais. Medido nos quadros anotados no CVAT (`outputs/<jogo>/eval/`), a regra verde da
arbitragem do Paulista:

| Jogo | Árbitros reconhecidos | Jogadores tomados por árbitro |
|---|---|---|
| Paulista E2 | 51 de 58 | 14 de 461 |
| Paulista Final | 24 de 36 | 4 de 352 |
| LPB Jogo8 | 0 de 6 | 0 |

A regra teria de ser escrita para cada jogo. Hoje, por jogo, só se escolhe `--color-groups`. Na
tabela do próprio Chaves, o acerto empata com o que o pipeline já tem (94,0% contra 94,3% na E2;
86,9% contra 86,9% na Final). O voto com decaimento já é o padrão (`--vote-decay 0.95`). Fica como
está.
