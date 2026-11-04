# Identidade do tracking do pipeline e time híbrido (04/11/2026)

Branch `integracao/unificacao`, itens 2.3 e 2.5 do plano de unificação. Responsável: Sarah.

## 2.3 — Identidade do BoT-SORT do `main_3x3.py` nas referências cegas da Task 4

**Pergunta.** O `main_3x3.py` usa o BoT-SORT do RF-DETR. O tracking v2 do Chaves (rodada 4) acertou
144 de 182 referências cegas (79%). Vale levar o v2 para o pipeline (item 2.4)?

**Protocolo.** As mesmas 295 referências da Task 4 (`experiments/homography_improvement/task4/references/`),
anotadas às cegas pelo Chaves. O rastreador roda com a configuração do `main_3x3.py` (confiança 0,5,
buffer de 3 s, 3 frames para confirmar um ID) sobre o cache de detecções de cada trecho, e a medida é
o mesmo `assess()` da Task 4. Script: `task4/production_tracker_eval.py`.

**O cache foi refeito aqui, e não casa com as referências.** O do Chaves não está no Drive. Os
trechos foram cortados com o mesmo comando do `make_segments.sh` e as detecções saíram de novo. As
referências apontam para o índice da detecção no cache, então um cache diferente muda a medida sem
erro nenhum.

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

**Números suspensos.** Neste cache, o BoT-SORT do pipeline deu 115 de 182 (63%) nos testes cegos. O
tracking v2 congelado da rodada 2, rodado aqui com o mesmo protocolo do Chaves, deu 73 de 113 no
desenvolvimento e 109 de 182 nos testes; nos dados do Chaves foram 99 e 142. Como o v2 não se
reproduz, nenhum dos dois números serve para decidir o item 2.4 (`--tracker v2`). A decisão fica
para quando houver os `outputs/task4/<trecho>/cache/detections.jsonl` originais do Chaves.

**Limites (valem também para a medida refeita).**
- O cache só tem a classe `player`. No pipeline, árbitros e as outras classes de jogador também
  vão ao rastreador. A medida aproxima o pipeline, não o reproduz.
- Os trechos têm 15 fps; o pipeline roda a 30 fps. O buffer foi mantido em 3 s.
- Anotação única, de uma pessoa (como na Task 4).

**Reproduzir** (em `backend/ai`, com os trechos em `videos/paulista/trechos/`):

```bash
.venv/bin/python experiments/homography_improvement/run_game.py --video videos/paulista/trechos/<trecho>.mp4 detect
.venv/bin/python experiments/homography_improvement/task4/production_tracker_eval.py testes --per-clip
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
