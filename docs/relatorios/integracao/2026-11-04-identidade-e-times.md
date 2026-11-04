# Identidade do tracking do pipeline e time híbrido (04/11/2026)

Branch `integracao/unificacao`, itens 2.3 e 2.5 do plano de unificação. Responsável: Sarah.

## 2.3 — Identidade do BoT-SORT do `main_3x3.py` nas referências cegas da Task 4

**Pergunta.** O `main_3x3.py` usa o BoT-SORT do RF-DETR. O tracking v2 do Chaves (rodada 4) acertou
144 de 182 referências cegas (79%). Vale levar o v2 para o pipeline (item 2.4)?

**Protocolo.** As mesmas 295 referências da Task 4 (`experiments/homography_improvement/task4/references/`),
anotadas às cegas pelo Chaves. O rastreador roda com a configuração do `main_3x3.py` (confiança 0,5,
buffer de 3 s, 3 frames para confirmar um ID) sobre o cache de detecções de cada trecho, e a medida é
o mesmo `assess()` da Task 4. Script: `task4/production_tracker_eval.py`.

**O cache foi refeito aqui.** O do Chaves não está no Drive. Os trechos foram cortados com o mesmo
comando do `make_segments.sh` e as detecções saíram na GPU, não na CPU, como no original. As
referências apontam para o índice da detecção no cache, então um cache diferente mudaria a medida sem
erro nenhum. **Conferência:** a cor do recorte de cada referência pela regra de cor do jogo
concorda com o time da pessoa anotada em 230 de 281 (82%, perto do acerto da regra: 92% na E2 e 72%
na Final). Com o índice deslocado em 1, a concordância cai para 115 de 250 (46%). O cache casa com
as referências.

| Grupo | Refs | BoT-SORT do pipeline: certos / trocas | Tracking v2, rodada 4: certos / trocas |
|---|---|---|---|
| Desenvolvimento | 113 | 67 (59%) / 48 | 99 / 11 |
| Teste 1 | 58 | 35 / 23 | 45 / 7 |
| Teste 2 | 69 | 46 / 24 | 57 / 5 |
| Teste 3 | 55 | 34 / 23 | 42 / 5 |
| **Testes cegos** | **182** | **115 (63%) / 70** | **144 (79%) / 17** |

O tracking original do Thiago, na mesma conta, deu 106 (58%) e 31 trocas.

**Conclusão.** O v2 acerta 16 pontos a mais e troca 4 vezes menos que o pipeline atual. O item 2.4
(`--tracker v2`) se justifica.

**Limites.**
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
