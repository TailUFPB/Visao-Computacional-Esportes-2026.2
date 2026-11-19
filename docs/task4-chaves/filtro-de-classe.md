# Por que o cache de detecções usa só a classe `player`

Resultado negativo, medido em 2026-11-02/03. Registrado porque o código parece ter um defeito
óbvio e não tem: "consertar" não melhorou o rastreamento na medição (e custa mais caixas).

## O que parece ser o defeito

`paulista_pipeline.detect()` guarda no cache só as detecções cuja classe é `player`. O RF-DETR
fine-tuned tem 11 classes, e um jogador com a bola ou arremessando sai rotulado como
`player-in-possession`, `player-jump-shot`, `player-layup-dunk`, `player-shot-block` ou
`player-box-out`. A leitura natural é que o pipeline descarta justamente o jogador mais
importante da jogada.

## O que acontece quando se aceita todas as classes de jogador

Refiz o cache de detecções dos 12 trechos cegos aceitando as seis classes de jogador e rodei a
cadeia (pose, times, features, re-id, tracking congelado da rodada 2 + rodada 4). A comparação
abaixo é só de **teste1 e teste2, 8 dos 12 trechos**: o teste3 não foi medido nessa variante.

| teste1+teste2 (127 referências) | acertos | trocas | ? | perdidas |
|---|---|---|---|---|
| só `player` (como está) | **102** | 12 | 8 | 1 |
| todas as classes de jogador | **99** | 11 | 9 | 2 |

Três identidades corretas a menos, em 127. É uma diferença pequena, que pode estar dentro da
variação; o que a medida sustenta é que aceitar as outras classes **não melhora**, e não que
piora com certeza. As referências são as mesmas: com todas as classes aceitas, as 182
referências cegas mantêm o mesmo `detection_index` (medido). O provável motivo é que as caixas
novas entram depois das de `player` na ordem do detector, mas isso não foi conferido.

## Por quê

A mesma pessoa sai com dois rótulos: o RF-DETR devolve caixas quase idênticas com classes
diferentes (nos 4 trechos em que isso foi medido, 757 das 806 sobreposições com IoU ≥ 0,9).

Das 2.750 detecções que o filtro corrigido acrescenta (sobre ~80 mil):

- **1.901 (69%)** têm uma caixa `player` sobreposta no mesmo frame — é a mesma pessoa duas vezes
- **849 (31%)** não têm, mas a confiança mediana delas é **0,26**, e só 128 passam de 0,5

A 2.166 caixas da mesma classe sobrepostas a IoU ≥ 0,5 nos quatro trechos medidos, fundir por
IoU baixo não é saída: nessa faixa estão dois jogadores em disputa, que de fato se sobrepõem
muito. A assinatura da duplicata entre classes é IoU ≥ 0,9 (757 das 806 supressões nessa faixa).

E fundir é redundante: `tracking_v2.prepare()` já chama `tracking.deduplicate(items, .6)`, com a
mesma regra (maior confiança ganha). Somados aos filtros que já existem — `conf < 0.25`, árbitro,
fora de quadra —, o pipeline absorve 92% das caixas novas por conta própria:

| itens que chegam ao rastreador | 8 trechos |
|---|---|
| só `player` | 45.330 |
| todas as classes | 45.539 (**+209**) |

Classe das 209 que sobrevivem a tudo: `player-in-possession` 76, `player-shot-block` 64,
`player-jump-shot` 47, `player-layup-dunk` 30. Cada uma é um candidato novo na atribuição e
pode virar uma trilha curta que rouba id. **Hipótese, não medida:** parte delas é jogador no
ar ou em aglomeração, onde a homografia projeta o pé no lugar errado (pé acima do chão) e o
recorte de aparência sai distorcido. Ninguém conferiu a posição projetada dessas 209 caixas.

Ou seja: o filtro `player`-only já vinha fazendo, por acidente, o papel de um NMS entre classes.
Na maior parte das vezes o jogador com a bola também sai como `player` (1.901 das 2.750 caixas a
mais duplicam uma caixa `player`); o que as classes de ação acrescentam ao rastreador é 0,46%
de observações.

## Onde ainda pode valer

Não no filtro, e sim como **sinal**: a classe da detecção diz quem está com a bola. Isso serve a
eventos (posse, arremesso) e poderia entrar como custo no rastreamento — um jogador rotulado
`player-in-possession` em frames consecutivos é a mesma pessoa. Não foi testado.

## Como reproduzir

```sh
# cache alternativo + cadeia completa, e depois a medição nos dois conjuntos
.venv/bin/python experiments/homography_improvement/task4/r4_eval.py teste1 \
    --params experiments/homography_improvement/task4/r4_frozen.json
.venv/bin/python experiments/homography_improvement/task4/r4_eval.py teste1 \
    --params experiments/homography_improvement/task4/r4_frozen.json \
    --root outputs/task4_cls --references <referências>
```

Os parâmetros `--root` e `--references` do `r4_eval.py` foram acrescentados para isso: medir um
conjunto alternativo de caches sem mexer no que está publicado.
