# Anotação de identidade por um segundo anotador

As referências de identidade da Task 4 (`experiments/homography_improvement/task4/references/`)
foram anotadas por uma pessoa só. Uma segunda anotação, feita sem olhar a primeira, mede quanto
dá para confiar nelas. Leva cerca de 10 minutos por trecho.

## O que olhar

Para cada trecho existem 5 folhas em `outputs/task4/<trecho>/sheets/frame_0300.jpg` … `frame_0510.jpg`
(geradas por `task4/identity_sheets.py`). Cada folha mostra o frame com as caixas numeradas
(`det 0`, `det 1`, …) e, embaixo, o recorte ampliado de cada caixa. Não olhe o vídeo do tracking
nem o JSON de referências existente.

## Regras (as mesmas da primeira anotação)

- Dê um nome livre a cada pessoa (por exemplo `B8`, `W_ruiva`, `A13`) e use o mesmo nome nas 5 folhas
  do trecho. Os nomes não precisam bater com os da primeira anotação: a comparação é por pares
  ("mesma pessoa?"), não pelo nome.
- Só anote quem dá para identificar com segurança: número, cabelo, tênis, ou eliminação entre as 3
  de cada time em quadra.
- Deixe de fora caixas duplicadas, sobrepostas ou ambíguas, árbitros, reservas e público.
- Só entra quem aparece em 2 ou mais folhas.

## Formato

Um JSON por trecho, com o mesmo nome do arquivo da primeira anotação:

```json
{"note": "segunda anotação, <nome>, <data>",
 "references": [{"frame": 300, "detection_index": 0, "person": "B8"}, ...]}
```

## Comparar

```bash
.venv/bin/python experiments/homography_improvement/task4/compare_annotators.py \
    experiments/homography_improvement/task4/references/<trecho>.json <pasta da segunda anotação>/<trecho>.json
```

`concordancia_pares` é a fração de pares de referências em que os dois anotadores concordam sobre
"mesma pessoa / pessoas diferentes"; `jaccard_mesma_pessoa` olha só os pares que alguém chamou de
"mesma pessoa" e é a medida mais exigente.
