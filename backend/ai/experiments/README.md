# experiments — experimentos isolados

Código de pesquisa que **não** faz parte do pipeline principal. Fica aqui até virar uma etapa do
`main_3x3.py` ou uma biblioteca em `libs/`. Cada experimento tem seu README com como reproduzir e onde
estão os resultados.

| Pasta | Tema | Autores | Situação |
|---|---|---|---|
| [`homography_improvement/`](homography_improvement/README.md) | homografia automática por linhas pintadas, tracking v2 com Re-ID (OSNet), camera guard, teste com o Paulista 3x3 | Thiago e Marco (issue #20) | o camera guard e a avaliação por holdout foram para `libs/homography`; tracking v2 segue experimental |
| [`homography_improvement/task4/`](homography_improvement/task4) | benchmark dos métodos de calibração, filtro de quadra, times e tracking no Paulista | João Vitor Chaves (issue #23) | resultados em [`docs/relatorios/chaves/task4`](../../../docs/relatorios/chaves/task4/README.md); escolheu o solver de pontos+linhas+arcos como canônico |

Relatórios de cada dupla: [`docs/relatorios/`](../../../docs/relatorios/README.md).

## Regras

- Pesos, vídeos, caches e saídas ficam fora do git (`outputs/`, `models/`, `videos/`).
- Um experimento não é importado pelo pipeline. Quando uma ideia se provar, mova o código para
  `src/` (ou `libs/`) com testes e deixe aqui só o registro.
- Escreva no README o comando exato, os dados usados e o número obtido.
