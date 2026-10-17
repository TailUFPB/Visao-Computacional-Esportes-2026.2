# 0004 — Uma biblioteca canônica de homografia

**Status:** aceita (outubro de 2026)

## Contexto

Na rotação 2026.2 quatro duplas implementaram homografia em paralelo: solver de pontos, linhas e arcos
(Carlos), pontos fixos e refinamento por linhas pintadas (Pedro e João), tuner visual, camera guard e
avaliação por holdout (Thiago e Marco), e o benchmark comparando tudo no Paulista 3x3 (João Vitor
Chaves, task 4). Cada branch tinha sua cópia do modelo de quadra.

## Decisão

Juntar tudo em `libs/homography` (pacote `court_homography`), sem dependência do pipeline:

- o solver de pontos + linhas + arcos é o caminho padrão (melhor resultado no benchmark da task 4);
- o refinamento por linhas, a avaliação por holdout e o camera guard entram como módulos opcionais;
- os modelos de quadra (`half`, `fiba`) vão junto, como dados do pacote;
- `backend/ai` usa a biblioteca por adaptadores finos (`src/homography/`).

## Consequências

- Uma implementação para corrigir e testar; os testes sintéticos rodam sem vídeo.
- Serve para outros esportes de quadra trocando o JSON do modelo da quadra.
- Os scripts antigos continuam funcionando: caminhos `assets/court_3x3_*.json` são resolvidos para os
  modelos da biblioteca.
