# 0001 — A IA roda localmente e publica resultados

**Status:** aceita (outubro de 2026)

## Contexto

O pipeline usa torch, RF-DETR, YOLO e modelos de pose: alguns GB de dependências e pesos, e GPU para
processar um jogo em tempo razoável (~6 frames/s numa RTX 4050). A meta do projeto é custo zero.

- Funções da Vercel não têm GPU e o pacote Python é limitado a 500 MB descompactado.
- GPUs na nuvem gratuitas (Colab, Kaggle) não servem como backend permanente.
- Um jogo é processado uma vez; o resultado é lido muitas vezes.

## Decisão

A IA roda no PC com GPU da equipe, como linha de comando. Ela gera `results.json` e o envia para a API
com `scripts/publish_results.py`. O site nunca dispara inferência.

## Consequências

- Custo zero e sem limite de tempo de processamento.
- Publicar um jogo novo depende de alguém da equipe rodar o pipeline (não há upload de vídeo pelo site).
- O contrato `results.json` vira a fronteira estável entre IA e web; mudar o modelo não exige mexer
  no site.
- Se um dia houver GPU paga ou um servidor da universidade, basta um worker que rode o mesmo comando e
  chame o mesmo `POST /v1/ingest`.
