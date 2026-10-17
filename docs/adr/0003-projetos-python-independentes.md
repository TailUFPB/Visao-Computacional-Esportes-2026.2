# 0003 — Projetos Python independentes em vez de workspace único

**Status:** aceita (outubro de 2026)

## Contexto

O repositório tem três projetos Python com necessidades muito diferentes: a IA (torch com CUDA, índice
de pacotes próprio, overrides do OpenCV), a API (três dependências, precisa caber numa função da
Vercel) e a biblioteca de homografia (numpy, opencv, scipy). Um workspace uv único resolve um só
`uv.lock` para todos.

## Decisão

Cada um tem seu `pyproject.toml`, `uv.lock` e `.venv`:

- `backend/ai` depende da biblioteca por caminho, em modo editável:
  `court-homography = { path = "../../libs/homography", editable = true }`.
- `backend/api` não depende de nenhum dos dois; compartilha só o contrato `results.json`.
- `libs/homography` é instalável sozinha (`pip install ./libs/homography`).

## Consequências

- O deploy da API na Vercel instala só o que a API usa.
- A biblioteca pode ser copiada para outro projeto sem trazer o pipeline.
- O formato do contrato existe em dois lugares (exportador da IA e schemas da API); o teste
  `backend/ai/tests/test_results_export.py` e os testes da API seguram a compatibilidade.
