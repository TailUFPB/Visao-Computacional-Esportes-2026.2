# Contrato `results.json` (versão 1)

O único ponto de contato entre a IA e o resto do sistema. A IA (`backend/ai`) escreve este arquivo em
`outputs/<video>/stats/results.json`; a API (`backend/api`) o recebe em `POST /v1/ingest`, valida e
grava no Supabase; o site lê os mesmos campos pela API.

| Lado | Arquivo |
|---|---|
| quem gera | `backend/ai/src/export/results.py` (`build_results`) |
| quem valida | `backend/api/spotai_api/schemas.py` (`IngestPayload`, `extra="forbid"`) |
| quem exibe | `frontend/src/lib/types.ts` |
| onde fica | `supabase/migrations/*_schema_inicial.sql` (`ingest_game`) |

Mudou um campo? Mude os quatro arquivos no mesmo PR e rode os testes de `backend/ai`
(`test_results_export.py`) e `backend/api`. Mudança incompatível = `schema_version: 2`.

## Convenções

- **Unidades**: distâncias em metros, velocidades em km/h, áreas em m², tempos em segundos.
- **Coordenadas da quadra**: `x` ao longo da linha de fundo (0 a `court_width_m`), `y` a partir da
  linha de fundo em direção ao meio da quadra (0 a `court_length_m`). Quadra FIBA 3x3: 15 × 11 m.
- **Heatmap**: grade de contagens, células de `cell_m` metros (0,5). `grid[linha][coluna]`,
  linha = faixa de `y` (a partir da linha de fundo), coluna = faixa de `x`. Valores são números de
  frames, não normalizados; o site normaliza na hora de desenhar.
- **IDs**: `track_id` é o ID do rastreador. Um mesmo atleta pode ter mais de um ID quando o tracking o
  perde (oclusão, saída de quadra). `team_key` é `"0"` (uniforme claro) ou `"1"` (escuro).

## Exemplo (resumido)

```json
{
  "schema_version": 1,
  "game": {
    "slug": "ifpb-x-bsl-2026-09-20",
    "title": "IFPB x BSL",
    "league": "LPB 3x3",
    "played_at": "2026-09-20",
    "video_url": "https://drive.google.com/...",
    "court_template": "fiba",
    "court_width_m": 15.0,
    "court_length_m": 11.0,
    "fps": 30.0,
    "duration_s": 600.0
  },
  "teams": [
    { "key": "0", "name": "IFPB", "color": "#e8f1ff", "distance_m": 2679.4,
      "heatmap": { "cell_m": 0.5, "grid": [[0, 3, 1], [2, 7, 4]] } }
  ],
  "players": [
    { "track_id": 5, "team_key": "0", "label": null,
      "distance_m": 958.2, "avg_speed_kmh": 7.0, "max_speed_kmh": 18.5,
      "area_m2": 56.1, "active_time_s": 491.0, "frames": 14730,
      "heatmap": { "cell_m": 0.5, "grid": [[0, 1], [4, 2]] } }
  ],
  "shots": [
    { "frame": 1842, "track_id": 5, "x_m": 9.4, "y_m": 6.1, "result": null }
  ],
  "heatmap": { "cell_m": 0.5, "grid": [[0, 3], [9, 12]] },
  "run": { "pipeline_version": "3x3-0.1", "params": { "play_depth": 11.0 } }
}
```

## Campos

### `game`

| Campo | Tipo | Regra |
|---|---|---|
| `slug` | texto | `^[a-z0-9][a-z0-9-]{1,80}$`; identifica o jogo na URL. Reenviar o mesmo slug **substitui** o jogo |
| `title` | texto | 1 a 200 caracteres |
| `league` | texto ou `null` | até 120 |
| `played_at` | data `AAAA-MM-DD` ou `null` | |
| `video_url` | texto ou `null` | link do vídeo (Drive/YouTube); o vídeo não é hospedado |
| `court_template` | texto | `fiba` (15 × 11 m) ou `half` (meia quadra do 5x5) |
| `court_width_m`, `court_length_m` | número | > 0 e ≤ 100 |
| `fps` | número ou `null` | > 0 e ≤ 240 |
| `duration_s` | número ou `null` | ≥ 0 |

### `teams[]` (até 10)

`key`, `name`, `color` (`#rrggbb` ou `null`), `distance_m` (soma dos jogadores), `heatmap` opcional.

### `players[]` (até 1000)

`track_id` (≥ 0), `team_key` (ou `null` se não foi atribuído), `label` (nome, quando alguém
identificar o atleta), `distance_m`, `avg_speed_kmh`, `max_speed_kmh`, `area_m2`, `active_time_s`,
`frames` e `heatmap` opcional.

### `shots[]` (até 2000)

`frame`, `track_id` (ou `null`), `x_m`, `y_m` e `result`: `"make"`, `"miss"` ou `null` (sem
classificação: a calibração não tem o aro ou faltam os modelos de acerto/erro, ver
`docs/modelos/arremesso.md`).

### `heatmap`, `run`

`heatmap` é o mapa de todos os jogadores juntos. `run` registra a versão do pipeline e os parâmetros
usados, para saber depois como aquele jogo foi processado.

## Limites

Cada grade tem no máximo 200 × 200 células. O corpo de uma requisição na Vercel é limitado a 4,5 MB;
cada jogador com heatmap ocupa cerca de 2 a 3 KB, então mesmo um jogo com centenas de IDs fica bem abaixo
disso (os jogos de demonstração, com 6 jogadores, têm 16 KB).
