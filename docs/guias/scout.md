# Scout: do YouTube ao site

O Scout acha jogos de basquete 3x3 nos canais monitorados, processa com o pipeline
(`main_3x3.py`) e publica no site. Ele automatiza o fluxo manual descrito em
[video-externo.md](video-externo.md); os passos que dependem de gente continuam com gente.

É um fluxo com etapas fixas em código. O modelo de linguagem entra em um ponto só: a triagem,
que lê título e descrição e decide se o vídeo é um jogo de 3x3.

## O que ele faz sozinho e o que não faz

| Etapa | Automática? |
|---|---|
| Achar vídeos novos nos canais | sim (só metadados, via YouTube Data API) |
| Decidir se é jogo de 3x3 e extrair liga, times e data | sim (triagem com LLM) |
| Obter o arquivo do jogo | o parceiro entrega numa pasta; baixar do YouTube só com autorização |
| Tirar trechos fora do plano aberto | sim (`Corte_videos`) |
| Calibrar a quadra | reaproveita uma calibração do mesmo ginásio se o enquadramento conferir; senão é manual |
| Rodar o pipeline | sim |
| Publicar | sim, se passar nos limiares de qualidade; senão vai para revisão |
| Nomear os times | não: o pipeline ordena por cor de uniforme; quem revisa informa no `approve` |
| Separar as partidas de uma transmissão longa | não: recorte por partida continua manual |

Com os problemas conhecidos do rastreamento (centenas de IDs por jogo, arremessos em excesso),
quase todo jogo cai em revisão hoje. A publicação automática passa a acontecer conforme o
pipeline melhora, sem mudar o Scout.

## Vídeos de terceiros e as regras do YouTube

As políticas da API do YouTube proíbem baixar ou guardar cópias de vídeo sem aprovação por
escrito do YouTube (Developer Policies, III.E.1). A permissão do dono do canal resolve o direito
autoral, mas não essa cláusula. Por isso:

- canais `third_party` nunca são baixados: os jogos viram sugestões para o time pedir autorização;
- em canais `partner`, o caminho recomendado é o parceiro entregar o arquivo original;
- `allow_download = true` existe para quando o dono do canal autorizou, e fica desligado por padrão.

## Configuração (uma vez)

De `backend/ai/`:

1. Copie `scout/channels.example.toml` para `scout/channels.toml` e cadastre os canais. O
   `channel_id` começa com `UC` (no YouTube: "Compartilhar canal" > "Copiar ID do canal").
2. No `.env`, preencha `YOUTUBE_API_KEY` (YouTube Data API v3, no Google Cloud Console),
   `FEATHERLESS_API_KEY` (triagem), e os já usados `SPOTAI_API_URL` e `SPOTAI_INGEST_TOKEN`.
   `SCOUT_WEBHOOK_URL` é opcional e recebe o resumo de cada execução (Discord ou Slack).
3. Combine com o parceiro a pasta de entrega (`file_source`). O nome do arquivo precisa conter o
   id do vídeo no YouTube, por exemplo `IFPB_x_BSL [dQw4w9WgXcQ].mp4`.

A cota padrão da API do YouTube é de 10.000 unidades por dia. Listar os uploads de um canal
custa 2; cada busca por palavra-chave (`search_queries`) custa 100.

## Triagem: provedor e gasto

A triagem usa a Featherless por padrão, com o modelo `microsoft/phi-4`: cerca de US$ 0,00006 por
vídeo, cobrado por uso. Para trocar, use `triage_provider` e `triage_model` em `[settings]`, ou
`--triage-provider anthropic` nos comandos `run` e `discover` (aí a chave é `ANTHROPIC_API_KEY`).

O gasto tem três travas:

- `triage_budget_usd_per_run` (padrão US$ 0,05): ao atingir, os vídeos restantes ficam para a
  próxima execução;
- `min_credits_usd` (padrão US$ 1,00): com saldo abaixo disso a triagem não roda;
- vídeos curtos são rejeitados antes de qualquer chamada, e cada vídeo é triado uma vez só.

O relatório de cada execução mostra o gasto e o saldo. Para ver o saldo a qualquer momento, faça
um GET em `https://api.featherless.ai/v1/plan` com a chave; a consulta é gratuita.

## Uso

```bash
uv run python scripts/scout.py run        # execução completa; é o que o agendador chama
uv run python scripts/scout.py status     # resumo da fila
uv run python scripts/scout.py status --state suggested
uv run python scripts/scout.py review     # jogos que não passaram nos limiares
uv run python scripts/scout.py approve <video_id> --team 0=IFPB --team 1=BSL
uv run python scripts/scout.py reject <video_id> --reason "câmera tremida"
```

`run` descobre, faz a triagem, busca os arquivos entregues e processa até `max_jobs_per_run`
jogos. O relatório fica em `scout/reports/`. Os comandos `discover` e `process` rodam as duas
metades separadamente.

### Quando o jogo para em "aguardando calibração"

O `status --state awaiting_calibration` mostra o comando. Em resumo:

```bash
uv run python scripts/calibrate_3x3_court.py --video "<vídeo limpo indicado>"
uv run python scripts/scout.py process <video_id> --calibration assets/calibration/<video>.json
```

Se esse ginásio vai se repetir, cadastre o JSON em `calibrations` do canal. O Scout só o
reaproveita se o vídeo em que a calibração foi feita estiver nesta máquina e os frames do jogo
novo registrarem contra ele (`CameraGuard`).

### Aprovar e rejeitar

- `approve` em uma **sugestão** libera o jogo para a fila (use depois de conseguir a autorização).
- `approve` em um jogo **em revisão** publica no site. Confira antes o `teams_check.png` que o
  `review` aponta e informe os nomes dos times: `0` é o uniforme claro, `1` o escuro.
- `reject` descarta o vídeo de vez.

## Estados

```
discovered -> rejected | suggested | awaiting_file
suggested -> awaiting_file | rejected              (approve / reject)
awaiting_file -> prepared -> ready | awaiting_calibration
awaiting_calibration -> ready                      (process --calibration)
ready -> processed -> published | in_review
in_review -> published | rejected                  (approve / reject)
```

Uma etapa que falha três vezes seguidas leva o vídeo para `failed`, com o motivo. A fila fica em
`scout/scout.db` (SQLite) e cada etapa grava o que produziu antes de mudar de estado, então uma
execução interrompida continua de onde parou.

## Limiares de qualidade

Ficam em `[quality]` no `channels.toml`. Um jogo só é publicado sem revisão se passar em todos:

| Limiar | Padrão | O que pega |
|---|---|---|
| `max_reprojection_error_m` | 0,3 m | calibração ruim |
| `min_kept_fraction` | 60% | transmissão com replay demais |
| `min_players` / `max_players` | 4 a 10 | IDs fragmentados |
| `min_duration_s` / `max_duration_s` | 300 a 1800 s | arquivo com várias partidas |
| `max_shots_per_minute` | 8 | arremessos em excesso (ou nenhum) |
| `max_speed_kmh` | 32 | velocidade travada no teto do cálculo |

## Agendar no Windows

O `run` usa um arquivo de trava (`scout/scout.lock`), então duas execuções não disputam a GPU.
Para rodar toda madrugada, crie a tarefa uma vez (ajuste o caminho):

```powershell
schtasks /Create /TN "SpotAI Scout" /SC DAILY /ST 02:00 /TR "cmd /c cd /d C:\caminho\backend\ai && uv run python scripts\scout.py run"
```

## Código

`backend/ai/src/scout/`: `config`, `store` (fila e máquina de estados), `youtube`, `triage`,
`discover`, `acquire`, `prepare`, `calibration`, `process`, `quality`, `jobs`, `runner`, `report`.
Testes em `backend/ai/tests/test_scout_*.py`; rodam sem GPU, sem ffmpeg e sem rede.
