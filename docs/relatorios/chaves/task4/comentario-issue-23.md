## Task 4 — versão do Chaves

Branch `feature/integracao-paulista/chaves`: `feature/prep-video/joao-sarah` (já com o código do Carlos) + merge de `feature/validacao-pipeline/thiago-marco`. Relatório completo em `docs/task4-chaves/README.md`.

**Dados:** as duas partidas do Paulista, 3 trechos de 60 s cada (início, meio, fim), a 15 fps.

### Calibração (cliques de conferência, fora do ajuste)

| Partida | Solver do Carlos | Só pontos | Carlos + linhas (Thiago) | Automático (Thiago) |
|---|---|---|---|---|
| E2 | **5,4 cm / 3,1 px** | 9,1 cm / 7,5 px | 6,1 cm / 3,4 px | falha |
| Final | **7,4 cm / 3,6 px** | 7,3 cm / 4,0 px | 6,6 cm / 2,8 px | falha |

Medianas. O automático pelo garrafão falha nos dois vídeos (garrafão cortado / orientação ambígua).

### Identidades: tracking v2 no teste cego

113 referências anotadas sobre recortes de detecções, antes de rodar o tracking (5 frames numa janela de ~14 s por trecho).

| | Refs | Antes: certos / trocas | Depois: certos / trocas |
|---|---|---|---|
| E2, 2 trechos cegos | 47 | 42 / 3 | 42 / 3 |
| Final, 3 trechos cegos | 42 | 23 / 9 | 22 / 12 |
| Trecho de desenvolvimento (E2) | 24 | 14 / 4 | 16 / 4 |

Na Final, as faixas de cor foram medidas em atletas de 2 dos 3 trechos, o que pode deixar otimista o acerto absoluto desses dois trechos. O antes/depois continua comparável.

O "depois" (time escolhido pela maior margem de cor) melhorou o trecho de desenvolvimento, mas **não generalizou** nos cegos. Fica como opção, desligado por padrão.

### Times (rótulos CVAT)

As regras de cor por jogo acertam 92 % na E2 e 72 % na Final. O `TeamClassifierColor` do Carlos, por detecção, acerta 77 % e 49 %.

### Código do Carlos

- **Adota:** solver de calibração com o modelo FIBA 3x3; ferramenta de calibração.
- **Adota em parte:** `CourtFilterStep`. É equivalente ao limite do Thiago (0 discordâncias em 42 mil pessoas), e o limite passou para a config.
- **Não adota:** `TeamClassifierColor` (perdeu nas duas partidas), `StaticHomographyStep` e `main_3x3.py` (integrar o tracking v2 neles seria feature nova).

### Código

- `run_game.py`: pipeline por CLI em qualquer corte.
- `weights.py`: pesos num lugar só.
- `game_config.py` + `configs/`: cores, arbitragem, quota e limites de quadra por jogo.
- Testes antigos e novos passam (30).

### Generalizou / quebrou / ajustar

- **Generalizou:** a calibração do Carlos e o tracking na E2 (89 % das referências cegas).
- **Quebrou:** a calibração automática; a Final (55 %), com o azul listrado lido como branco, a arbitragem dentro da quadra e a sobreposição no garrafão.
- **Ajustar:** votos de time por track, quota que bloqueia substituições, frente e costas da camisa, teste cego maior e com mais de um anotador.
