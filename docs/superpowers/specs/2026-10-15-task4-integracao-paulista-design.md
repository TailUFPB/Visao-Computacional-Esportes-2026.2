# Task 4 (issue #23) — versão do Chaves: homografia + identificação nas partidas do Paulista

Data: 2026-10-15 · Branch: `feature/integracao-paulista/chaves` · Prazo: hoje.

## Intenção

Cada integrante (Sarah, Thiago, Marco, Chaves) entrega uma Task 4 completa e
independente, e o grupo compara os resultados. Esta é a versão do Chaves. Não
há feature nova: integrar o que existe (homografia de Marco/Thiago, cortes e
calibrações de Sarah/Chaves, código do Carlos), medir em dados ainda não usados
e melhorar o código existente.

## Objetivos (critério de pronto da issue)

1. Duas partidas do Paulista calibradas, com erro de reprojeção em px e em m
   nominal por corte.
2. Tracking v2 rodado em todos os cortes processados, com IDs corretos e trocas
   medidos num teste cego anotado nesta versão.
3. Antes e depois do ajuste do modelo do Thiago, nas mesmas referências.
4. Quota e cores de time em config, não no código.
5. Pipeline do Paulista rodando por CLI em qualquer corte.
6. Análise da branch `feature/pipeline-3x3` (adota / não adota / em parte, e por quê).
7. Relatório curto: o que generalizou, o que quebrou, o que precisa de ajuste.

## Não objetivos

- Re-treinar detector, pose ou Re-ID.
- Processar as partidas inteiras (o usuário autorizou trechos de teste).
- Mover tudo de `experiments/` para `src/`.

## Anti-objetivos

- Ajustar parâmetros olhando as referências do teste cego e reportar no mesmo
  conjunto como se fosse cego.
- Quebrar `test_tracking_v2.py`, `test_improvement.py`, `tests/test_evaluate_homography.py`
  ou mudar o comportamento padrão do experimento original do Thiago.
- Publicar na issue ou dar push sem autorização do usuário.

## Dados

- Partidas limpas (30 fps, 1280×720): `Paulista_E2_DRIBLE_CERTO_IFC_vs_UNIMED_COHAB`
  (470 s) e `Paulista_Final_Jogo_00h25_BRANCO_vs_AZUL` (538 s), em `videos/paulista/limpas/`
  (links locais, não versionados).
- Cortes: 3 trechos de 60 s por partida (início, meio, fim), reamostrados a
  15 fps (formato que o pipeline do Thiago espera), em `videos/paulista/trechos/`.
- Calibrações: `assets/calibration/Paulista_*.json` (solver do Carlos, cliques de
  Sarah/Chaves) e cliques de conferência independentes em `assets/calibration/conferencia/`.
- Rótulos de time: `docs/outras-ligas-dupla3/anotacoes/paulista-*.xml` (CVAT,
  jogador_claro / jogador_escuro / arbitro, ~60 frames por partida).

## Decisões de como

- **Integração:** branch nova a partir de `feature/prep-video/joao-sarah` (que já
  contém `feature/pipeline-3x3`), com merge de `feature/validacao-pipeline/thiago-marco`.
  Conflito no detector resolvido mantendo a versão com mapa canônico de classes
  (corrige `number` lido como `player`); o pipeline do Thiago filtra por nome de
  classe, então continua correto.
- **CLI:** `experiments/homography_improvement/run_game.py --config <jogo.json>
  [--video] [--calibration] [--out] <etapa>`. Reaproveita o padrão de
  `additional_tracking_clip.py` (trocar `CLIP`/`OUT` em tempo de execução antes
  de importar as demais etapas). Sem `--config`, nada muda no experimento original.
- **Pesos num lugar só:** `weights.py` com os caminhos do detector, pose e Re-ID,
  com candidatos (layout do Drive e layout local) e override por variável de ambiente.
- **Config por jogo:** JSON em `experiments/homography_improvement/configs/`
  com times (regras de cor), oficial, quota por time, limites de quadra e
  calibração. Um `paulista_thiago.json` reproduz o comportamento original
  (rosa/preto/verde, quota 3/4). `team()` e os rótulos de time do tracker passam
  a ler a config ativa; o padrão é o original.
- **Calibração usada no tracking:** a do solver do Carlos (pontos + linhas +
  arcos), convertida para `camera_to_world` no mesmo sistema de coordenadas do
  Thiago (x ao longo da linha de fundo 0–15 m, y 0–11 m, cesta em (7,5; 1,575)).
- **Comparação de calibração (mesmos cliques de conferência):** solver do Carlos ×
  homografia só por pontos (núcleo do método do tuner do Marco, sem a etapa
  interativa) × calibração automática pelo garrafão + refinamento de linhas do
  Thiago. Erro em m (distância à linha/arco oficial) e em px (distância do clique
  à linha/arco projetado na imagem).
- **Times:** regras HSV por jogo × `TeamClassifierColor` do Carlos (KMeans em Lab),
  medidos contra os rótulos CVAT de time.
- **Filtro de quadra:** retângulo do modelo de quadra com margem configurável
  (substitui o `-.6<=x<=15.6…` fixo) × `CourtFilterStep` (polígono), medido em
  quantas detecções cada um descarta.
- **Teste cego de identidade:** folhas de recortes das detecções (sem saída do
  tracker) em instantes fixos de cada trecho; identidades anotadas antes de
  olhar o tracking, no formato do Thiago (`frame`, `detection_index`, `person`).
  A anotação é feita por uma pessoa só, a partir das imagens, sem segunda
  conferência.
- **Antes/depois:** "antes" = configuração escolhida pelo Thiago
  (`continuity_f0.2_c1`) com só o mínimo para rodar no jogo (cores do jogo e
  quota 3/3). "Depois" = ajustes desta versão escolhidos num trecho de
  desenvolvimento e medidos nos demais trechos, que ficam cegos.

## Fica para o executor

Nomes de arquivos auxiliares, formato interno das métricas, escolha dos
instantes de referência (espalhados, fixados antes de rodar o tracking).

## Entregáveis

- Código e testes na branch; `docs/task4-chaves/README.md` com números e decisões.
- Rascunho do comentário para a issue #23 (publicação só com autorização).
