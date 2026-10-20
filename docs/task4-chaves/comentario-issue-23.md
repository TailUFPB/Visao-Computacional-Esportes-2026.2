## Task 4 — versão do Chaves

Branch `feature/integracao-paulista/chaves`: calibração da Sarah (solver do Carlos) + tracking v2 do Thiago, nas duas partidas do Paulista. Relatório completo em `docs/task4-chaves/README.md`.

### Calibração (cliques de conferência, fora do ajuste)

| Partida | Solver do Carlos | Só pontos | Carlos + linhas (Thiago) | Automático (Thiago) |
|---|---|---|---|---|
| E2 | **5,4 cm / 3,1 px** | 9,1 cm / 7,5 px | 6,1 cm / 3,4 px | falha |
| Final | **7,4 cm / 3,6 px** | 7,3 cm / 4,0 px | 6,6 cm / 2,8 px | falha |

### Time (rótulos CVAT, por detecção)

| Método | E2 | Final |
|---|---|---|
| Regras de cor por jogo | 92,0% | 72,1% |
| Classificador do Carlos sem fundo (segmentação), como a Sarah | 94,3% (2 grupos) | 86,9% (3 grupos) |
| **Híbrido**: árbitro pela cor + 2 grupos entre os jogadores, tronco pela pose | 91,4% | 83,0% |

O híbrido usa a mesma configuração nos dois jogos e acerta o árbitro (100% na E2, 81% na Final). Uma correção em relação à primeira versão deste relatório: eu tinha avaliado o classificador do Carlos com o fundo no recorte, o que dava 77% e 49%. Sem fundo, ele é melhor que as regras de cor.

### Identidade: tracking v2 em teste cego

Referências anotadas sobre recortes de detecções antes de rodar o tracking. Rodada 2 escolhida em 6 trechos de desenvolvimento e congelada antes de rodar em 4 trechos novos.

| | Teste cego (58 refs): certos / trocas / sem ID |
|---|---|
| Tracking do Thiago com as regras de cor | 30 (52%) / 12 / 13 |
| **Rodada 2** | **43 (74%) / 7 / 6** |

Final: 11 → 20 de 23. E2: 19 → 23 de 35.

A rodada 2 é: time híbrido pela pose; time de baixa confiança não trava a associação; pausa nas emendas do vídeo limpo (a pessoa é religada pela aparência, usando as emendas que a Sarah listou); Re-ID OSNet x1_0.

Testado e descartado: segmentação no lugar da pose (melhor no CVAT, pior no tracking), time como custo em vez de trava (dobra as trocas), quota só de tracks ativos (sem efeito).

### Código do Carlos

- **Adota:** solver e ferramenta de calibração, modelo FIBA 3x3, `TeamClassifierColor` (no modo híbrido).
- **Em parte:** `CourtFilterStep` (equivale ao limite do Thiago, que passou para a config).
- **Não adota agora:** `StaticHomographyStep` e `main_3x3.py` (integrar o tracking v2 neles é o próximo passo, para o grupo ter um pipeline só).

### Código

`run_game.py` (pipeline por CLI em qualquer trecho, etapa `teams`), `team_model.py`, `weights.py`, configs por jogo. 35 testes passam.

### Próximos passos

Corrigir trocas depois que os jogadores se separam; ler o número da camisa (o detector já tem a classe `number`); teste maior com um segundo anotador; rodar a partida inteira; calibração automática com o tuner do Marco; levar tudo para o `main_3x3.py`.
