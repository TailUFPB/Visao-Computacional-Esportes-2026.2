# Relatórios das duplas

O que cada dupla testou na rotação 2026.2, com números, imagens e conclusões. São registros
históricos: mostram como o projeto chegou às decisões atuais e **não** são atualizados quando o código
muda. Para usar o sistema hoje, siga os [guias](../guias/) e os READMEs de cada pasta.

| Pasta | Quem | Principais temas |
|---|---|---|
| [`dupla2-thiago-marco/`](dupla2-thiago-marco/) | Thiago Lorhan e Marco Filho | calibração e homografia manual fixa, tuner visual, keypoints de quadra no 3x3, validação do pipeline (LPB e outdoor) |
| [`dupla2-thiago-marco/issue-20/`](dupla2-thiago-marco/issue-20/) | Thiago Lorhan e Marco Filho | vídeo → minimapa: linhas pintadas, camera guard, tracking v2 com Re-ID, teste no Paulista; tuner semiautomático (nota de encaixe nas linhas e ajuste automático) |
| [`dupla3-joao-sarah/`](dupla3-joao-sarah/) | João Vitor Chaves e Sarah Calixto | preparo de vídeo (cortes), validação do pipeline herdado, calibração 3x3, vídeos de outras ligas (issue #21) |
| [`pedro-joao/`](pedro-joao/) | Pedro Veloso e João Vitor Sampaio | calibração de homografia (LPB e outdoor do Drive), validação do pipeline herdado |
| [`integracao/`](integracao/) | Marco Filho | integração das branches das issues #20, #23 e #24: situação atual (sem PR), conflitos, correções e testes |
| [`chaves/`](chaves/) | João Vitor Chaves | task 4 (issue #23): benchmark de calibração, filtro de quadra, times e tracking no Paulista; spec e plano em `planejamento/` |

Specs de funcionalidades ficam em [`../specs/`](../specs/) (ex.: auditoria dos vídeos da LPB).

## Caminhos antigos

Os relatórios foram escritos antes da reorganização do repositório. Comandos e caminhos citados neles
mudaram assim:

| Nos relatórios | Agora |
|---|---|
| `scripts/...`, `src/...`, `tests/...`, `main_3x3.py` | `backend/ai/scripts/...`, `backend/ai/src/...` etc. (rode de dentro de `backend/ai`) |
| `assets/court_3x3_half.json`, `assets/court_3x3_fiba.json` | modelos `half` e `fiba` em `libs/homography/src/court_homography/templates/` (os caminhos antigos ainda funcionam) |
| `src/homography/court_calibration.py`, `half_court.py`, `fixed_homography.py` | `court_homography.calibration`, `.court_model`, `.point_pairs` / `.projection` em `libs/homography` |
| `experiments/homography_improvement/` | `backend/ai/experiments/homography_improvement/` |
| `docs/calibracao-3x3-dupla3/`, `docs/outras-ligas-dupla3/`, `docs/validacao-dupla3/`, `docs/prep-video-dupla3/` | `docs/relatorios/dupla3-joao-sarah/...` |
| `docs/*-dupla-2.md`, `docs/issue-20-*.md` | `docs/relatorios/dupla2-thiago-marco/...` |
| `docs/task4-chaves/`, `docs/superpowers/` | `docs/relatorios/chaves/task4/`, `docs/relatorios/chaves/planejamento/` |
| `docs/guia-video-externo.md`, `docs/guia-calibracao-e-avaliacao-homografia.md` | `docs/guias/video-externo.md`, `docs/guias/calibracao-e-avaliacao-homografia.md` |
| `docs/shooting_model.md` | `docs/modelos/arremesso.md` |
| `docs/guia-tuner-homografia.md`, `docs/images/tuner/` | `docs/guias/tuner-homografia.md`, `docs/guias/images/tuner/` |
