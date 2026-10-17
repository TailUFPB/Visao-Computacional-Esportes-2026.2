# Tasks: Auditoria LPB >5 segundos

**Input**: spec v2 aprovada e plan.md. Runtime exclusivo em agentctl; marcadores não são runtime.

## Phase 1: Setup

Inicialização, aprovação, inventário e ferramentas conferidos pelo coordenador (briefing).

## Phase 2: Foundational

Gates clarify/analyze/checklist, hashes e três worktrees isoladas antes do despacho.
Fontes são somente leitura; sem contrato compartilhado mutável entre os pares.

## Phase 3: US1/US2 — Auditoria visual

**Goal**: listas de cortes e observações verificáveis. **Independent Test**: inspecionar
sequência completa e limites na fonte, validar CSV e cobertura registrada.

- [x] T001 [P] [US1] Auditar jogos 1–2 em Corte_videos/auditoria_5s/jogo1/ e jogo2/ (FR-001–007, FR-011, SC-001–002,004).
- [x] T002 [P] [US1] Auditar jogos 3–4 em Corte_videos/auditoria_5s/jogo3/ e jogo4/ (mesmos requisitos).
- [x] T003 [P] [US1] Auditar jogos 5–6 em Corte_videos/auditoria_5s/jogo5/ e jogo6/ (mesmos requisitos; conferir adversário jogo6).

Cada tarefa: cuts.csv, audit.json, coverage.json e observations.md por jogo. Um commit
com dados/evidência textual, sem frames/vídeos. Termina ao entregar os dois jogos ou
90 min. Revisão independente e integração separada de cada commit são gates coordenados.
Observações US2 são colhidas na mesma inspeção para evitar repetir a varredura.

### Phase 3b: US1 — Verificação de limites (aberta em 2026-09-07 após parecer T004@2)

**Goal**: garantir SC-002 em cada corte integrado. **Trigger**: revisão de T004 provou que o corte 1 do
jogo 1 começa dentro de posse viva e remove um ponto (8-2→8-3). **Independent Test**: para cada corte,
frames a 10 fps em resolução integral nos dois limites e leitura do placar dentro do trecho removido.

- [x] T010 [P] [US1] Verificar limites de todos os cortes dos jogos 1–2 em Corte_videos/auditoria_5s/jogo1/ e jogo2/; ajustar cuts.csv/audit.json quando houver ação viva, cobrança ou ponto dentro do corte (FR-002–004, SC-002); depende T001 integrado.
- [x] T011 [P] [US1] Idem jogos 3–4 (jogo3/, jogo4/); depende T002 integrado.
- [x] T012 [P] [US1] Idem jogos 5–6 (jogo5/, jogo6/); depende T003 integrado.

Cada tarefa entrega boundary_check.json por jogo (veredito por corte: confirmado | ajustado | removido,
limites antigos/novos, placares, frames). Em dúvida, preservar. Jogo cujo cuts.csv mudar exige novo
render (nova tarefa) antes de I002; jogo confirmado reaproveita o render aprovado.

## Phase 4: US1 — Renderização

**Goal**: seis arquivos limpos. **Independent Test**: FFmpeg decode, duração, todas junções.

- [x] T004 [P] [US1] Gerar jogos 1–2 em Corte_videos/partidas_limpas/LPB_5s/ e manifestos exclusivos jogo1/2; depende T001 integrado (FR-008, SC-003).
- [x] T005 [P] [US1] Gerar jogos 3–4 em Corte_videos/partidas_limpas/LPB_5s/ e manifestos exclusivos jogo3/4; depende T002 integrado (FR-008, SC-003).
- [x] T006 [P] [US1] Gerar jogos 5–6 em Corte_videos/partidas_limpas/LPB_5s/ e manifestos exclusivos jogo5/6; depende T003 integrado (FR-008, SC-003, FR-011).

Um commit textual por par, vídeos locais ignorados. Prazo 60 min. Reviewer independente
confere decode, cálculo de duração e todas junções; integrador separado consolida saídas
aprovadas e SHA256. Trabalhadores não escrevem runtime nem publicam arquivos.

- [x] T013 [US1] Re-renderizar jogos 1–2 em Corte_videos/partidas_limpas/LPB_5s/ a partir dos cuts.csv corrigidos por T010 e reescrever render_manifest.json de jogo1/2; depende T010 integrado (FR-008, SC-002–003). Substitui as saídas de T004 para esses dois jogos.

## Phase 5: US3 — Publicação posterior

- [ ] T007 [US3] (PENDENTE — sem CLI/conector capaz de enviar 200 MB; upload manual pelo solicitante) Publicar seis saídas aprovadas no Drive e registrar links em Corte_videos/auditoria_5s/entrega.json; depende T004–006 integrados (FR-009, SC-005).
- [x] T008 [US3] (CSVs consolidados e integrados em e5466a2; PR aberto pelo coordenador em 2026-09-08) Consolidar CSVs usados e abrir PR no repositório antigo com Corte_videos/auditoria_5s/ e templates/partidas.csv/cortes_internos.csv; depende T007 integrado (FR-005,010,011, SC-005).

## Final Phase: Convergência

- [x] T009 (verificação sistêmica `passed` em .agents/workflow/verificacao-sistemica.txt, 77 checks; workflow DONE em 2026-09-08) Registrar verificação consolidada em Corte_videos/auditoria_5s/convergencia.json e agentctl; depende T008 integrado (SC-001–005).

## Dependencies & Execution Order

T001→T004; T002→T005; T003→T006; T001→T010; T002→T011; T003→T012; T010→T013→I002; T011,T012→I002 (renders de T005/T006 reaproveitados); T004,T005,T006→T007→T008→T009.
Toda seta exige revisão e integração, nunca mero término do agente. Reviewer sem escrita
de produto, integrador separado sem poder mudar critérios. A entrega local pode ocorrer
após T004–006 aprovados/consolidados sem declarar US3 ou workflow global concluído.

## Parallel Example

Três worktrees: pares12, pares34, pares56. Caminhos de produto disjuntos; fontes somente
leitura. Nenhum worker modifica CSV compartilhado. Publicação e consolidação serializadas.

## Implementation Strategy

Entregar seis arquivos locais como prioridade atual; não retornar só com plano.
Erro visual gera retrabalho mínimo com parecer; incerteza preserva ação. Contabilizar
execuções e retrabalho com custo exposto ou indisponível, sem inventar valores.

## Convergência (2026-09-08)

- T004 foi integrado mas suas saídas dos jogos 1–2 ficaram obsoletas: T010 provou que os cortes
  originais removiam retomadas e um ponto (8-2→8-3). T013 re-renderizou; I003 copiou as seis
  saídas finais para Corte_videos/partidas_limpas/LPB_5s/ (ver auditoria_5s/entrega_local.json).
- I002 cancelado (apontava para a entrega manual antiga); substituído por I003.
- Entrega local: 6/6. Drive (T007) e jogos 5–8 do vídeo 2 (issue #4) permanecem pendentes.
