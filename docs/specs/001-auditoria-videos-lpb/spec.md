# Feature Specification: Auditoria e limpeza dos seis jogos LPB

**Feature Branch**: `feature/prep-video/joao-sarah`

**Created**: 2026-09-07

**Status**: Approved — v2, execução autorizada pelo solicitante

**Input**: Continuação da sessão “Auditoria de vídeos”, compartilhada pelo solicitante:
https://chatgpt.com/share/6a9f3c4c-c38c-83e9-a4c0-ff3997dc0cdb
Objetivo: revisar seis partidas, remover tempo morto real, anotar características,
publicar vídeos limpos no Drive do README novo e abrir PR com CSVs no repositório antigo.

## User Scenarios & Testing *(mandatory)*

### User Story 1 - Preservar jogo válido nas seis partidas (Priority: P1)

A equipe recebe seis vídeos revisados integralmente, sem pausas de bola morta superiores a cinco segundos, preservando a ação da
reposição, a cobrança do lance livre e posses com bola viva, mesmo lentas.

**Why this priority**: Um falso positivo remove dados válidos de treino.

**Independent Test**: Comparar a revisão visual de cada fonte com a lista de remoções
e conferir todos os limites de corte e junções no vídeo produzido.

**Acceptance Scenarios**:

1. **Given** uma pausa com bola morta de mais de 5 segundos, **When** confirmada
   visualmente, **Then** registrar motivo e limites observados e removê-la.
2. **Given** ação de reposição, cobrança de lance livre, posse lenta com bola viva, **When** revisada,
   **Then** preservar a ação, mesmo com placar parado. A espera anterior com bola morta
   pode ser removida se durar mais de cinco segundos.
3. **Given** dúvida entre jogo válido e interrupção, **When** a evidência não resolver,
   **Then** preservar e registrar a incerteza; não declarar o caso resolvido.
4. **Given** partida sem cortes confirmados, **When** gerar a entrega,
   **Then** incluir também esse vídeo, preservado integralmente.

### User Story 2 - Conferir as decisões e características (Priority: P2)

A equipe consegue auditar os cortes e consultar uniformes, overlays e segunda quadra.

**Why this priority**: Decisões precisam ser verificáveis e úteis à anotação posterior.

**Independent Test**: Abrir a evidência de cada intervalo e comparar com fonte e CSV;
conferir que cada um dos seis jogos possui todos os campos de observação.

**Acceptance Scenarios**:

1. **Given** um corte, **When** consultar sua auditoria, **Then** encontrar fonte,
   início, fim, motivo, confiança, placares nos limites e evidência visual localizável.
2. **Given** uniforme ou placar ilegível, **When** registrar, **Then** declarar a
   limitação sem preencher por inferência como se fosse observação.
3. **Given** divergência de time no nome do jogo 6, **When** confirmar no overlay,
   **Then** corrigir a identificação da saída e a linha correspondente de partidas,
   mantendo o nome original como referência nos cortes e no mapeamento da auditoria.

### User Story 3 - Entregar arquivos acessíveis e rastreáveis (Priority: P3)

A equipe acessa os vídeos limpos no Drive e revisa os CSVs em um PR no repositório antigo.

**Why this priority**: Concluir o preparo exige disponibilizar os resultados à equipe.

**Independent Test**: Ler os metadados das seis saídas publicadas e abrir o PR para
conferir base, branch e arquivos versionados.

**Acceptance Scenarios**:

1. **Given** seis saídas verificadas, **When** publicadas, **Then** registrar seus links
   e confirmar nome, tamanho e vínculo com a saída local sem substituir as fontes.
2. **Given** CSVs e evidência aprovados, **When** abrir PR, **Then** incluir somente
   artefatos do escopo; não incluir vídeos, pesos, credenciais ou mudanças adjacentes.

### Edge Cases

- Revisar início e final de cada arquivo; aquecimento/espera elegíveis também são cortes.
- Não cortar automaticamente o início só porque o placar está 0 x 0.
- Ignorar a segunda quadra, público, banco e movimentação externa como indicadores de jogo.
- Luz solar, zoom, câmera parada e overlay fixo não são interrupções.
- Paradas de até 5 segundos permanecem, inclusive nas extremidades; somente >5 s
  são elegíveis. Jogador segurando a bola em posse válida não é bola morta.
- Intervalos devem estar dentro da fonte, ser ordenados e não se sobrepor.
- Falha de leitura, exportação ou upload mantém a entrega pendente; nunca equivale a sucesso.
- Não sobrescrever arquivos homônimos no Drive; identificar as saídas como limpas.

## Requirements *(mandatory)*

### Functional Requirements

- **FR-001**: Revisar os jogos 1 a 6 de “Torneio 3X3 - LPB - 3”, por toda a duração.
- **FR-002**: Remover pausas com bola morta superiores a 5 segundos, inclusive interrupções
  leves, espera em reposição e espera entre lances livres, além de timeout, intervalo,
  atendimento, jogador caído, discussão, pausa técnica e espera/aquecimento.
- **FR-003**: Preservar toda ação de jogo com bola viva, inclusive posses lentas ou jogador
  segurando a bola. Preservar a reposição efetiva, cobrança de lance livre e retomada;
  remover somente a espera com bola morta elegível que antecede essas ações.
- **FR-004**: Tratar os 11 candidatos automáticos e os quatro cortes preliminares como
  hipóteses; confirmar, ajustar ou rejeitar por observação da fonte, buscando também
  interrupções fora desses candidatos. Amostragem isolada não prova revisão integral.
- **FR-005**: Manter contratos `video,inicio,fim,nome_partida` de partidas.csv e
  `video,inicio,fim,motivo` de cortes_internos.csv. Timestamps internos são relativos
  à partida original, antes da limpeza; formato HH:MM:SS.
- **FR-006**: Registrar auditoria separada com confiança, placar inicial/final e
  evidência. Usar “ilegivel” quando necessário; não inventar cronômetro.
- **FR-007**: Registrar por jogo cores dos dois uniformes, logo/overlay grande e
  segunda quadra simultânea, com referências visuais e limitações.
- **FR-008**: Gerar seis saídas com resolução, proporção e cadência preservadas,
  áudio sincronizado quando presente, e fontes intactas.
- **FR-009**: Publicar as saídas verificadas na pasta indicada pelo README novo:
  https://drive.google.com/drive/folders/15YOSKSP0Mk9FFCk6YIpDnGTZhyWk_wnR
- **FR-010**: Preparar commit em branch própria e PR para
  https://github.com/carlimmsantos/visao-computacional-3x3, sem merge no principal.
- **FR-011**: Corrigir nomes apenas quando comprovados visualmente e manter mapeamento
  fonte→saída. Preservar as linhas de outras partidas já existentes em partidas.csv.

### Key Entities

- **Fonte**: arquivo original de partida, nome, duração e identificador verificável.
- **Intervalo**: início/fim na fonte, motivo, veredito e evidências observadas.
- **Observação**: características visuais de uma partida e instantes que as sustentam.
- **Saída**: fonte, intervalos mantidos, nome final, duração, identificação e link de entrega.

## Success Criteria *(mandatory)*

### Measurable Outcomes

- **SC-001**: 6/6 fontes com cobertura visual integral registrada; todas as incertezas
  explicitadas e todos os cortes submetidos a revisão independente antes de aplicar.
- **SC-002**: 100% dos cortes com duração >5 s, motivo permitido e evidência visual
  verificável; nenhum trecho reconhecido como jogo válido removido.
- **SC-003**: 6/6 saídas decodificáveis; duração equivalente à fonte menos remoções,
  com diferença máxima de 0,1 s por junção mais 0,2 s por arquivo; limites conferidos
  contra a fonte com precisão de 1 s, preservando o jogo em limites ambíguos.
- **SC-004**: 6/6 registros de uniformes, overlays e segunda quadra, sem inferências
  apresentadas como leitura direta.
- **SC-005**: 6/6 saídas publicadas com confirmação e links, e um PR contendo CSVs
  efetivamente usados, observações e evidência de verificação do estado consolidado.

## Assumptions

- Escopo limitado a esses seis jogos, sem novo detector, treino de modelo ou alteração
  do pipeline de visão computacional.
- A pasta local correspondente já contém os seis arquivos. Nomes e tamanhos coincidem
  com os seis links da sessão, conferidos em 2026-09-07; isso não é prova de hash idêntico.
- O README de corte contém recomendação genérica de remover “qualquer trecho sem bola
  em jogo”; prevalece o critério atualizado do solicitante em CL-006: remover bola morta >5 s
  sem apagar a ação de jogo.
- Saídas ficam separadas das fontes, também no Drive; organização exata será definida
  no plano, sem mudar compartilhamento existente.
- “Bola parada” significa bola morta/espera, não ausência de movimento da bola
  durante uma posse válida. Interpretação explícita do coordenador para aprovação.
- A suspeita sobre o nome do jogo 6 ainda exige observação, não é fato confirmado aqui.
- Falta de comprovação de revisão integral impede declarar a auditoria concluída.

## Clarifications

### Session 2026-09-07

- **CL-001 — resolvido pelo solicitante na sessão de origem**: revisar seis jogos
  completos, não apenas auditar os 11 candidatos. Afeta FR-001 e FR-004.
- **CL-002 — substituído por CL-006**: a sessão de origem usava “jogo parado”
  e mínimo de 30 segundos. Não é mais o critério vigente.
- **CL-003 — autorização atual**: “pode sim” autorizou inicialização do Spec Kit
  neste repositório. Não constitui aprovação antecipada desta spec.
- **CL-004 — proposta do coordenador**: corrigir identificação comprovadamente errada
  do jogo 6 apenas na saída/metadados, preservando fonte e mapeamento. Aprovado pela
  ordem de execução desta versão; evita propagar rótulo incorreto e mantém rastreabilidade.
- **CL-005 — proposta do coordenador**: tolerâncias de SC-003 e preservação de fontes
  e saídas do Drive aprovadas pela ordem de execução desta versão.

- **CL-006 — resolvido pelo solicitante nesta sessão**: “são leves interrupcoes
  tambem, passou de 5 segundos com a bola parada, pode cortar”. Substitui o limite
  de 30 s e amplia o escopo a esperas de reposição e lance livre. Afeta FR-002,
  FR-003, cenários, casos de borda e SC-002. Versão v2 sucede o rascunho v1 não
  congelado; os quatro cortes antigos não bastam para esta seleção mais abrangente.

**Aprovação**: 2026-09-07, solicitante: “começe a cortar e me retorne quando tiver os 6 videos ja cortados”, em resposta ao pedido de aprovação. Prioridade imediata: seis saídas locais verificadas; publicação e PR continuam como etapas posteriores do objetivo original.
