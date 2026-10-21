# Task 4, rodada 4 — vídeo de nível profissional, sem piscada e com identidade estável

## Intenção

O Chaves apresenta a Task 4 (issue #23: homografia da Sarah + identificação das jogadoras nos
dois jogos do Paulista) ao grupo amanhã (21/10). "Ficou bom" = fazer o que a task pede da melhor
forma possível, comparável a sistemas profissionais de acompanhamento de jogadores (SkillCorner,
Second Spectrum), melhorando tudo o que existe hoje. **Se só uma coisa puder ficar impecável, é
o vídeo**; o número do teste cego vem em seguida, para sustentar o vídeo.

## Estado atual (rodada 2 congelada, 14 trechos de 60 s)

- Identidade: 79% de acerto em dois testes cegos (100/127), contra 56% do tracking original.
- **Piscada.** ~200 vezes por trecho um ID some e volta em até 1 s; só 15–46% dos frames mostram
  os 6 IDs; 10–23% das detecções aparecem como `?`. Causas nos frames sem ID: 45% detecção presente
  e não ligada; 24% coberta por outra jogadora; 16% detecção de confiança baixa; 13% sem detecção.
- **Troca.** Quase todas logo depois de duas companheiras se cruzarem. Comparar a aparência com o
  Re-ID genérico (OSNet de pedestres) não resolve: a destroca da rodada 3 e a religação desta rodada
  ganharam no máximo 2 referências e pioram com qualquer limiar mais solto.
- Vídeo atual: caixas retangulares, `?` piscando, minimapa com pontos tremendo, linhas da quadra em
  outro vídeo.

## O que "profissional" quer dizer aqui (confirmado pelo Chaves)

1. **Sem piscada:** cada jogadora mantém um ID que não some nem troca; coberta, a posição continua
   suave, com a marca de "estimada" discreta.
2. **Minimapa limpo:** pontos suaves na cor do time, com rastro curto.
3. **Visual de transmissão:** elipse no pé da jogadora sobre a quadra, etiqueta com time e ID,
   linhas da quadra pela homografia no mesmo vídeo.
4. **Número que sustenta o vídeo:** teste cego em trechos novos.
5. **Mais identidade:** Re-ID ajustado às jogadoras de cada jogo.

## Partes do como

- **Segunda passada (`offline_refine.py`, feita e testada).** Depois do tracking da rodada 2:
  `fill` preenche lacunas de até 15 frames com a detecção que já estava lá (`?` ou confiança baixa,
  mesmo time, húngaro por frame) ou com a posição interpolada marcada `interpolated` (sem
  `detection_index`, não conta como observação). No desenvolvimento: piscadas curtas 1274 → 0,
  frames com 6 IDs 28% → 72%, referências iguais (99/113). `relink` fica no código, desligado salvo
  se o Re-ID ajustado o fizer ganhar.
- **Suavização da posição no minimapa:** suavizador para frente e para trás (ou média móvel
  centrada) sobre a trajetória de cada ID, só para exibição; não muda a posição observada no JSON.
- **Re-ID ajustado ao jogo (auto-supervisionado).** Rótulos automáticos: pedaços de track longe de
  qualquer contato com companheira (confiáveis); cada pedaço é uma classe, pedaços que coexistem no
  tempo são pessoas diferentes. Ajuste fino do OSNet x1_0 (ou uma cabeça pequena sobre os embeddings)
  com perda de tripletos/contrastiva. Treino só com trechos de desenvolvimento ou minutos do jogo
  fora de qualquer trecho de teste; nunca com os trechos de teste. Entra no tracker (embeddings novos)
  e na religação; só fica se ganhar no desenvolvimento.
- **Vídeo de transmissão (`render_broadcast.py`, novo):** elipse no pé, etiqueta com ID e time,
  linhas da quadra, estimadas em traço/transparência, minimapa suave com rastro, legenda curta. Um
  vídeo final por partida, mais um lado a lado antes/depois.

## Protocolo de medida

- Parâmetros escolhidos só nos 6 trechos de desenvolvimento; combinação congelada em arquivo com
  commit antes de rodar nos testes.
- Testes 1 e 2 (127 refs, já usados) e **teste 3 novo e cego** (E2 80 s e 395 s, Final 60 s e
  250 s), anotado por mim sobre as folhas de recortes, no mesmo protocolo das rodadas 2 e 3, com
  commit antes de qualquer tracking neles. As janelas de referência (do início +20 s a +34 s) não
  coincidem com nenhuma outra janela de referência; os trechos de 60 s, sim, se sobrepõem a trechos
  de desenvolvimento (como já acontecia nos testes 1 e 2). Os parâmetros do tracking nunca foram
  escolhidos olhando esses frames, então a medida continua justa para o tracking.
- **Treino do Re-ID:** só com frames de tempo de jogo fora de qualquer trecho de teste (os 12 trechos
  inteiros dos testes 1, 2 e 3, não só as janelas de referência). Se sobrar pouco dado, recorto
  trechos novos do jogo fora desses intervalos, só para treino.
- **Quando o Re-ID ajustado "ganha":** no desenvolvimento, pelo menos 3 certos a mais que a segunda
  passada sem ele, sem aumentar as trocas. Com os embeddings novos posso reajustar `descriptor_gate` e
  `appearance_weight` (a escala da distância muda), na mesma grade pequena da rodada 2; isso é parte
  da troca de embeddings, não mudança no tracker.
- Métricas: certos / trocas / `?` nas referências; piscadas, fração com ID e frames com 6 IDs em
  todos os frames.

## Metas, não-metas e anti-metas

- Meta: vídeo sem piscada visível e com IDs estáveis nos dois jogos; teste 3 pelo menos no nível
  dos testes 1 e 2.
- Não-metas: detector novo; leitor de número de camisa (exige anotar centenas de recortes, não
  cabe até amanhã — fica como próximo passo); mudar o tracker do Thiago além de trocar os embeddings.
- **Anti-metas (falha mesmo funcionando):** vídeo bonito com número caindo no teste novo;
  posição inventada sem marca; interpolar através de corte de câmera ou por mais de 1 s; treinar o
  Re-ID com trechos de teste.

## Deixado ao construtor

Arquitetura do ajuste fino (rede inteira ou cabeça sobre os embeddings), perda, hiperparâmetros,
estilo exato das elipses e cores, escolha dos trechos do vídeo final.

## Escolhas minhas (não do Chaves)

- Lacuna máxima de 15 frames (1 s) para preencher.
- Suavização só na exibição.
- Emenda do vídeo limpo conta como corte de câmera no preenchimento e na suavização (não
  interpola através dela).
- Se o Re-ID ajustado não ganhar no desenvolvimento, a entrega fica com a segunda passada
  (preenchimento) + vídeo novo, e o Re-ID vira próximo passo com o resultado negativo registrado.
