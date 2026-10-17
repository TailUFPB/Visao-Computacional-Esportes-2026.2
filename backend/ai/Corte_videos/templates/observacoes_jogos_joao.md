# Observações dos jogos — Dupla 3 (João + Sarah)

Vídeo 3 (`Torneio 3X3 - LPB - 3.mp4`), jogos 1 a 6. Critério de corte aplicado:
somente pausa de bola morta estritamente maior que 5 s; cobrança, reposição e
posse viva são preservadas. Em dúvida, preservar vídeo.

Cada afirmação abaixo traz a sua origem:

- `[auditoria]` — registrado em `Corte_videos/auditoria_5s/jogoN/`
  (`observations.md`, `audit.json`, `boundary_check.json`, `render_manifest.json`)
  e em `Corte_videos/auditoria_5s/entrega_local.json`.
- `[preliminar]` — levantamento preliminar por amostragem automática de frames,
  feito antes da auditoria e **não confirmado** por ela. Usado apenas onde a
  auditoria integrada não registrou o item e não o contradiz.

Onde as duas leituras divergem, ambas ficam registradas; nenhuma foi eleita como
fato.

---

## Jogo1_GUARANI_vs_MANIACAS.mp4

- Uniforme GUARANI: Roxo / Lilás `[auditoria]`
- Uniforme MANÍACAS: Vermelho / Verde `[auditoria]`
- Segunda quadra visível: Sim, com jogo rolando `[preliminar]` — a auditoria
  deste jogo não registrou a segunda quadra.
- Categoria: feminino `[preliminar]` — a auditoria não registra a categoria
  diretamente; as evidências de fronteira referem-se a "jogadora caída" e
  "jogadoras" `[auditoria]`.
- Logo/overlay grande: não observado. O overlay é a barra de placar no rodapé,
  com logo 3x3 à esquerda e logo LPB à direita `[auditoria]`.
- Observações:
  - a interrupção de 11:21–12:23 mostra atendimento a jogadora caída e espera
    contínua; as pranchas `board_013.jpg` e `board_014.jpg` mostram que a
    retomada ainda não ocorrera em 12:04 `[auditoria]`;
  - qualidade da imagem: boa; o zoom da câmera muda perceptivelmente entre
    ~2:00 e ~6:40 `[preliminar]`.
- Cortes aplicados: 2 cortes, 66 s removidos (fonte 856,009 s → saída 790,009 s) `[auditoria]`
  - 00:08:26–00:08:32 (6 s) — `jogo_interrompido`: espera com a bola parada nas
    mãos do árbitro; fim recuado de 00:08:33 para 00:08:32 porque a reposição
    ocorre em 513,2 s.
  - 00:11:21–00:12:21 (60 s) — `jogador_caido`: atendimento e espera contínua;
    fim recuado de 00:12:23 para 00:12:21 porque o árbitro repõe a bola em 742,4 s.
- Limitações:
  - o total cortado caiu de 82 s para 66 s na revisão de limites (T010): um
    candidato (00:06:57–00:07:10) foi **removido** porque continha posse viva
    até 417,1 s, reposição em 423,3 s e cobrança de lance livre; a janela
    realmente morta tinha 3,7 s, abaixo do mínimo de 5 s `[auditoria]`;
  - incerteza registrada: em `j1-c2` a reposição ocorre 0,2 s depois do limite
    anterior; o fim foi recuado apenas para respeitar a margem de 0,5 s, sem que
    houvesse ação viva dentro do corte antigo `[auditoria]`;
  - a segunda quadra e a categoria vêm só do levantamento preliminar.

## Jogo2_GBA_KINGS_vs_GUARANI.mp4

- Uniforme GBA KINGS: Branco / Vermelho `[auditoria]`
- Uniforme GUARANI: Verde / Vermelho `[auditoria]`; o levantamento preliminar
  acrescenta que é listrado `[preliminar]`.
- Segunda quadra visível: Sim, ao fundo à esquerda, com atividade simultânea
  `[auditoria]` — a verificação de limites confirma que "a ação visível ao fundo
  à esquerda pertence a outra quadra" `[auditoria]`.
- Categoria: masculino `[preliminar]`.
- Logo/overlay grande: não observado. Barra de placar no rodapé, logo 3x3 à
  esquerda e logo LPB à direita `[auditoria]`.
- Observações:
  - a ação começa já no início do arquivo; não foi cortado início por estar em
    0x0 `[auditoria]`;
  - enquadramento mais afastado que os demais jogos; há aquecimento e
    posicionamento no início e o placar só sai de 0x0 por volta de 1:10
    `[preliminar]`.
- Cortes aplicados: 4 cortes, 61 s removidos (fonte 889,005 s → saída 828,004 s),
  todos `jogo_interrompido` `[auditoria]`
  - 00:04:26–00:04:58 (32 s) — espera após bandeja errada e bola fora; fim
    recuado de 00:05:00 porque a reposição ocorre em 299,2 s.
  - 00:07:35–00:07:48 (13 s) — substituição e espera; fim recuado de 00:07:54
    porque o árbitro repõe a bola em 469,1 s.
  - 00:08:06–00:08:12 (6 s) — espera de reposição; fim recuado de 00:08:14
    porque a bola volta a circular a partir de 492,8 s. Confiança registrada
    como **média**.
  - 00:11:20–00:11:30 (10 s) — conversa do árbitro com jogador e espera; fim
    recuado de 00:11:39 porque a bola volta à quadra em 691,2 s.
- Limitações:
  - o total cortado caiu de 80 s para 61 s: os quatro cortes foram **ajustados**
    na revisão de limites (T010) `[auditoria]`;
  - os candidatos 12:20–12:29, 13:15–13:28 e 14:15–14:39 foram revisados em
    pranchas de 5 fps e retirados por falta de confirmação visual de bola morta
    e retomada sem perda de ação; permanecem fora do escopo `[auditoria]`;
  - em `j2-c3` a origem exata do objeto laranja visível entre 492,8 e 493,5 s à
    direita não pôde ser fixada; o fim foi recuado por precaução `[auditoria]`.

## Jogo3_BOTAFOGO_vs_BOTAFOGO_B.mp4

- Uniforme BOTAFOGO: escuro listrado `[auditoria]`; lido como preto/branco
  listrado `[preliminar]`.
- Uniforme BOTAFOGO B: Branco `[auditoria]`.
- Segunda quadra visível: **leituras divergentes**. A auditoria registra que "a
  segunda quadra não é visível nesta tomada" `[auditoria]`; o levantamento
  preliminar registra "Sim, com jogo rolando" `[preliminar]`. Não resolvido.
- Categoria: masculino `[preliminar]`.
- Logo/overlay grande: não observado. O placar gráfico é legível apenas em
  parte; valores não claramente distinguíveis foram registrados como ilegíveis
  no `audit.json` `[auditoria]`.
- Observações:
  - cobertura integral em pranchas a 1 fps (38/38); os dois candidatos longos
    foram revistos a 5 fps e os limites inspecionados em frames individuais
    `[auditoria]`;
  - faixa de luz solar forte atravessando a quadra, entrando pelo telhado, que
    estoura o branco em parte do piso e muda ao longo do jogo `[preliminar]`;
  - os dois times usam preto e branco, com contraste ruim entre uniformes —
    provável dificuldade para um classificador de times `[preliminar]`.
- Cortes aplicados: 2 cortes, 126 s removidos (fonte 926,019 s → saída
  800,019 s), ambos `jogo_interrompido` (bola morta) `[auditoria]`
  - 00:00:42–00:01:56 (74 s) — espera prolongada antes da retomada; placar
    Botafogo 0 x Botafogo B 1 constante nos 74 instantes lidos a 1 fps; a
    preparação para retomada em 00:02:01 ficou preservada.
  - 00:09:20–00:10:12 (52 s) — paralisação antes da cobrança de lance livre;
    placar 12–11 constante; em 00:10:16 o lance livre já começa e em 00:10:26 a
    bola está em voo com placar 13–11, ambos preservados.
- Limitações:
  - o candidato amplo 00:00:30–00:02:00 **não** foi usado porque 00:00:30 contém
    arremesso; foi substituído pelo intervalo refinado 00:00:42–00:01:56
    `[auditoria]`;
  - pausas curtas ou limites sem certeza de bola morta foram mantidos
    `[auditoria]`;
  - divergência sobre a segunda quadra, acima, permanece aberta.

## Jogo4_DYNAMITE_vs_GUARANI.mp4

- Uniforme DYNAMITE: **leituras divergentes**. A auditoria registra vermelho
  `[auditoria]`; o levantamento preliminar registra preto, já marcado por ele
  como a confirmar `[preliminar]`.
- Uniforme GUARANI: **leituras divergentes**. A auditoria registra branco/escuro
  `[auditoria]`; o levantamento preliminar registra verde escuro, também marcado
  por ele como a confirmar `[preliminar]`.
- Segunda quadra visível: **leituras divergentes**. A auditoria registra que "a
  segunda quadra não é visível nesta tomada" `[auditoria]`; o levantamento
  preliminar registra "Sim, com jogo rolando" `[preliminar]`. Não resolvido.
- Categoria: feminino `[preliminar]` — as evidências de fronteira da auditoria
  referem-se a "atletas paradas" e "jogadoras" `[auditoria]`.
- Logo/overlay grande: não observado. O placar gráfico no intervalo confirmado
  indica Dynamite 8 e Guarani 15 `[auditoria]`.
- Observações:
  - cobertura integral em pranchas a 1 fps (36/36); o candidato longo foi
    revisto a 5 fps e os limites inspecionados em frames individuais
    `[auditoria]`;
  - qualidade da imagem: boa `[preliminar]`.
- Cortes aplicados: 1 corte, 62 s removidos (fonte 897,001 s → saída 835,001 s) `[auditoria]`
  - 00:09:18–00:10:20 (62 s) — `jogo_interrompido` (bola morta antes de lance
    livre); placar Dynamite 8 x Guarani 15 constante nos 62 instantes lidos a
    1 fps; em 00:10:27 a bola já está em voo no lance livre, preservado, assim
    como a preparação entre 00:10:20 e 00:10:27.
- Limitações:
  - foram preservadas as posses vivas e as cobranças; pausas curtas ou limites
    sem certeza de bola morta foram mantidos `[auditoria]`;
  - as cores dos uniformes e a segunda quadra têm leituras conflitantes entre
    auditoria e levantamento preliminar, registradas acima sem escolha.

## Jogo5_GUARANI_vs_BOTAFOGO.mp4

- Uniformes observados: uma equipe predominantemente vermelha; a outra
  preta/branca com listras verticais. **A auditoria não associou as cores aos
  times** e os números/nomes individuais não foram transcritos `[auditoria]`. O
  levantamento preliminar associa GUARANI a verde/vermelho listrado e BOTAFOGO a
  preto/vermelho `[preliminar]`; essa associação não foi confirmada.
- Segunda quadra visível: Sim, ao fundo `[auditoria]`. Não foi usada como sinal
  de interrupção.
- Categoria: masculino, com o overlay trazendo o texto extra "FINAL MASCULINA" à
  direita da barra de placar `[preliminar]`.
- Logo/overlay grande: **sim**. Há vinheta grande LPB no centro da imagem. O
  intervalo tem duas leituras na própria auditoria: aproximadamente
  00:10:23–00:10:44 em `observations.md` e 00:10:10–00:10:45 em `audit.json`
  `[auditoria]`. O trecho foi **preservado**: a vinheta encobre a ação e não
  prova bola morta por si só.
- Observações:
  - o overlay inferior foi lido como **GUARANI** versus **BOTAFOGO**; não há
    divergência com o nome da fonte `[auditoria]`;
  - há logo/overlay de placar inferior durante toda a partida `[auditoria]`;
  - placar nos limites de corte: ilegível nesta auditoria `[auditoria]`.
- Cortes aplicados: **nenhum**. 0 s removidos; a saída é idêntica à fonte
  (838,01 s, mesmo SHA-256, sem re-encode) `[auditoria]`.
- Limitações:
  - pausas ordinárias observadas a 1 fps sem confirmação visual de bola morta
    acima de 5 s foram preservadas; não foram removidas reposições, cobranças ou
    posses lentas `[auditoria]`;
  - a associação cor→time vem apenas do levantamento preliminar;
  - o intervalo da vinheta LPB tem duas leituras dentro da própria auditoria,
    registradas acima.

## Jogo6_GUARANI_vs_DYNAMITE.mp4

**Mapeamento fonte → saída (correção de nome).** A fonte cortada do vídeo 3 foi
gerada com o nome `Jogo6_GUARANI_vs_BOTAFOGO.mp4`, mas o overlay do placar
mostra **GUARANI versus DYNAMITE** do início ao fim `[auditoria]`. Por isso:

- a fonte **não** foi renomeada e continua `Jogo6_GUARANI_vs_BOTAFOGO.mp4`;
- `cortes_internos_joao.csv` mantém `video = Jogo6_GUARANI_vs_BOTAFOGO.mp4`,
  porque é o arquivo realmente cortado;
- a saída limpa foi nomeada `Jogo6_GUARANI_vs_DYNAMITE.mp4`;
- `partidas.csv` passa a nomear a partida `Jogo6_GUARANI_vs_DYNAMITE` na linha
  `Torneio 3X3 - LPB - 3.mp4,02:03:13,02:18:49`, para que o nome errado não se
  propague pelo dataset.

Ao reprocessar do bruto com o `partidas.csv` corrigido, a coluna `video` de
`cortes_internos_joao.csv` deve passar a `Jogo6_GUARANI_vs_DYNAMITE.mp4`.

- Uniformes observados: uma equipe predominantemente vermelha; a outra
  predominantemente branca/preta. **A associação por equipe não foi inferida
  apenas pelas cores** e não foi fixada pela auditoria `[auditoria]`. O
  levantamento preliminar associa GUARANI a vermelho/preto e DYNAMITE a
  preto/cinza `[preliminar]`; essa associação não foi confirmada.
- Segunda quadra visível: Sim, ao fundo `[auditoria]`. Não foi usada como sinal
  de interrupção.
- Categoria: feminino, com o overlay trazendo o texto extra "FINAL FEMININA" à
  direita da barra de placar `[preliminar]` — a auditoria confirma o overlay
  "GUARANI versus DYNAMITE", mas não registra a categoria `[auditoria]`; as
  evidências de fronteira referem-se a "jogadoras" `[auditoria]`.
- Logo/overlay grande: não observado além do overlay inferior de placar
  `[auditoria]`.
- Observações:
  - o placar inferior foi lido em resolução integral nos limites internos
    00:03:40 e 00:04:30: **GUARANI 3 – DYNAMITE 1** em ambos; a amostragem a
    1 fps dos 68 instantes do corte mostra o placar constante `[auditoria]`.
- Cortes aplicados: 1 corte, 67 s removidos (fonte 936,021 s → saída 869,021 s) `[auditoria]`
  - 00:03:34–00:04:41 (67 s) — `jogo_interrompido`: espera prolongada com as
    equipes paradas antes da retomada. Há ação viva em 00:03:33 e jogo parado em
    00:03:34; a sequência 00:04:38–00:04:44 a 5 fps mostra o check da oficial e
    o passe de retomada, e o corte termina em 00:04:41 para preservar
    integralmente esse movimento.
- Limitações:
  - a margem observada nos dois limites é de 0,433 s, pouco abaixo da margem de
    referência de 0,5 s do método; como o `cuts.csv` usa `HH:MM:SS`, qualquer
    ajuste moveria o limite em 1 s inteiro e removeria mais 2 s de bola morta
    sem ganho de ação preservada. Nenhuma ação viva cai dentro do corte, então o
    corte foi confirmado sem alteração `[auditoria]`;
  - pausas ordinárias sem confirmação visual de bola morta acima de 5 s foram
    preservadas `[auditoria]`;
  - a associação cor→time vem apenas do levantamento preliminar.

---

## Resumo dos cortes

| Jogo | Arquivo de saída | Cortes | Segundos removidos |
| --- | --- | --- | --- |
| 1 | Jogo1_GUARANI_vs_MANIACAS.mp4 | 2 | 66 |
| 2 | Jogo2_GBA_KINGS_vs_GUARANI.mp4 | 4 | 61 |
| 3 | Jogo3_BOTAFOGO_vs_BOTAFOGO_B.mp4 | 2 | 126 |
| 4 | Jogo4_DYNAMITE_vs_GUARANI.mp4 | 1 | 62 |
| 5 | Jogo5_GUARANI_vs_BOTAFOGO.mp4 | 0 | 0 |
| 6 | Jogo6_GUARANI_vs_DYNAMITE.mp4 | 1 | 67 |
| **Total** | | **10** | **382** |

## Pendências

- **Jogos 5 a 8 do vídeo 2** (`Torneio 3X3 - LPB - 2.mp4`): não auditados nem
  cortados nesta entrega, por não haver fonte local disponível. As linhas
  correspondentes seguem em `partidas.csv` sem alteração.
- **Upload no Drive**: as seis saídas limpas estão apenas no destino local
  canônico `Corte_videos/partidas_limpas/LPB_5s/`
  (ver `Corte_videos/auditoria_5s/entrega_local.json`). O envio para o Drive
  ainda não foi feito.
- **Divergências em aberto**, registradas acima e não resolvidas: segunda quadra
  nos jogos 3 e 4; cores dos uniformes no jogo 4; associação cor→time nos
  jogos 5 e 6; intervalo da vinheta LPB no jogo 5.
- **Categoria dos jogos**: registrada apenas pelo levantamento preliminar em
  todos os seis jogos; a auditoria integrada não a registra diretamente.
