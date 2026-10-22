# Task 4, rodada 2 — melhorar identidade e time no Paulista

Data: 2026-10-20 · Branch: `feature/integracao-paulista/chaves` · Pedido: "continuar melhorando,
tentar soluções e ideias novas e melhorar o máximo possível", comparando com a versão da Sarah.

## Intenção

A rodada 1 integrou a calibração da Sarah ao tracking v2 do Thiago e mediu identidade num teste
cego (89% na E2, 55% na Final). A comparação com a versão da Sarah (`main_3x3.py`, commit
`7c72e3a`) mostrou que o time dela é melhor (88% contra 72% na Final) e que a rodada 1 avaliou o
classificador do Carlos de forma injusta (recortes com fundo). No tracker do Thiago o time é uma
trava dura: track e detecção de times diferentes não se ligam, e a quota por time é de vida
inteira. Um erro de time vira erro de identidade. A hipótese desta rodada é que melhorar o time
melhora a identidade, principalmente na Final.

## Objetivos

1. Refazer de forma justa a comparação de classificadores de time (CVAT), com e sem fundo.
2. Levar para o tracking v2 o melhor classificador (ideia da Sarah) e medir identidade.
3. Testar ideias novas, uma de cada vez, medindo cada uma.
4. Teste cego novo: 4 trechos inéditos, anotados antes de rodar qualquer tracking neles.
5. Corrigir no README, no comentário e nos slides a conclusão errada sobre o `TeamClassifierColor`.

## Protocolo

- **Desenvolvimento:** os 6 trechos da rodada 1 (as referências já foram vistas).
- **Teste:** 4 trechos novos (E2 130 s e 340 s; Final 115 s e 290 s), referências no commit
  `6ff2195`, gravado antes de qualquer tracking neles. Só entra quem aparece em 2 ou mais frames.
- Toda decisão de parâmetro é tomada no desenvolvimento e congelada antes de olhar o teste.
- Ponto de partida no teste: o tracking da rodada 1 sem mudança (antes e depois).

## Experimentos (cada um medido sozinho e depois combinado)

| # | Ideia | De onde vem |
|---|---|---|
| T1 | Classificador do Carlos com recorte sem fundo (segmentação YOLO26m-seg) | Sarah |
| T2 | Tronco pelo polígono ombros-quadris da pose, sem modelo de segmentação | nova |
| T3 | Híbrido: árbitro pela regra de cor da config, 2 grupos só entre os jogadores (sem escolher 2 ou 3 grupos por jogo) | nova |
| T4 | Time de baixa confiança vira "desconhecido" e não trava a associação | nova |
| I1 | Pausar o tracker nas emendas do vídeo limpo (sem velocidade nem gate de posição) e religar só pela aparência | Sarah (`--segments`) + nova (religar em vez de reiniciar) |
| I2 | Quota por time só sobre tracks ativos, para aceitar substituições | pendência da rodada 1 |
| I3 | Re-ID maior (OSNet x1_0) | nova |

## Não objetivos

Re-treinar modelos; processar as partidas inteiras; mudar o comportamento padrão sem config
(o experimento original do Thiago continua igual).

## Anti-objetivos

Ajustar no teste; reportar o desenvolvimento como se fosse cego; publicar ou dar push sem
autorização.
