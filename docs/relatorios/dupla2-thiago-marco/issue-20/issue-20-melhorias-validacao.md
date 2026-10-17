# Vídeo → minimapa: o que mudou e o que ainda falha

## Entenda as três partes do processo

1. Encontrar pessoas no vídeo: o modelo desenha uma caixa em volta de cada
   pessoa que considera jogador. Pode deixar um atleta passar ou incluir alguém
   que não participa da partida.
2. Acompanhar quem é quem: o programa tenta manter o mesmo número, ou ID, para
   o mesmo atleta durante o vídeo. Pode perder alguém escondido ou trocar IDs.
3. Colocar a pessoa no minimapa: o lugar onde ela pisa no vídeo é convertido
   para o ponto correspondente na quadra desenhada. Essa conversão é a homografia.

Uma homografia melhor não faz o modelo enxergar alguém escondido e não ensina
o sistema a distinguir juiz de atleta. Neste experimento, a posição na quadra
também ajuda a escolher quais pessoas podem receber um ID; por isso, delimitar
a área errada pode afetar o acompanhamento.

## O que fiz de diferente, em linguagem direta

### Ajustei o indoor ao vídeo disponível

A configuração de Marco se referia ao Jogo12, mas o vídeo disponível era de
Jogo11. Marquei quatro quinas do garrafão no Jogo11 para refazer a correspondência
com a quadra desenhada. Conferi outras linhas, não usadas nesse ajuste, e também
uma imagem aos 20 segundos, fora do trecho inicial. O alinhamento melhorou.

No outdoor, refazer o ajuste pelas quinas da área azul piorou a comparação com
outras linhas. Descartei essa tentativa e mantive a conversão de Marco. Portanto,
a melhoria outdoor não veio de uma nova homografia.

### Escolhi manualmente seis pessoas para iniciar os IDs

Essa escolha ocorreu no primeiro instante do vídeo. Depois, o programa tentou
acompanhar essas pessoas. Não houve descoberta automática dos seis participantes.
Os juízes não foram incluídos na escolha inicial.

O programa usa a posição, o movimento recente e as cores da região da camisa
para continuar cada ID. Não há uma etapa dedicada a reconhecer e excluir juízes.
Um juiz sem caixa no resultado final não prova que o modelo aprendeu a diferença
entre juiz e jogador. A idade não é usada nessa decisão.

### Tentei manter a identidade quando as pessoas se movimentam

O programa procura cada jogador perto do lugar onde espera encontrá-lo, com
cores de camisa parecidas. Se não encontra uma pessoa que combine, não desenha
o ID naquela imagem. Guarda a identidade, mas não possui uma recuperação forte
para quem reaparece depois de ficar escondido.

A previsão pode se afastar do atleta real ou o ID pode passar a outra pessoa.
Nesse segundo caso, as cores guardadas também podem começar a representar a
pessoa errada. Portanto, manter seis números possíveis não garante acompanhar
os seis atletas corretos.

Também rejeitei pessoas fora da área configurada, caixas pouco confiáveis e
caixas muito sobrepostas. No indoor, caixas com menos de 55 pixels de altura
foram rejeitadas para reduzir pessoas sentadas. Essa regra pode também rejeitar
um atleta parcialmente visível e depende desta câmera e resolução.

### Melhorei o ponto usado como posição dos pés

Antes, usava o meio da borda inferior da caixa em volta da pessoa. Essa borda
nem sempre coincide com o chão onde ela pisa. Acrescentei uma estimativa dos
tornozelos: quando os dois parecem confiáveis, uso a região dos pés, com uma
pequena correção para a sola. Caso contrário, volto ao ponto inferior da caixa.
Isso muda a posição no minimapa, não quem participa da partida nem qual ID recebe.

### Reduzi pequenos saltos no minimapa

Em vez de aceitar toda mudança de posição imediatamente, combinei a medida
nova com o movimento recente. O ponto fica menos trêmulo, mas um pouco atrasado:
aproximadamente 1–2 imagens, ou 33–67 milissegundos, no teste.

Quando não há uma pessoa encontrada e ligada ao ID, não desenho uma posição
prevista como se fosse uma observação real. Isso explica desaparecimentos curtos,
mas não resolve deixar de recuperar alguém que já voltou a aparecer.

## Revisão visual do usuário

Indoor: um atleta deixa de ser acompanhado após ficar escondido por cerca de
um segundo; uma pessoa que não participa da partida permanece identificada;
juízes não aparecem identificados no resultado final.

Outdoor: resultado melhor, mas o ID 6 desaparece em algumas imagens após ficar
escondido e reaparece em outras; o juiz não recebe identificação final.

Esses relatos mostram falhas que os números de uma amostra pequena não cobrem.
Ainda não foi determinado, imagem por imagem, se o atleta foi perdido pelo
modelo que encontra pessoas ou pelo programa que mantém os IDs. Também falta
confirmar se a pessoa indevida entrou na escolha inicial ou recebeu um ID depois.
Não atribuir uma causa definitiva antes dessa conferência.

Usar somente pessoas dentro da meia quadra é uma boa restrição para excluir
pessoas da outra quadra e de fora do jogo, mas não basta: juízes podem entrar na
área, atletas podem sair dela por instantes e duas pessoas próximas podem trocar
de ID. É necessário combinar a área correta com identificação de equipe/juiz
e recuperação de atletas que reaparecem. Essa correção ainda não foi implementada.

## Como interpretar os resultados abaixo

“px” significa pixels da imagem: indoor foi analisado em 640×360 e outdoor em
1280×720. Os valores das duas cenas não são diretamente comparáveis.

O erro dos pés foi calculado apenas quando havia uma pessoa identificada no
resultado. Perder um jogador não aumenta automaticamente esse erro. Assim, uma
posição média melhor pode coexistir com acompanhamento pior. Foram verificadas
somente 11 observações indoor e 17 outdoor, não cada pessoa em cada imagem.
“Zero trocas na amostra outdoor” não significa “zero falhas no vídeo”.

As medidas em metros usam dimensões adotadas para desenhar a quadra, não medidas
feitas no local. Não comprovam precisão real em centímetros. A comparação tem
ajuda manual na escolha inicial dos atletas e não valida um jogo inteiro.

## Detalhes técnicos para reprodução

Os trechos seguintes preservam nomes dos métodos, parâmetros e arquivos para
quem quiser reproduzir o experimento. A explicação das decisões está acima.

Data: 2026-10-04. Implementação CPU em `experiments/homography_improvement/`.
Resultados em `outputs/issue-20/improved/`. Não houve commit/push nem mudança no
pipeline principal ou nas matrizes originais do Marco.

## Dados e comparação

Indoor: `videos/jogos_lpb/Jogo11_teste_5m30_1min.mp4`, 640×360, primeiros 300
frames/10 segundos. É uma recalibração para Jogo11; não certifica a calibração
Jogo12 de Marco, cujo vídeo não está disponível.

Outdoor: `videos/outdoor/top/IMG_0115.MOV`, reduzido a 1280×720, primeiros 300
frames/~10,01 segundos. Escala da matriz antiga compensada explicitamente.

RF-DETR local reaproveitado. Detecções e poses foram armazenadas e reutilizadas
nos cinco modos, evitando atribuir diferenças à aleatoriedade da inferência.
Baseline: H refinada de Marco, bbox bottom-center e ByteTrack. Depois: geometria
selecionada, seis atletas inicializados manualmente, associação por movimento e
cor, pose conservadora e suavização. A comparação inclui intervenção manual no
elenco: não equivale a uma melhoria totalmente automática do ByteTrack.

## Ordem executada

1. Calibração no vídeo: indoor ajustado pelas quatro quinas do garrafão no
   Jogo11; outdoor candidato pelas quatro quinas da área azul.
2. Template independente de pixels: 15 m de largura, profundidade nominal
   indoor 14 m/outdoor 11 m; garrafão, linha de lance livre e arcos desenhados
   com escala uniforme. Dimensões não medidas no local.
3. Validação geométrica: linhas/arcos distintos dos pontos de ajuste; segundo
   frame aos 20 s fora do intervalo de calibração. Outdoor candidato pior foi
   rejeitado e H anterior mantida.
4. Pés: YOLO11n-pose em crops, dois tornozelos com confiança mínima 0,65 e
   checagem de plausibilidade; fallback bbox. Ponto horizontal médio dos
   tornozelos e pé mais baixo com pequena compensação para a sola.
5. Identidades: elenco inicial manual, Kalman de velocidade, cor de camisa,
   Hungarian, gates físicos, supressão de caixas duplicadas IoU >0,5. No indoor
   descartam-se caixas de altura <55 px para reduzir pessoas sentadas; é uma
   heurística específica desta câmera, não generalizável sem recalibrar.
6. Suavização: filtro de movimento e offset de pose, resposta adaptada à
   velocidade; observações ausentes não desenhadas. Checagem conjunta do erro de
   posição e atraso, pois reduzir tremor sozinho não comprova melhoria.

## Geometria

| Cena | Referências de desenvolvimento: antes → depois | Frame aos 20 s: antes → depois |
|---|---:|---:|
| Indoor | 42,85 → 2,38 px | 49,65 → 1,79 px |
| Outdoor | 3,47 → 3,47 px (H mantida) | 2,92 → 2,92 px |

O candidato outdoor resultou em 6,72 px e foi rejeitado. Referências são
anotações visuais manuais. Metros registrados nos JSONs são nominais, não
precisão real centimétrica. O holdout é temporal na mesma câmera, não outra
câmera nem teste independente em vários jogos.

## Posição e estabilidade

11 referências manuais indoor e 17 outdoor em frames 0/90/270. Comparação do
ponto exibido, reprojetado para o vídeo, contra contato manual dos pés:

| Indicador | Indoor antes → depois | Outdoor antes → depois |
|---|---:|---:|
| Erro médio da posição exibida | 8,99 → ~7,35 px | 8,02 → ~4,46 px |
| Trocas de identidade na amostra | 1 → 2 | 2 → 0 |
| Referências sem observação | 3 → 0 | 6 → 0 |
| Atraso estimado do filtro | 0 → 1–2 frames | 0 → 1–2 frames |

As referências foram consultadas durante desenvolvimento, não são benchmark
cego. A comparação de erros usa apenas referências observadas em cada modo;
há diferença de cobertura. A redução das ausências também vem da inicialização
manual que evita o aquecimento do ByteTrack. Conferir os JSONs finais para
valores precisos, IDs por pessoa e os cinco modos.

O P90 da diferença de segunda ordem da trajetória caiu de ~0,260 para ~0,064
unidades nominais no indoor e ~0,130 para ~0,025 no outdoor. Isto é proxy de
oscilação: também mistura movimento real e depende da calibração. Em ambos os
casos há redução contra o modo elenco/bbox com a mesma geometria, e o erro
visual amostrado não aumentou. A estimativa de atraso é contra trajetória bruta,
não contra um sensor externo. 1–2 frames correspondem a ~33–67 ms.

## Limitações observadas

- Indoor melhorou geometria e posições, mas NÃO melhorou a identidade em todas
  as verificações. Há troca entre jogadores próximos e risco de associação a
  outra pessoa; contagem de seis IDs não prova elenco correto.
- Identidade outdoor sem troca na amostra não garante o restante dos frames.
- Pose sem filtro aumentou a oscilação, especialmente no indoor. Não promover
  pose isolada como vencedora só porque os pés parecem mais corretos.
- Trechos curtos, baixa resolução indoor, oclusões, saltos e pessoas em outra
  quadra permanecem limitações. Não foi validado um jogo inteiro.
- Não houve medição física da quadra, calibração de distorção da lente, ReID
  treinado nem certificação da identificação de todos os atletas.

## Avaliação pelo usuário

Abra `videos/comparison_h264.mp4`: antes em cima, depois embaixo. Os dois usam
o mesmo template novo; a parte de cima reconstrói o baseline, não reutiliza o
antigo MP4. Compare especialmente: pés versus linhas, jogadores próximos,
trocas de ID e atraso ao iniciar/parar. `videos/improved.mp4` tem só o depois.

Arquivos auditáveis: `config/selection.json` (matriz efetivamente escolhida),
`metrics/geometry.json`, `metrics/holdout.json`, `metrics/pipeline.json`,
`cache/*.jsonl`, referências e scripts no diretório do experimento. O arquivo
`config/camera_to_world.json` registra o candidato; no outdoor ele foi rejeitado.

Testes automatizados cobrem corners, round trip, decisão de rejeição outdoor,
melhoria geométrica indoor, fallback de pose, dois tornozelos, duplicatas,
ausências e preservação de identidade em um caso simples. Não substituem a
validação visual/tracking de jogo inteiro.

Reprodução: consulte `experiments/homography_improvement/README.md`.

## Verificação dos artefatos

- 9 testes automatizados aprovados; `py_compile` e `git diff --check` passaram.
- Ambos os comparativos H.264 têm 1560×1080 e exatamente 300 frames: indoor
  10,000 s e outdoor 10,011 s. FFprobe contou os frames e FFmpeg decodificou
  integralmente ambos sem erro.
- Foram inspecionadas imagens comparativas e overlays geométricos. Não houve
  revisão humana de cada frame do vídeo inteiro.
