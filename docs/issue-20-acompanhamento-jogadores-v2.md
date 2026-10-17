# Acompanhamento dos jogadores: segunda rodada de melhorias

Data: 5 de outubro de 2026. Este relatório complementa
[o ajuste anterior](issue-20-paulista-resultados.md), que continua disponível.

## Resultado em poucas palavras

Houve melhora mensurável na manutenção das identidades e menos “?” no minimapa.
**A melhora é parcial: não conseguimos eliminar as trocas de jogadores.**
O teste separado também melhorou, mas somente uma observação a mais ficou correta.
Não seria honesto chamar o resultado de perfeito ou de grande salto de qualidade.

Não trocamos o detector RF-DETR, o modelo de pose, a homografia do primeiro trecho
ou seu filtro de suavização. As mudanças desta etapa estão no acompanhamento:
decidir a qual pessoa pertence cada nova detecção.

## Onde assistir

Os comparativos mostram a etapa anterior em cima e a nova embaixo, no mesmo frame.
Os números são IDs internos, **não números das camisas**.

- Minuto 10 ao 11, 60 segundos:
  `outputs/issue-20/paulista/tracking_v2/selected_comparison_h264.mp4`.
- Teste separado aos 20 minutos, 15 segundos:
  `outputs/issue-20/paulista/holdout_20min/tracking_v2/selected_comparison_h264.mp4`.
- Imagens para comparar sem assistir tudo:
  `outputs/issue-20/paulista/tracking_v2/selected_0600.jpg` e
  `selected_0899.jpg`. Correspondem aos 40 segundos e ao final do primeiro trecho.
- Configuração escolhida e hashes do código:
  `outputs/issue-20/paulista/tracking_v2/selection.json`.

Os vídeos anteriores foram preservados. “Etapa anterior” aqui é o resultado já
melhorado da rodada passada, não o ByteTrack simples usado naquele comparativo.

## O que fiz de diferente, explicado visualmente

### 1. Comparação da aparência individual

Antes, as cores ajudavam principalmente a dizer “equipe rosa” ou “equipe preta”.
Agora, um modelo OSNet analisa o recorte de cada pessoa e produz uma representação
numérica de sua aparência. Ao reaparecer alguém, comparamos essa representação
com as imagens que guardamos das pessoas já acompanhadas.

Isso não identifica nomes nem lê números de camisa. Também não foi treinado
com os jogadores deste campeonato. Ajuda a distinguir pessoas, mas ainda pode
confundir colegas usando o mesmo uniforme ou um recorte com dois corpos juntos.

Testamos duas versões, pequena e maior, em CPU. A pequena foi escolhida:
o modelo maior não foi melhor na avaliação deste caso.

### 2. Várias amostras por pessoa, sem substituir todas as boas imagens antigas

Guardamos até oito representações da aparência: quatro antigas e quatro recentes.
A galeria só recebe novas amostras em detecções de alta confiança, sem sobreposição
detectada com outra caixa, e com intervalo entre atualizações.

O objetivo é ter exemplos de ângulos diferentes e evitar que uma pessoa escondida
por outra passe a ser representada pela aparência da pessoa que a escondeu.
Essa proteção depende das caixas: sobreposições não detectadas ainda passam.

### 3. Acompanhamento dos detalhes entre duas imagens vizinhas

Seguimos pequenos detalhes visuais dentro da parte superior do corpo: por exemplo,
um contraste na camisa ou no contorno da pessoa. Isso estima onde a caixa daquela
pessoa deveria estar no frame seguinte. Usamos somente estimativas com detalhes
suficientes e que também voltam aproximadamente ao ponto inicial ao fazer a
comparação no sentido inverso.

Essa continuidade visual recebe peso pequeno. Não substitui a detecção e não
mostra um atleta invisível como se estivesse observado. Quando há corte de câmera,
não continuamos esse movimento visual entre as duas câmeras.

### 4. Quem vinha sendo observado tem prioridade

Primeiro associamos as pessoas vistas recentemente — até cinco frames atrás.
Depois tentamos recuperar as identidades que estão ausentes há mais tempo,
usando as detecções que sobraram.

Isso reduz o risco de uma identidade antiga, que ficou guardada após desaparecer,
“roubar” uma detecção de outra pessoa que vinha sendo acompanhada sem interrupção.

### 5. Não aceitar qualquer aparência só porque está perto

Uma diferença de aparência muito grande impede a associação, mesmo quando a
pessoa está perto da última posição. Esse limite foi comparado em diferentes
configurações. Um limite rígido demais também foi ruim: a mesma atleta, vista
de frente e de costas, pode parecer bastante diferente.

### 6. Capacidade para a substituição observada — ainda não é gestão de elenco

O código antigo admitia três identidades por equipe durante todo o vídeo. Liberar
IDs ilimitados foi testado e piorou bastante: detecções incompletas criavam novas
identidades demais. A configuração escolhida admite três identidades rosa e
quatro pretas ao longo deste trecho, porque há entrada e saída de atletas da
equipe preta.

É uma configuração específica deste experimento. Não significa que sete atletas
participam simultaneamente nem que todas as substituições foram reconhecidas.
O programa ainda pode reaproveitar o ID errado na entrada de outra pessoa.

## Uma correção importante na avaliação anterior

A referência anterior chamada `black8` misturava a atleta de cabelo volumoso,
que sai no início, com outra atleta que continua jogando depois. São pessoas
diferentes. Confirmamos isso nas imagens completas e nos recortes sem IDs.

Preservamos o arquivo original e criamos `paulista_player_references_v2.json`,
separando as duas pessoas. As marcações dos pés não foram alteradas. Isso muda
o número de trocas de ID da etapa anterior de seis para cinco nas 31 marcações.
Portanto, o número anterior não deve ser usado como comparação definitiva.
As medidas da homografia não dependem dessa correção e continuam válidas com
as limitações já documentadas.

## Como avaliamos

Acrescentamos 72 observações em 13 instantes do primeiro minuto, olhando os
recortes das detecções **sem os IDs do acompanhamento**. São referências de
desenvolvimento: foram usadas para comparar e escolher configurações.

Para contar identidades corretas, buscamos a melhor correspondência entre cada
pessoa real e um ID do programa. Renumerar todos os IDs não é erro. Porém, um ID
não pode representar duas pessoas diferentes, e fragmentar a mesma pessoa em
vários IDs perde acertos. Um “?” ou uma pessoa ausente não conta como acerto.
Essa contagem não é uma avaliação completa de rastreamento em todos os frames.

| Primeiro minuto: 72 observações | Etapa anterior | Nova |
| --- | ---: | ---: |
| Associações de identidade corretas | 57/72 — 79,2% | 64/72 — 88,9% |
| Observações sem ID seguro | 5 | 2 |
| Observações ausentes | 1 | 0 |
| Trocas de ID entre as observações da mesma pessoa | 4 | 5 |
| Aparições de “?” efetivamente desenhadas no minimapa | 500 | 368 |

**O número de trocas nesta amostra aumentou de quatro para cinco.** A identidade
global ficou mais consistente para mais observações, mas não melhorou em todas
as medidas. Uma troca seguida de recuperação pode somar duas trocas, enquanto
ficar com a identidade errada até o fim pode somar somente uma.

As 500 e 368 aparições de “?” contam pessoa por frame, não pessoas diferentes.
A redução é de aproximadamente 26%. Ambas as versões tiveram 16 frames com
mais de seis pontos projetados; essa métrica não melhorou e precisa de conferência
densa para separar substituições, duplicatas e falsos positivos.

Nas 31 marcações anteriores, agora com as identidades corrigidas:

| Conferência adicional no primeiro minuto | Etapa anterior | Nova |
| --- | ---: | ---: |
| Associações de identidade corretas | 22/31 | 24/31 |
| Trocas de ID na amostra | 5 | 4 |
| Erro médio do ponto exibido, reconvertido para o vídeo | 11,54 px | 11,29 px |

Três marcações estão no frame inicial, durante a confirmação da câmera, sem
projeção nas duas versões. O erro dos pés exclui observações ausentes ou cortadas.
O ganho de 0,25 pixel é pequeno perante a incerteza de 4–8 pixels da marcação:
**não há demonstração de melhora relevante de posição nesta etapa.**

### Teste num segundo trecho, sem reajustar os parâmetros

Congelamos os parâmetros em `selection.json` antes de avaliar os resultados do
trecho dos 20 minutos. Nesse trecho, extraímos 225 frames e fizemos uma nova
calibração automática da câmera. As duas versões compartilham essa mesma
calibração, detecções e poses. Anotamos 25 identidades em cinco instantes.

| Segundo trecho: 25 observações | Etapa anterior | Nova |
| --- | ---: | ---: |
| Associações de identidade corretas | 20/25 — 80% | 21/25 — 84% |
| Trocas de ID na amostra | 3 | 3 |
| Observações sem ID seguro | 1 | 1 |
| Aparições de “?” no minimapa | 58 | 48 |

É um ganho pequeno, não uma prova ampla de generalização. É outro instante do
mesmo jogo, não outro campeonato. Não medimos a precisão dos pés nesse segundo
trecho. Os IDs recomeçam em cada clipe: não foi testada identidade contínua entre
o minuto 11 e o minuto 20. Pessoas totalmente fora da imagem ou fortemente
ocultas não foram rotuladas nessa avaliação esparsa.

## O que foi testado e não escolhido

Foram preservadas cerca de 60 saídas de comparação, incluindo controles e a
cópia selecionada. A pasta contém os resultados brutos; não é necessário abrir
tudo para compreender a conclusão.

- Liberar IDs ilimitados: reduziu “?”, mas piorou a identidade. Rejeitado.
- Usar movimento visual e galerias de cores com peso alto: aumentou fragmentação.
- Galerias feitas apenas de cor de cabeça, tronco e pernas: não superaram a versão
  escolhida. Acrescentar cores dos calçados também não deu vantagem suficiente.
- OSNet maior: melhor candidato teve 61/72, abaixo dos 64/72 escolhidos.
- Agrupar aparências usando o vídeo inteiro: algumas equipes ficaram estáveis,
  mas houve confusão de frente/costas e de equipe. Uma combinação experimental
  teve os mesmos 64/72, sem superar a escolhida e dependendo de frames futuros.
- Filtros de aparência muito rígidos: recusaram também observações da pessoa certa.

A versão escolhida é `continuity_f0.2_c1`: OSNet pequeno, peso de aparência 2,
peso visual 0,2, limite de diferença de aparência 0,5 e associação em duas etapas.
Esses números são parâmetros dos custos internos, não probabilidades de acerto.

## O que ainda impede um acompanhamento confiável durante o jogo inteiro

1. Caixas com duas pessoas juntas podem misturar aparência, cor de equipe e pés.
2. A diferença de aparência entre frente e costas ainda é grande; colegas de
   equipe podem parecer mais próximos que dois ângulos da mesma pessoa.
3. A atleta que sai e a que entra ainda podem receber o mesmo ID. Ampliar o limite
   de identidades não resolveu completamente essa decisão.
4. Pés fora da imagem continuam sem posição segura. Isso não se corrige apenas
   com um modelo maior ou com suavização do minimapa.
5. As regras de equipe rosa/preta e arbitragem verde continuam específicas deste
   jogo. Não temos um classificador universal de árbitros e equipes.
6. A avaliação usa poucos instantes. Não anotamos cada pessoa em cada frame,
   então não temos uma medida completa de perdas, duplicatas ou falsos positivos.

As referências foram escolhidas sobretudo entre pessoas que o detector encontrou.
Logo, estes números **não medem a capacidade do detector de encontrar todos os
atletas**. Mostram melhora na associação das detecções existentes. A hipótese de
que o acompanhamento é o principal gargalo é coerente com os casos vistos, mas
não foi demonstrado que o detector já esteja no seu melhor resultado.

O próximo avanço substancial exige uma avaliação densa de trechos com oclusões
e substituições e, provavelmente, um reconhecedor adaptado a jogadores usando
uniformes iguais. Nesta rodada, aumentar o tamanho do reconhecedor genérico
não bastou. Nenhum novo treinamento foi realizado.

## Arquivos e reprodução

Tudo permanece experimental, separado de `src/`. Não houve commit, push ou
encerramento da issue. As matrizes existentes e os resultados antigos foram
preservados. Os downloads dos dois modelos ficam em `models/reid/`; a versão
maior não é usada no resultado escolhido.

Na raiz, com o ambiente existente e os caches já preparados:

```bash
.venv/bin/python experiments/homography_improvement/select_tracking_result.py
.venv/bin/python experiments/homography_improvement/tracking_v2.py render --name selected
.venv/bin/python experiments/homography_improvement/assess_tracking_v2.py \
  --references experiments/homography_improvement/tracking_audit_references.json \
  --output outputs/issue-20/paulista/tracking_v2/metrics_audit_all.json
.venv/bin/python experiments/homography_improvement/assess_additional_clip.py
.venv/bin/python experiments/homography_improvement/test_tracking_v2.py
.venv/bin/python experiments/homography_improvement/verify_tracking_v2.py
```

`select_tracking_result.py` reaplica a configuração já escolhida; não refaz a busca.
As saídas JSON estão em `tracking_v2/metrics_audit_all.json`,
`metrics_original_corrected.json` e `holdout_20min/metrics/tracking_holdout.json`.
Os arquivos `*_search.json` guardam parâmetros e resultados das buscas.

O render gera MP4V. Para converter o primeiro comparativo novamente:

```bash
ffmpeg -v error -y \
  -i outputs/issue-20/paulista/tracking_v2/selected_comparison.mp4 \
  -c:v libx264 -threads 2 -preset veryfast -crf 21 -pix_fmt yuv420p \
  -movflags +faststart \
  outputs/issue-20/paulista/tracking_v2/selected_comparison_h264.mp4
```

Após refazer o render, refaça também a conversão antes de verificar os vídeos.
O verificador confere a sequência dos caches, os hashes do código escolhido,
a quantidade de frames e a decodificação integral dos dois vídeos. Isso certifica
integridade dos arquivos, **não** ausência de erros de identidade.

As referências estão em `experiments/homography_improvement/`:
`tracking_audit_references.json`, `paulista_player_references_v2.json` e
`tracking_holdout_20min.json`. Os recortes usados para anotá-las permanecem nas
pastas `tracking_v2/reference_sheets/` de cada trecho.

### Origem do reconhecedor

Utilizamos código e pesos públicos do autor do
[OSNet / Torchreid](https://github.com/KaiyangZhou/deep-person-reid), com pesos
do [repositório oficial do modelo](https://huggingface.co/kaiyangzhou/osnet).
O código externo e sua licença MIT estão em `vendor/`; os manifestos registram
os hashes dos pesos e das detecções. Os pesos foram carregados como tensores,
sem executar objetos serializados, e todas as camadas foram conferidas.
