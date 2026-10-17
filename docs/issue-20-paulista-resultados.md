# Issue 20: resultado do teste no Paulista 3x3

Atualização de 5/10/2026: o acompanhamento recebeu uma segunda rodada de testes.
Veja [resultados e correção das referências de identidade](issue-20-acompanhamento-jogadores-v2.md).
Os números de identificação abaixo são o registro da primeira rodada; a nova
avaliação separa duas atletas que estavam misturadas numa referência antiga.
As medidas de homografia não mudaram por causa dessa correção.

## Resultado e arquivos para assistir

Conseguimos criar a homografia sem marcar os cantos manualmente neste trecho,
melhorar o encaixe das linhas e reduzir as trocas de identificação e a oscilação.
**Ainda não conseguimos um minimapa perfeito.** Há trocas de jogadores, posições
incertas e limitações de câmera e de uniforme descritas abaixo.

- Comparação, antes em cima e depois embaixo: `outputs/issue-20/paulista/videos/comparison_h264.mp4`.
- Apenas o resultado novo: `outputs/issue-20/paulista/videos/improved_h264.mp4`.
- Vídeo completo baixado: `videos/campeonato_paulista_3x3/DtmIwcdTpE8.mp4`.
- Trecho processado: `videos/campeonato_paulista_3x3/teste_10m_11m.mp4`.
- Números: `outputs/issue-20/paulista/metrics/`.

O link fornecido tem aproximadamente **5 horas e 6 minutos**, não 30 minutos.
Processamos o minuto 10 ao 11: 900 imagens, a 15 imagens por segundo, em CPU.
Não foi analisado o campeonato inteiro. O comparativo usa as mesmas detecções
nos dois métodos. O “antes” é uma referência simples preparada para este vídeo,
não a matriz do Marco aplicada indevidamente a uma câmera diferente.

## O que mudou, na prática

1. **A própria pintura amarela fornece os quatro cantos da área perto da cesta.**
   Com esses cantos e as dimensões oficiais presumidas, o programa calcula a
   relação entre a imagem e o desenho da quadra. Usa uma imagem formada pela
   mediana de vários frames iniciais, para diminuir a interferência dos atletas.
   Não escolhi esses quatro cantos à mão no Paulista.
2. **As linhas brancas ajustam esse primeiro encaixe.** O programa procura ajustes
   pequenos que aproximem as linhas projetadas da pintura observada. Uma melhora
   nessa imagem não basta: conferimos também outra imagem, aos 10min30s.
3. **A câmera precisa continuar mostrando a mesma quadra.** O programa compara
   detalhes do piso com a imagem de referência. Se perde essa correspondência,
   limpa o minimapa e avisa que a projeção está suspensa. Ao retornar à câmera
   principal, espera três confirmações antes de voltar a projetar.
4. **As identidades usam posição, movimento e aparência da camisa.** Neste jogo,
   rosa e preto indicam equipes; verde indica arbitragem. Não é uma classificação
   universal de árbitros. As identidades iniciais são criadas automaticamente.
5. **O ponto projetado procura representar os pés, não o centro do corpo.**
   Usa tornozelos confiáveis, com uma pequena correção até a sola. Se a estimativa
   não é plausível, usa o centro da borda inferior da caixa da pessoa. Se os pés
   estão cortados pela borda do vídeo, não inventa um ponto no chão.
6. **Um filtro de Kalman reduz os saltos na exibição.** Ele estima posição e
   velocidade a partir das observações anteriores e combina essa previsão com
   a observação atual. Não muda a matriz da quadra e não garante a identidade.
7. **Uma pessoa visível sem identidade segura aparece com “?”.** Isso evita que
   um atleta desapareça do minimapa apenas porque a associação de identidade
   falhou. Não significa que recuperamos quem ele é.

## Como medimos e o que os números mostram

Para avaliar a quadra, marquei 15 pontos de linhas curvas no frame de 10min30s,
fora das imagens usadas na calibração inicial. Medimos a distância dessas marcas
até as linhas projetadas. É uma distância até linhas, **não** uma comparação
com 15 correspondências exatas de pontos. A marcação tem incerteza de 3–5 pixels.

| Medida da quadra | Inicial automático | Após ajuste das linhas |
| --- | ---: | ---: |
| Distância média | 6,55 px | 4,40 px |
| Percentil 90: 90% das marcas abaixo deste erro | 10,68 px | 8,11 px |
| Pior marca | 13,93 px | 15,15 px |

A média melhorou cerca de 33%, mas a pior marca piorou. Portanto, não existe
encaixe perfeito demonstrado. Veja `images/geometry_holdout_refined.jpg` na
pasta de resultados. As referências reutilizáveis estão em
`assets/homography_validation/paulista_10m30s_arcs.json` e na imagem ao lado.

Para avaliar jogadores, marquei 31 observações em seis frames, incluindo nomes
visuais para acompanhar a mesma pessoa. São checagens esparsas usadas durante
o desenvolvimento, não uma avaliação independente de cada frame do vídeo.

| Medida dos jogadores | Antes | Depois |
| --- | ---: | ---: |
| Trocas de ID nessas checagens | 17 | 6 |
| Erro médio do ponto exibido, reconvertido para o vídeo | 12,10 px | 11,54 px |
| Indicador de oscilação, percentil 90 | 0,387 | 0,212 |

O indicador de oscilação mede mudanças de movimento entre frames em metros
nominais; movimento real, cobertura e erros de identidade também o afetam.
Não deve ser lido como erro geométrico ou precisão física.
O ganho de posição de 0,56 pixel é pequeno perante a incerteza de 4–8 pixels
das marcações dos pés. Sem suavização, a pose teve média de 9,75 pixels,
mas oscilou mais: o filtro faz uma troca entre estabilidade e precisão instantânea.
Erros médios excluem observações ausentes ou suprimidas, não as contam como acertos.

Foram 99 frames sem projeção: dois iniciais de confirmação e 97 na troca de
câmera, aproximadamente entre 18,53 e 25 segundos do trecho. A transição suave
entre câmeras ainda deixa passar alguns frames nas bordas. Detectar outra câmera
não prova que é replay: também pode ser uma câmera alternativa ao vivo.
Houve 556 observações com “?” ao longo do minuto — não 556 pessoas diferentes.
Ainda há confusão principalmente entre jogadores de preto.

## Comparação com LPB e drone

Também entregamos referências de linhas aos 20 segundos dos vídeos anteriores,
em `assets/homography_validation/`, e um benchmark reproduzível.

- **Indoor:** a matriz do Marco, preparada para Jogo 12, teve média de 49,65 px
  no Jogo 11 disponível. A calibração assistida específica do Jogo 11 teve
  1,79 px. Isso mostra incompatibilidade de câmera, não superioridade geral
  do nosso método. O refinamento automático adicional teve 2,00 px e foi rejeitado.
- **Outdoor/drone:** a calibração original teve 15,73 px; a refinada do Marco,
  2,92 px. Nosso ajuste automático adicional teve 3,07 px e foi rejeitado.
  Mantivemos a matriz anterior, que foi melhor nas referências separadas.
- **Distorção da lente:** investigamos se uma correção radial simples deixava
  as linhas mais retas. O ganho no drone foi somente 0,00088 px e não justifica
  alterar a imagem. O teste pressupõe uma lente simplificada e seleciona pixels
  próximos das linhas previstas; não demonstra ausência de distorção e não
  substitui uma calibração física de lente.

Os valores em metros nos JSONs usam dimensões presumidas da quadra. Não medimos
as quadras no local: não são certificados de precisão centimétrica.

## Limites da automação e trabalho ainda pendente

A detecção amarela foi testada também numa imagem aos 20 minutos e funcionou.
Aos 30 minutos recusou a calibração porque a área estava cortada; numa imagem
aos 60 minutos recusou porque não encontrou uma região suficiente. Isso é uma
recusa segura, não generalização completa. A solução pressupõe área amarela,
cesta à direita da imagem e dimensões corretas. Outras quadras precisam de outro
detector ou de uma calibração assistida inicial.

O acompanhamento admite até três identidades por equipe e não resolve
substituições de elenco. As regras de cor precisam mudar em jogos com outros
uniformes. O modelo de pontos de quadra existente não forneceu evidência suficiente
para substituir essa calibração. Uma tentativa de ler números de camisa também
falhou nesta resolução e não foi incorporada.

Para afirmar conclusão integral, ainda precisamos: identidades confiáveis após
oclusões e substituições; teste independente com mais trechos/câmeras; tratamento
melhor das transições; e tolerância de erro combinada com a equipe. “Perfeito”
não é um critério que esses dados sustentem.

Quanto à issue: há comparações locais LPB e drone, avaliação reutilizável,
referências anotadas e documentação. Isso atende às entregas técnicas de
comparação, mas não é uma declaração de que todos os problemas foram resolvidos.
Nada foi publicado no GitHub, commitado ou marcado como concluído nesta execução.

## Reproduzir sem recalcular a detecção

Na raiz do projeto:

```bash
.venv/bin/python experiments/homography_improvement/broadcast_replay.py
.venv/bin/python experiments/homography_improvement/assess_broadcast.py
.venv/bin/python experiments/homography_improvement/benchmark_broadcast_geometry.py
.venv/bin/python experiments/homography_improvement/benchmark_geometry.py
.venv/bin/python experiments/homography_improvement/test_broadcast.py
.venv/bin/python experiments/homography_improvement/test_improvement.py
```

Os caches preservam as detecções e poses dos mesmos 900 frames. Os vídeos gerados
pelo replay são `comparison.mp4` e `improved.mp4`; os arquivos `_h264.mp4` são
conversões para facilitar a reprodução. Não misturar coordenadas de resolução
original com as de 1280×720 utilizadas neste experimento.

Para uma avaliação nova, `evaluate_lines.py --help` descreve os arquivos de
referências e calibração. Exemplo com referências antigas:

```bash
.venv/bin/python experiments/homography_improvement/evaluate_lines.py \
  --references assets/homography_validation/outdoor_20s_lines.json \
  --calibration outputs/issue-20/improved/outdoor/config/benchmark_marco.json \
  --output /tmp/outdoor_avaliacao.json
```

Confira o nome real da variante em `config/` antes de executar. Ao usar `--video`,
o avaliador extrai o instante anotado, mas é responsabilidade de quem avalia
confirmar que é a imagem e a câmera correspondentes às referências. Para câmera
que se move, use a matriz já corrigida para o frame avaliado.
