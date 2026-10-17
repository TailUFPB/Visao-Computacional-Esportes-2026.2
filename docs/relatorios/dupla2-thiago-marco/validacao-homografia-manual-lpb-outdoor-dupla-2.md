# Validação da Homografia Manual Fixa — LPB e Outdoor — Dupla 2

**Dupla:** Thiago Lorhan & Marco Filho

**Issues relacionadas:** [#14 — Calibração da quadra 3x3](https://github.com/TailUFPB/Visao-Computacional-Esportes-2026.2/issues/14) e [#17 — Teste pipeline com vídeo outdoor](https://github.com/TailUFPB/Visao-Computacional-Esportes-2026.2/issues/17)

**Branch:** `feature/validacao-pipeline/thiago-marco`

**Método:** homografia manual fixa, com detecção/tracking de jogadores em vídeo de câmera estática.

---

## 1. Contexto do teste

Esta validação complementa o teste automático do pipeline. Em vez de depender
de keypoints previstos pelo detector de quadra em cada frame, as
correspondências manuais foram refinadas visualmente e uma única matriz de
homografia foi reutilizada durante cada vídeo.

Foram avaliados dois cenários: vídeos da LPB, com câmera mais lateral e
condições de quadra menos favoráveis, e o vídeo outdoor do dataset Nagoya, com
imagem de maior qualidade e enquadramento mais apropriado da meia quadra 3x3.

---

## 2. Resultado visual da calibração

O refinamento na interface de homografia permitiu aproximar visualmente, de
forma quase coincidente, a projeção do template às linhas da quadra real nos
frames usados para a calibração.

Esse resultado confirma que a ferramenta permite ajustar a sobreposição visual
das linhas. Ele não deve ser interpretado como uma homografia perfeita nem
como garantia de erro baixo para a posição projetada de jogadores em todas as
regiões da quadra.

---

## 3. Comparação dos cenários

| Aspecto | LPB | Outdoor |
|:---|:---|:---|
| Câmera e imagem | Perspectiva menos favorável e quadra visualmente mais ambígua | Melhor qualidade de imagem e posicionamento de câmera mais favorável |
| Projeção da homografia | Próxima à cesta, as posições ficaram aproximadamente coerentes; longe da cesta, o erro visual aumentou consideravelmente | Resultado visual de posição e alinhamento melhor que na LPB |
| Estabilidade temporal dos pontos 2D | Houve tremedeira perceptível | A tremedeira também permaneceu |
| Conclusão | Não é adequada, no estado atual, para medições espaciais precisas na quadra inteira | Geometria de partida melhor, mas ainda requer estabilização das trajetórias |

---

## 4. Interpretação da tremedeira

A matriz usada neste experimento é fixa: ela é calculada uma vez a partir dos
pontos manuais e reutilizada em todos os frames. Assim, a tremedeira observada
nos reflexos 2D dos jogadores não decorre de uma homografia recalculada por
frame.

A hipótese principal é a variação do detector/tracker: pequenas mudanças nas
bounding boxes e no ponto inferior central usado como posição do pé se tornam
visíveis após a projeção. Essa hipótese precisa ser confirmada registrando as
coordenadas brutas por `track_id` e comparando-as com as trajetórias filtradas.

O cenário outdoor mostra que uma calibração com melhor visibilidade e
perspectiva reduz o erro geométrico, mas não elimina essa instabilidade. Logo,
melhorar somente a homografia não é suficiente para obter trajetórias estáveis.

---

## 5. Próximos passos técnicos

1. Medir o erro de reprojeção com pontos de referência independentes dos
   pontos usados no ajuste, distribuídos perto e longe da cesta.
2. Exportar trajetórias brutas no plano da quadra por `track_id`.
3. Avaliar suavização temporal das trajetórias projetadas (por exemplo, média
   exponencial ou filtro de Kalman), preservando sempre a saída bruta para
   comparação.
4. Definir regra para reinicializar o filtro quando um jogador perder o track
   ou receber outro ID.
5. Manter essa avaliação isolada do pipeline automático até haver evidência de
   ganho geométrico e temporal.

## 6. Conclusão

A homografia manual fixa permitiu uma projeção visual muito mais controlável
do que a homografia automática baseada em keypoints inconsistentes. A LPB
ainda apresentou erro espacial relevante nas regiões distantes da cesta. O
vídeo outdoor apresentou resultado geométrico visualmente melhor, mas as
trajetórias projetadas continuaram tremendo. A próxima prioridade é validar o
erro em referências independentes e estabilizar as trajetórias de jogadores,
não suavizar uma matriz fixa quadro a quadro.
