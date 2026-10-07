# Guia para apresentar a issue #20

Planejamento: cerca de **65 minutos de preparação** e **7 minutos de fala**.
Não rode modelos novamente antes da apresentação: os vídeos já estão prontos.

## Preparação quando chegar em casa

1. **0–10 min:** leia `issue-20-entregas-thiago.md` e a mensagem ao Marco.
   Guarde a distinção: homografia coloca uma posição na quadra; acompanhamento
   decide de quem é essa posição. ID errado não prova homografia errada.
2. **10–25 min:** assista ao comparativo principal abaixo. A versão anterior
   está em cima, a nova embaixo. Escolha um momento claro e um erro ainda presente.
3. **25–35 min:** assista ao segundo trecho. É o mesmo jogo, outro intervalo,
   não outro campeonato; os IDs recomeçam. O ganho é pequeno.
4. **35–45 min:** veja o comparativo de geometria/câmera. Entre aproximadamente
   18,5 e 25 segundos, a tomada muda e a projeção é suspensa. Não diga que
   detectamos replay: detectamos incompatibilidade com a câmera de referência.
5. **45–55 min:** ensaie a fala abaixo uma vez, sem decorar números adicionais.
6. **55–65 min:** deixe os três arquivos abertos, confira som/tela e tenha
   os relatórios acessíveis. Se faltar tempo, use só o vídeo principal e o resumo.

## Arquivos para abrir — caminhos a partir da raiz

| Mostrar | Arquivo local | Duração |
|---|---|---|
| IDs: antes em cima, depois embaixo | `outputs/issue-20/paulista/tracking_v2/selected_comparison_h264.mp4` | 60 s |
| Segundo trecho | `outputs/issue-20/paulista/holdout_20min/tracking_v2/selected_comparison_h264.mp4` | 15 s |
| Geometria e mudança de câmera | `outputs/issue-20/paulista/videos/comparison_h264.mp4` | 60 s |

Esses vídeos estão neste notebook, **não no Git**. Copie-os separadamente se
for apresentar em outro computador. Leia as legendas: no terceiro vídeo, o
comparativo é anterior à última melhoria de identidades.

## Fala sugerida — 7 minutos

**0–1 min — objetivo e divisão da dupla**

“Queremos colocar os jogadores do vídeo no minimapa da quadra. Marco refinou
as calibrações e melhorou nossas ferramentas. Minha parte foi testar com
referências independentes, automatizar parte da calibração e melhorar o
acompanhamento. Mantive a calibração outdoor dele, porque passou melhor no teste.”

**1–2 min — como a quadra foi ajustada**

“No Paulista, o programa procura a área amarela, usa seus cantos para iniciar
o encaixe da quadra e melhora esse encaixe pelas linhas brancas. Não precisei
clicar cada canto nesse caso, mas isso ainda depende desse tipo de quadra.
Em 15 referências de um frame posterior, o erro médio caiu de 6,55 para
4,40 pixels. O pior ponto piorou, então não é um encaixe perfeito.”

**2–3 min — câmera e posição dos pés**

Mostre o terceiro vídeo, especialmente 18,5–25 s.

“Se a imagem deixa de combinar com a câmera usada na calibração, suspendemos
o minimapa para não mostrar posições falsas. Para posicionar uma pessoa,
usamos os tornozelos quando confiáveis; caso contrário, a base da caixa que
envolve a pessoa. Também reduzimos tremidas, sem inventar jogadores ausentes.”

**3–5 min — acompanhar a mesma pessoa**

Mostre o comparativo principal.

“Mantive o detector. Melhorei a associação entre suas detecções: além de
posição e movimento, comparo a aparência da pessoa e a equipe. Guardo algumas
aparências confiáveis para tentar reconhecer alguém que ficou escondido.
Os atletas vistos recentemente têm prioridade sobre os que estavam sumidos.
Isso ajuda, mas pessoas parecidas ainda podem trocar de identidade.”

“Nas 72 observações anotadas, os acertos consistentes passaram de 57 para 64.
Não melhorou tudo: as trocas de ID passaram de 4 para 5.”

**5–6 min — checagem em outro intervalo**

Mostre o segundo trecho.

“Congelei os parâmetros e testei outro intervalo do mesmo jogo. Os acertos
passaram de 20/25 para 21/25, com o mesmo número de trocas. É um sinal pequeno
de melhora fora do primeiro trecho, não uma prova de generalização.”

**6–7 min — entrega e próximos passos**

“Deixei código, referências anotadas, testes e relatórios na branch da dupla.
São recursos experimentais, sem substituir o pipeline principal. O próximo
passo é validar mais jogos e oclusões, tratar substituições sem limitar o
elenco e integrar só os componentes que passarem nessa validação.”

## Perguntas prováveis

- **Resolvido 100%?** Não. Houve ganho medido, mas IDs ainda trocam e há falhas.
- **Foi só usar um detector maior?** Não: mantivemos o detector; acrescentamos
  um modelo pequeno que compara a aparência das pessoas entre imagens.
- **Sua homografia é melhor que a do Marco?** Não como conclusão geral.
  Mantivemos a dele no outdoor; indoor usava câmeras/jogos diferentes.
- **Funciona em qualquer quadra?** Não. A inicialização automática atual depende
  da área amarela visível; outros cenários podem exigir calibração manual.
- **Quem escolhe os jogadores?** Nos primeiros indoor/outdoor, houve seleção
  manual inicial. No Paulista, não clicamos os atletas, mas usamos regras de
  equipe e limites de elenco específicos daquele trecho.
- **Os números são precisão em metros?** Não. São erros em pixels e amostras
  manuais de identidade, sem medição física independente da quadra.

## Se só houver 3 minutos

Explique objetivo/divisão da dupla (30 s), mostre 30 s do vídeo principal,
informe 57/72 → 64/72 e a limitação das trocas (45 s), cite a calibração
automática e a suspensão em mudança de câmera (45 s), encerre com documentação
e próximos passos (30 s). Não tente mostrar todos os experimentos.
