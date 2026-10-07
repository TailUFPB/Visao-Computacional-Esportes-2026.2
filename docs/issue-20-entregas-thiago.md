# Entrega de Thiago — issue #20

Esta entrega acrescenta validação e experimentos à base da dupla. Não substitui
o pipeline de produção em `src/` e não encerra a issue como resolvida 100%.

## De quem é cada parte

- **Marco:** refinamento das calibrações LPB/drone, melhorias no tuner original,
  avaliador de métricas e guia de calibração. Commit original `f6b3040`, incorporado
  nesta branch como `06dd691`.
- **Thiago, já entregue em `b089b96`:** tuner original, teste de homografia fixa
  em vídeo e documentação da validação manual.
- **Thiago, nesta entrega:** avaliação com referências distintas dos pontos de
  ajuste; experimento de calibração automática no Paulista; controle de mudança
  de câmera; uso dos pés e suavização no minimapa; associação de jogadores por
  aparência, movimento e equipe; testes, referências anotadas e relatórios.

## O que foi comprovado — e o que não foi

No Paulista, o erro médio de alinhamento caiu de **6,55 para 4,40 pixels** em
15 referências de arco de um frame posterior. O pior erro aumentou de 13,93
para 15,15 pixels. São marcações manuais, não precisão real em centímetros.

Na amostra principal de identidades, os acertos consistentes subiram de
**57/72 para 64/72**. Contudo, as trocas de ID aumentaram de **4 para 5**.
No segundo trecho, com os mesmos parâmetros, os acertos passaram de **20/25
para 21/25**, com 3 trocas nas duas versões. Melhora parcial, não solução definitiva.

O outdoor manteve a calibração do Marco: o novo candidato ficou pior na
checagem independente. No indoor, ajustamos para o jogo 11; a calibração dele
era do jogo 12. Essa comparação não prova que um método generaliza melhor.

## Onde ler e mostrar

- [Roteiro de apresentação](issue-20-roteiro-apresentacao.md).
- [Mensagem para Marco](issue-20-mensagem-marco.md).
- [Indoor e outdoor](issue-20-melhorias-validacao.md).
- [Paulista: geometria e câmera](issue-20-paulista-resultados.md).
- [Identidades: resultados, limites e reprodução](issue-20-acompanhamento-jogadores-v2.md).
- [Experimento e comandos](../experiments/homography_improvement/README.md).

Os scripts e referências são versionados. Vídeos, caches e pesos continuam
locais em `outputs/`, `videos/` e `models/`; não acompanham o commit. Reproduzir
a inferência exige esses insumos e o ambiente descrito nos relatórios.
As buscas de candidatos rejeitados e o experimento Roboflow não fazem parte
da feature entregue. O protocolo de setembro é histórico, não o status atual.
