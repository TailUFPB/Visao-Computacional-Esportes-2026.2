# Mensagem para enviar ao Marco

Marco, avancei na issue #20 usando a nossa base. Mantive sua calibração outdoor,
porque o novo ajuste ficou pior no teste independente. Acrescentei avaliação
com referências separadas dos pontos de ajuste e testei o Paulista 3x3: fiz
calibração automática pela área amarela e linhas da quadra, tratamento de
mudança de câmera e melhorias no acompanhamento dos jogadores e na projeção
dos pés. O alinhamento médio passou de 6,55 para 4,40 pixels, e as identidades
corretas de 57/72 para 64/72; no segundo trecho, 20/25 para 21/25. Ainda há
trocas de ID e limitações em oclusões/substituições, então não considero
resolvido 100%. Organizei os scripts, testes e relatórios na nossa branch;
os novos recursos estão isolados em `experiments/homography_improvement`,
sem substituir o `src/`. O resumo está em `docs/issue-20-entregas-thiago.md`.
