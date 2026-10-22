## Task 4 — versão do Chaves

Branch `feature/integracao-paulista/chaves`: calibração da Sarah (solver do Carlos) + tracking v2 do Thiago, nas duas partidas do Paulista. Relatório completo em `docs/task4-chaves/README.md`.

### Resumo

| | Resultado |
|---|---|
| Calibração (cliques de conferência) | 3–4 px (5–7 cm) nas duas partidas |
| Time (rótulos CVAT) | 91% na E2 e 83% na Final, com a mesma configuração |
| **Identidade, três testes cegos (182 refs)** | **79% (144)**, contra 58% do tracking original; trocas de 31 para 17 |
| Piscada (ID some e volta em até 1 s) | de ~215 por trecho para 0; frames com os 6 IDs de 28% para 80% |

### Identidade em teste cego

As referências foram anotadas sobre os recortes das detecções e gravadas em commit antes de rodar o tracking. Cada combinação foi escolhida nos 6 trechos de desenvolvimento e congelada antes de rodar nos testes.

| | Teste 1 (58) | Teste 2 (69) | Teste 3, novo (55) | Total (182) |
|---|---|---|---|---|
| Tracking do Thiago com as regras de cor | 30 | 41 | 35 | 106 (58%) |
| **Rodada 4** | **45** | **57** | **42** | **144 (79%)** |

### O que entrou

- **Time:** árbitro pela cor; 2 grupos de cor no tronco das jogadoras, recortado pela pose (`TeamClassifierColor` do Carlos no modo híbrido). Time de baixa confiança não trava a associação.
- **Tracking:** pausa nas emendas do vídeo limpo (usando as emendas que a Sarah listou), com a pessoa religada pela aparência; Re-ID OSNet x1_0.
- **Segunda passada no trecho inteiro (`offline_refine.py`):** lacunas de até 1 s de um ID recebem a detecção que já estava no frame ou a posição interpolada, marcada como estimada; lacunas de até 3 s recebem só detecções próximas.
- **Vídeo no estilo de transmissão (`task4/render_broadcast.py`):** elipse no pé pela homografia, etiqueta com o ID na cor do time, linhas da quadra e mapa da quadra com rastro; posição estimada tracejada.

### Testado e descartado

- Segmentação no lugar da pose: melhor no CVAT, pior no tracking.
- Time como custo em vez de trava: dobra as trocas.
- Quota só de tracks ativos: sem efeito.
- Destroca e religação por aparência depois de cruzamentos: sem ganho.
- Re-ID ajustado por partida (rótulos automáticos): separa melhor as companheiras (AUC de 0,70 para 0,78), mas ainda não melhora a religação.
- EasyOCR pronto no número da camisa: leu certo 3 de 8.

### Código do Carlos

- **Adota:** solver e ferramenta de calibração, modelo FIBA 3x3, `TeamClassifierColor` (no modo híbrido).
- **Em parte:** `CourtFilterStep` (equivale ao limite do Thiago, que passou para a config).
- **Não adota agora:** `StaticHomographyStep` e `main_3x3.py`. Integrar o tracking v2 neles é o próximo passo, para o grupo ter um pipeline só.

### Próximos passos

- As trocas que sobram são entre companheiras com o mesmo uniforme logo depois de se cruzarem. Para resolvê-las: modelo de leitura do número da camisa, ou Re-ID treinado com mais dados.
- Segunda anotação independente das referências (pacote pronto em `docs/task4-chaves/anotacao-segundo-anotador.md`).
- Rodar a partida inteira e manter a identidade entre trechos.
- Levar tudo para o `main_3x3.py`.

47 testes passam.
