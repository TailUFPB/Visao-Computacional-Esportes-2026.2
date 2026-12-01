# Homografia automática 3x3

Acha a quadra na imagem sem cliques, mede a própria qualidade e se reajusta. É **opcional**
(`--auto-homography`). A calibração manual continua sendo o padrão, porque as metas ainda não foram
todas atingidas (ver "Resultados").

## Versão fixada: só câmera parada

Este é o único modo em uso por enquanto (`EngineConfig.fixed_camera = True`, sem opção na linha de comando).

| Situação | O que o sistema faz |
|---|---|
| câmera parada | procura, ajusta, trava e continua se testando |
| vibração até 8 px (imagem de 1280 px) | continua emitindo |
| deslocamento entre 8 e 20 px | segura a emissão até conferir de novo |
| deslocamento acima de 20 px | larga a homografia: "câmera em movimento: fora do modo de câmera parada" |
| câmera parou por 1 s | reconhece o plano antigo ou procura do zero |
| corte de cena | para; volta se reconhecer o plano |

Enquanto a câmera se move, o sistema nunca procura nem trava. Um trecho parado de uma transmissão com cortes
ainda pode travar: o limite é o movimento, não o tipo de vídeo.

### Regressão deste modo (vídeos já vistos, relógio simulado)

| Grupo | Resultado |
|---|---|
| 17 de 20 vídeos que travaram | 99% a 100% dos frames com H depois da primeira |
| BasqueteTV (operador mexe a câmera) / drone 6-1 | 93% / 95% depois da primeira |
| Copa Recife (corta para anúncio) | 61% depois da primeira |
| Câmera móvel: Macau, Copa do Mundo 2023 e 2026, Lugano, `cbb_q1`, CBB 3 | 0% |
| Catarinense 4 (câmera móvel) | 1%: trava num trecho parado e larga ao mover |
| Câmera parada que nunca travou: LPB com sol forte, Paulista Final (lente) | 0%, abstenção |
| Paulista E2, P95 / máx | 0,26 / 0,29 m |
| IMG_0105, P95 / máx | 0,45 / 0,45 m |
| Jogo8 completo, P95 / máx | **1,50 / 1,70 m** |

Primeira homografia no relógio simulado: 7,6 s em 12 dos 20 vídeos; de 9 a 23 s em sete; Guarabira, 64 s
(sem o modo fixo o mesmo trecho não travou). A busca é aleatória e varia entre execuções.
Conferência visual por amostra nos casos suspeitos: sem erro evidente. Precisão em metros fora dos três vídeos
com referência: **não medida**.

### Demonstração em tempo real

`scripts/demo_auto_homography.py gravar` lê o arquivo no ritmo do relógio, com o detector e o motor do projeto.
`desenhar` monta o vídeo com o que foi registrado, no instante em que aconteceu.

| Vídeo | 1ª homografia | Frames descartados | Conferência |
|---|---|---|---|
| Paulista E2 | 5,4 s | 0 de 960 | P95 0,29 / máx 0,33 m |
| IMG_0105 (1080p) | 8,0 s | 0 de 959 | P95 **0,501** / máx 0,52 m |
| LPB 3, jogo 4 | 7,0 s | 0 de 960 | não medida |
| BasqueteTV | 6,1 s | 1 de 900 | não medida |
| Copa do Mundo 2023 (câmera móvel) | 14,0 s, num trecho parado | 0 de 500 | não medida |

Na LPB 3 o aro previsto fica ~0,17 m acima do aro visto (estimado na imagem). Com a máquina ocupada e o detector sem pausa, os mesmos quatro primeiros levaram de 13 a 16 s.

## Como usar

```bash
# arquivo
python main_3x3.py --video videos/jogo.mp4 --auto-homography
# ao vivo: URL, índice da câmera ou arquivo em ritmo real
python main_3x3.py --video "https://www.youtube.com/watch?v=ID" --live --auto-homography
# a calibração manual como ponto de partida; o sistema confere antes de usar
python main_3x3.py --video videos/jogo.mp4 --calibration assets/calibration/jogo.json --auto-homography
```

Saídas extras em `outputs/<video>/`: `homografia_automatica.json` (estados, notas, trocas e latência),
`auto_calibration.json` (câmera e aro, só com câmera parada) e `tempo_real.json` (só com `--live`).

## Camadas

| Camada | Arquivo | O que faz |
|---|---|---|
| 1. Câmera | `auto/camera.py` | 7 números (zoom, posição, altura, 3 ângulos). Prevê também o aro a 3,05 m |
| 2. Quadra | `auto/court.py` | Marcas comuns a todo piso de basquete; sem linha e círculo centrais |
| 3. Evidência | `auto/evidence.py` | Máscara de linhas e nota com desconto para textura |
| 4. Observações | `auto/observations.py` | Pés e altura das pessoas; aro detectado; placar e logos ignorados |
| 5. Busca | `auto/search.py` | Acha a câmera do zero; compara a melhor com a segunda melhor |
| 6. Qualidade | `auto/quality.py` | Aceita ou recusa, com o motivo |
| 7. Movimento | `auto/motion.py` | Parada, pan/zoom, corte e volta a um plano conhecido |
| 8. Motor | `auto/engine.py` | Estados, trocas, suspeita, abstenção |
| 9. Pipeline | `src/homography/auto_homography_step.py` | Lê a última homografia válida; busca em outros processos |
| 10. Ao vivo | `src/core/live_source.py` | Descarta frames atrasados |
| 11. Painel | `src/homography/panel.py` | Linhas, estado, nota, aro e motivo da troca |

`auto/` fica em `libs/homography/src/court_homography/` (ADR 0004).

## Estados

| Estado | Emite metros? | Sai quando |
|---|---|---|
| PROCURANDO | não | uma candidata passa na qualidade |
| AJUSTANDO | não | confirma em 2 verificações e para de melhorar |
| TRAVADA | sim | a verificação falha ou há corte |
| SUSPEITA (oclusão) | sim, até 45 s | a evidência volta, ou o prazo acaba |
| SUSPEITA (corte, zoom) | não | reconhece o plano, ou volta a procurar |
| INDISPONÍVEL | não | uma busca posterior é aceita |

Regras que protegem as estatísticas:

- `segment` muda quando a posição no mapa pode saltar. `StatsStep` interrompe as trajetórias.
- Troca de H: a mesma rival vence em 3 verificações, com nota tão boa quanto a do travamento. Depois há
  uma espera que dobra a cada troca. Troca menor que 0,5 m é suavizada em 0,5 s.
- A cada 20 s uma busca do zero desafia a homografia em uso.
- Fora de `region_m` (área cercada por marcas confirmadas) a posição é extrapolação.

## Aceite

Precisa de tudo: 4 elementos com apoio (3 com aro), nota ≥ 0,62 (0,55 com aro), folga ≥ 0,06 sobre a
segunda melhor (0,03 com aro), pessoas com altura compatível e o jogo dentro da quadra achada. Um aro
visto com certeza e fora do lugar veta, a menos que as linhas tenham folga ≥ 0,25.

## Resultados

Commit avaliado: `06d5cf9`. Vídeos em `backend/ai/assets/homography_auto/manifesto.json`.

### Erro contra referências independentes

| Vídeo | Referência | Automática, P95 / máx | Manual, P95 / máx |
|---|---|---|---|
| Paulista E2 | cliques de conferência | 0,27 / 0,28 m | 0,14 / 0,31 m |
| IMG_0105 (Nagoya) | 4 pontos humanos do dataset | 0,38 / 0,39 m | 0,14 / 0,14 m |
| Jogo8, completo | cliques de conferência | **1,52 / 1,60 m** | 0,40 / 0,79 m |
| Jogo8, sem linha e círculo centrais | idem | 0,33 / 0,39 m | 0,42 / 0,79 m |

No automático, o número é o da pior câmera emitida no trecho. A diferença no Jogo8 é a linha central:
as outras marcas apontam para ~13 m da linha de fundo, e o modelo usa 14 m. **Sem medir o ginásio não
dá para dizer qual está certa.** Nos demais vídeos o erro em metros é **não medido** (sem referência).

### Cobertura, no relógio real

| Vídeo | Grupo | 1ª homografia | Frames com H | Conferência visual |
|---|---|---|---|---|
| LPB (5 trechos novos) | teste | 3,5–9,8 s | 86–95% | coerente |
| Paulista E2 | desenvolvimento | 7,0 s | 88% | medida |
| IMG_0105 / IMG_0110 | teste v1 | 6,8 / 7,5 s | 89% / 88% | medida / coerente |
| CBB quadra 2 | teste v1 | 9,2 s | 85% | coerente |
| Guarabira | teste final | 8,1 s | 88% | plausível, não medida |
| Drone 6-1 | teste v1 | 15,6 s | 61% | coerente |
| Copa Recife | teste final | 13,4 s | 46% (câmera corta para anúncio) | coerente |
| CBI Flamengo | teste final | 68,2 s | 2% | coerente |
| Capixaba 1 e 2, Virada, Paulista Final, SC sub-23, drone 1-1, LPB com sol forte, Cajazeiras | teste | nunca | 0% | abstenção |
| JUBs 2024 | teste final | nunca | 0% | correto: só anúncios |

Depois da primeira homografia, a cobertura com câmera parada foi de 100% (99% em Guarabira).

![Versão final em oito vídeos](images/homografia-automatica/resultado-final.jpg)

### Homografias erradas aceitas

![Primeira linha, à esquerda: a v1 travou na quadra vizinha; à direita, os pontos humanos da quadra do jogo](images/homografia-automatica/falha-v1-quadra-vizinha.jpg)

| Versão | Erros | O que mudou depois |
|---|---|---|
| v1, teste congelado | 2 de 8 trechos aceitos: no ginásio de Nagoya travou na quadra vizinha | o jogo tem de acontecer na quadra achada |
| v3, relógio real | CBB quadra 2: ~1 m perto da linha de fundo por 41 s; o desafio periódico corrigiu | aro visto com certeza tem de bater em 0,35 m |
| v4, relógio real | CBI: 0,84 m por 9 s; a troca corrigiu | nota mínima com aro subiu para 0,55 |
| final (`06d5cf9`) | nenhuma vista na conferência visual | — |

Os ajustes foram feitos depois de ver os vídeos de teste. Portanto o resultado "nenhuma" da versão final
**não é um teste independente**: é uma regressão. Um conjunto novo continua necessário.

### Teste independente

O código `06d5cf9` ficou congelado. Depois baixei 11 vídeos que eu nunca tinha usado e rodei uma vez, no
relógio real. A conferência é visual, porque não há referência em metros.

![Teste independente](images/homografia-automatica/teste-independente.jpg)

| Vídeo | Frames com H | Conferência visual |
|---|---|---|
| LPB, 5 min (B) | **97%** | coerente |
| LPB, 5 min (A) | **92%** (1ª H em 25 s) | coerente |
| CAMPEONATO 3X3 (BasqueteTV) | 88% | coerente |
| Copa Recife, quadra B | 80% | coerente |
| Copa do Mundo 2023 (câmera móvel e cortes) | 45% | coerente nos quadros vistos |
| World Tour Macau (câmera móvel e cortes) | 32% | **erro de ~1 m durante um pan rápido** |
| CBB 3 (câmera na mão) | 26% | coerente nos quadros vistos |
| Capixaba sub-23, CBI 2, JUBs 2019, Catarinense 3 | 0% | abstenção |

Vistos: 7 vídeos com homografia, 1 com erro. Por isso "zero H errada" **não foi atingida** em câmera
móvel. O `quick_fit` entrou depois disso: ele confere as linhas em todo frame com movimento. Em Macau o
escorregão diminuiu, mas não sumiu. Com ele a cobertura foi de 38% em Macau, 66% na Copa do Mundo e 67%
em `cbb_q1`. Esses três números são regressão, não teste independente.

### Segundo teste independente (código `9790375`)

Mudança: em movimento, só emite até 25 px de deslocamento desde a última verificação **aceita**, e um aro
fora do lugar já segura a emissão. Depois baixei 4 vídeos inéditos e rodei uma vez, no relógio real.

![Segundo teste independente: 8 amostras emitidas por vídeo](images/homografia-automatica/teste-final.jpg)

| Vídeo | Frames com H | Amostras emitidas sem erro visível |
|---|---|---|
| LPB, 3 min | 92% | 8 de 8 |
| Copa do Mundo 2026 (câmera móvel) | 30% | 8 de 8 |
| World Tour Macau, outro jogo (câmera móvel) | 4% | 8 de 8 |
| Catarinense (câmera móvel) | 2% | 8 de 8 (encaixe menos claro) |

São 32 amostras vistas, não todos os frames, e não há medida em metros. O preço da segurança é a cobertura
em câmera móvel: em `cbb_q1` caiu de 67% para 19%, e em Macau, de 38% para 17%. No pan sintético do
Paulista E2, o pior erro caiu de 0,86 para 0,50 m e a cobertura após o evento, de 92% para 67%.

### Keypoints que já existem (5x5, sem retreino)

Cinco modelos (`v1a`, `v4`, `v7`, `v8`, `v8a`), 12 frames de cada vídeo com referência, 180 frames no total.

| | Automática (câmera + linhas) | Keypoints atuais |
|---|---|---|
| H produzida | sim, nos 3 vídeos | 11 de 180 frames |
| H com P95 ≤ 0,5 m | nos 3 vídeos | 0 de 180 frames |
| Melhor P95 | 0,27 / 0,33 / 0,38 m | 6,58 m |

Na maioria dos frames o modelo não dá 4 pontos com confiança > 0,5. O nome de cada ponto foi deduzido por
mim do template `dst_homo.json`; isso só afeta os 11 frames com H. Escolhi a orientação mais favorável ao
modelo. Conclusão: sem retreino, keypoints não servem de início no 3x3.

### Comprimento da quadra da LPB, medido pela imagem

A câmera automática do Jogo8 (fundo mediano do jogo, 66° de campo) nunca usou a outra metade da quadra.
Procurei o comprimento L em que o aro do outro lado, a 3,05 m, cai no aro visto na imagem (172, 182):

| Câmera | L pelo aro distante | Sobra | Linha central medida |
|---|---|---|---|
| automática, fundo do jogo inteiro | **27,1 m** | 2 px | 13,0 m |
| automática, trecho ao vivo | 24,0 m (limite da busca) | 23 px | 12,4 m |
| manual (supõe 28 m) | 31,0 m (limite da busca) | 30 px | 14,05 m |

A manual não explica o aro distante com nenhum comprimento testado (24 a 31 m). A evidência é contra os
14 m. O aro distante foi marcado por mim na imagem, então isto é estimativa, e não substitui a trena. A
câmera do trecho ao vivo é pior que a do jogo inteiro fora da área de 11 m: não use metros além dela.

### Robustez (eventos sintéticos sobre 3 vídeos, posição verdadeira conhecida)

| Evento | Erro P95 da quadra, mediana / pior | Emissão durante o evento | Recuperação |
|---|---|---|---|
| corte de 5 s e volta | 0,01–0,27 m | 0 frames | 0,8 s |
| oclusão de 5 s | 0,00 / 0,00 m | mantém | — |
| tremor ±3 px | 0,04–0,35 / 0,37 m | mantém | — |
| pan de 140 px | 0,17–0,21 / **0,86 m** | 92–100% | — |
| zoom de 35% | 0,05–0,26 / 0,32 m | 95–100% | — |

O erro é em relação à câmera de antes do evento. Nenhum frame emitido passou de 1 m.

### Reajuste a partir de uma H deslocada (6 sorteios por cena)

| Deslocamento | 5 cenas: ≤ 0,5 m | Aceitas com erro > 0,5 m | Jogo8 completo: ≤ 0,5 m | Aceitas com erro > 0,5 m |
|---|---|---|---|---|
| 0,25 m | 30/30 | 0 | 0/6 | 5 |
| 0,5 m | 30/30 | 0 | 0/6 | 6 |
| 1 m | 28/30 | 0 | 0/6 | 4 |
| 2 m | 23/30 | 0 | 0/6 | 2 |

O Jogo8 usa a conferência completa, com a linha central discutida acima.

### Metas

| Meta | Situação |
|---|---|
| P95 ≤ 0,5 m e máx ≤ 1 m | atingida em 2 vídeos com referência; não atingida no Jogo8 completo |
| H utilizável em ≥ 90% dos frames com quadra | atingida nos 3 trechos longos da LPB (92%, 97% e 92%); **não atingida** no conjunto |
| zero H errada marcada válida | 1 de 7 vídeos com erro no 1º teste independente; nenhum visto em 32 amostras do 2º. **Não comprovada em metros** |
| recuperação ≤ 5 s | atingida para plano conhecido (0,8 s); plano novo leva 3–16 s |

### Tempo real (Apple M5)

![Pipeline ao vivo com o painel](images/homografia-automatica/pipeline-e-painel.jpg)

- `observe` por frame: mediana de 2 a 8 ms; a busca corre em outros processos (~3 s por rodada).
- Vídeo 4K (IMG_01xx.MOV): ~4 fps só de leitura e redução do frame; use 1080p ou menos ao vivo.
- Pipeline completo ao vivo: **1,1 fps**, latência mediana de 0,75 s, com outra medição correndo junto.
  O gargalo é detecção + segmentação + pose; a homografia custa 12 ms por frame.

## Limites conhecidos

- Lente com distorção forte (Paulista Final: a câmera sem distorção erra 23 px): abstém-se.
- Quadra pintada só em blocos de cor, linhas não claras, sol forte no piso: costuma abster-se.
- Várias quadras no mesmo piso: exige pessoas jogando na quadra achada; com pouca gente pode errar.
- Câmera na mão com pan rápido: acompanha, mas para de emitir em trechos.
- Replay de outro ângulo com quadra visível pode gerar homografia válida daquele plano. O sistema não
  sabe que é replay: **não medido**.
- Keypoints **retreinados** para 3x3: não comparados. Falta anotação humana. Os modelos atuais foram medidos (abaixo).

## Reproduzir

```bash
python scripts/bench_auto_homography.py --manifest assets/homography_auto/manifesto.json --split teste_final
python scripts/bench_auto_homography.py --video videos/jogo.mp4 --start 60 --seconds 60 --realtime
cd ../../libs/homography && python -m pytest tests/test_auto_homography.py
```
