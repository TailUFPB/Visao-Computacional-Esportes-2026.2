# Calibração de homografia 3x3 — vídeo outdoor do Drive

**Data:** 19/09/2026
**Branch:** `feature/validacao-pipeline/pedro-joao`
**Vídeo:** `IMG_0106.MOV` (outdoor, quadra 3x3 montada, câmera fixa)

Este documento cobre **apenas o cenário do Drive (outdoor)**. A calibração do
vídeo da LPB está com outra pessoa; a seção final lista o que precisa ser
comparado quando as duas partes se juntarem.

## Objetivo

O pipeline herdado do CV_2026.1 usa um template de quadra inteira 5x5. Esta
tarefa era definir os pontos de referência de **meia quadra 3x3** e validar a
homografia projetando os jogadores na quadra tática.

## Resultado

Homografia calibrada e validada visualmente.

| métrica | valor |
|---|---|
| Pontos marcados | 9 |
| Inliers (RANSAC, 5 px) | **9/9** |
| Erro médio de reprojeção | 1,53 px = **5,1 cm** |
| Pior ponto | 2,82 px = **9,4 cm** |
| Determinante da parte afim | +1,41 (positivo, **sem flip**) |

Na validação visual, as linhas do template projetadas de volta no vídeo caem
sobre as linhas pintadas em toda a quadra — fundo, garrafão, arco de 3 e as duas
laterais — e os jogadores aparecem em posições coerentes na quadra tática.

## Arquivos

| arquivo | o que é |
|---|---|
| `scripts/make_3x3_template.py` | gera o template e o JSON de pontos a partir das medidas FIBA 3x3 |
| `assets/court_3x3_template.png` | template de meia quadra 3x3, vista de cima, 490x370 px, **30 px/m** |
| `assets/dst_homo_3x3.json` | 16 pontos de referência do template, no formato `dst_homo` |
| `assets/pontos_3x3_drive.json` | os 9 pares frame ↔ template marcados à mão |
| `scripts/validate_manual_homography.py` | aplica a homografia fixa e gera o vídeo de validação |
| `videos/IMG_0106_frame_5s.png` | frame usado na marcação (não versionado) |

O template é gerado por código, não desenhado à mão, então dá para regerar em
outra escala (`--pixels-per-meter`) sem refazer nada. As medidas usadas são as
oficiais: quadra 15x11 m, garrafão 4,90x5,80 m, arco de 6,75 m a partir da
cesta (que fica a 1,575 m do fundo) e trechos retos a 0,90 m das laterais.

## Como reproduzir

```powershell
$env:PYTHONPATH = "."

# 1. trecho curto e frame para marcação (o .MOV tem 1,35 GB e é HEVC)
ffmpeg -ss 00:01:00 -i ..\IMG_0106.MOV -t 20 -vf scale=1280:-2 -c:v libx264 -crf 20 -an videos\IMG_0106_trecho.mp4
ffmpeg -ss 5 -i videos\IMG_0106_trecho.mp4 -frames:v 1 videos\IMG_0106_frame_5s.png

# 2. template em escala
uv run python scripts/make_3x3_template.py

# 3. marcação manual dos pontos (salvar em assets/pontos_3x3_drive.json)
uv run python scripts/prepare_homography_points.py

# 4. conferência dos pontos
uv run python scripts/show_homography_points.py --image assets/court_3x3_template.png --points assets/dst_homo_3x3.json
uv run python scripts/show_homography_points.py --image videos/IMG_0106_frame_5s.png --points assets/pontos_3x3_drive.json --field pontos_original

# 5. validação no vídeo
uv run python scripts/validate_manual_homography.py --video videos/IMG_0106_trecho.mp4 --points assets/pontos_3x3_drive.json --court assets/court_3x3_template.png --max-frames 60
```

Pontos marcados, todos no plano do chão: os dois cantos do fundo, os dois pontos
onde a linha de 3 encontra o fundo, os dois cantos do garrafão no fundo, as duas
pontas da linha de lance livre e o topo do arco de 3.

## Problemas encontrados

**1. Nenhum template do repositório serve como meia quadra 3x3.** Já estava
registrado em `validacao-pipeline-pedro-joao.md` que a proporção não batia; medindo
o desenho, o problema é maior: o `Background_2.png` **não está em escala**. O
garrafão dele tem cerca de 3,2 m de largura e a linha de lance livre fica a 5,1 m
do fundo, contra 4,90 m e 5,80 m reais. É um desenho esquemático.

Consequência prática: com o `Background_2.png` recortado ao meio, marcando 14
pontos, o RANSAC ficou em **6/14 inliers**, com erros de 10 a 17 px nos pontos do
garrafão e do lance livre. Não era erro de clique — nenhum conjunto de pontos
fecha, porque o desenho é internamente inconsistente. Com o template em escala,
os mesmos tipos de ponto deram 9/9.

**2. Profundidade errada ao recortar a meia quadra 5x5.** Meia quadra 5x5 tem
14 m de profundidade; a quadra 3x3 tem 11 m. Ligar os cantos próximos da quadra
3x3 à linha central do template esticava tudo. Medindo pela homografia dos outros
pontos, a borda próxima caía a cerca de 11,6 m, não 14 m.

**3. Desenho em perspectiva não serve de template.** Foi testado um render 3D da
quadra vista de trás da cesta. A homografia até fecha (são duas vistas em
perspectiva do mesmo plano), mas a escala deixa de ser constante e as
estatísticas de distância, velocidade e mapa de calor ficam erradas. Deu 7/11
inliers. O template precisa ser vista de cima.

**4. Quadra levemente cortada no enquadramento.** Projetando os cantos da quadra
de volta no frame, o canto próximo à esquerda cai em x ≈ −23, ou seja, **23 px
fora da borda esquerda**. Os outros três cantos estão dentro. Na prática é pouco,
mas jogador nessa quina fica fora do frame.

**5. O detector pega quem está fora da quadra.** Banco e público atrás da linha
de fundo viram detecções e são projetados fora dos limites da quadra. A projeção
está correta — o que falta é filtrar por limites (0–15 m e 0–11 m) antes de
contabilizar estatística.

**6. `cv2.imread` falha com acento no caminho, no Windows.** O caminho deste
projeto contém "João". O `imread` devolve `None` sem erro, e o
`prepare_homography_points.py` só mostrava "Não foi possível carregar a imagem".
Corrigido nos dois scripts com leitura via `np.fromfile` + `cv2.imdecode`.

**7. `show_homography_points.py` tinha imagem e JSON fixos no código.** Apontava
para `dst_homo_2 bkp.json` e `Background_2.png`. Agora aceita `--image`,
`--points` e `--field`, e lê tanto o formato `dst_homo` quanto o que o
`prepare_homography_points.py` salva.

**Não houve flip nem pontos trocados** neste cenário. O determinante da parte
afim ficou positivo e os 9 pontos entraram como inliers.

## Limitações

**A calibração é uma homografia fixa e só vale porque a câmera não se mexe.**
Ela foi conferida num trecho de 20 s. Em transmissão com câmera móvel, ou se o
tripé for reposicionado entre partidas, é preciso recalibrar ou voltar ao
caminho do detector de keypoints.

**Esta calibração ainda não entra no pipeline.** O `HomographyStep` monta a
homografia a partir dos keypoints do modelo de quadra, pareando por `class_id`, e
esse modelo dá 0 keypoints no 3x3. Pontos marcados à mão não têm `class_id`, então
`test_stats.py` continua sem homografia. Para aproveitar, falta um caminho que
aceite homografia fixa. O `appy_homography_on_video.py` também não serve: exige
chave e modelos do Roboflow, e pareia pelos mesmos ids.

**A escala física do `StatsStep` continua fixa em 28 m.** Com este template ela é
conhecida — 30 px/m, quadra de 15x11 m —, mas ainda não está ligada.

## Pendente: comparação com o vídeo da LPB

Quando a calibração da LPB ficar pronta, comparar pelo menos:

- **Inliers e erro de reprojeção** nos dois cenários, em centímetros.
- **Resolução.** O vídeo do Drive é 1280x720; os da LPB são 640x360. Com linhas
  de 1 a 2 px, o erro de clique na LPB vale muito mais metros.
- **Quadra pintada sobre outra.** No ginásio da LPB a quadra 3x3 divide o piso
  com uma quadra 5x5 e outras marcações, o que torna ambíguo quais linhas são as
  da quadra em jogo. No vídeo do Drive a quadra é isolada, com linhas únicas.
- **Ângulo da câmera.** O vídeo da LPB é filmado bem mais de lado e mais baixo, o
  que comprime o fundo da quadra e piora a precisão longe da câmera.
- **Cobertura da quadra no enquadramento**, medida projetando os quatro cantos
  de volta no frame, como no item 4 acima.
