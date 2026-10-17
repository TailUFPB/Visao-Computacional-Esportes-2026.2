# Anotações manuais (issue #21)

Caixas de jogadores e árbitros anotadas no CVAT, em formato "CVAT for images
1.1", usadas nas métricas do [relatório](../README.md). O cabeçalho `<meta>`
do CVAT foi removido porque traz o usuário e o e-mail de quem exportou.

| Arquivo | Vídeo limpo | Frames | Jogadores / árbitros | `--dump-every` |
|---|---|---|---|---|
| `lpb-jogo8.xml` | `Jogo8_IFPB_vs_BSL.mp4` (LPB) | 61 | 359 / 62 | 220 |
| `paulista-etapa2.xml` | `Paulista_E2_DRIBLE_CERTO_IFC_vs_UNIMED_COHAB.mp4` | 60 | 350 / 60 | 270 |
| `paulista-final.xml` | `Paulista_Final_Jogo_00h25_BRANCO_vs_AZUL.mp4` | 61 | 358 / 116 | 235 |

Rótulos: `jogador_claro`, `jogador_escuro` e `arbitro`. Os critérios estão no
relatório e no [guia](../../../../guias/video-externo.md).

As imagens não são versionadas. Cada `frame_NNNNNN.jpg` é o frame `NNNNNN` do
vídeo limpo, e o conjunto é regenerado rodando o pipeline com o
`--dump-every` da tabela. Para refazer as métricas de uma partida:

```bash
uv run python main_3x3.py --video videos/paulista/limpas/Paulista_E2_DRIBLE_CERTO_IFC_vs_UNIMED_COHAB.mp4 \
  --calibration assets/calibration/Paulista_E2_DRIBLE_CERTO_IFC_vs_UNIMED_COHAB.json --dump-every 270
uv run python scripts/evaluate_against_cvat.py \
  --eval-dir outputs/Paulista_E2_DRIBLE_CERTO_IFC_vs_UNIMED_COHAB/eval \
  --annotations docs/outras-ligas-dupla3/anotacoes/paulista-etapa2.xml
```

O Jogo8 usa `assets/calibration/Jogo8_IFPB_vs_BSL_dupla3.json` e a Final usa
`--color-groups 3`.
