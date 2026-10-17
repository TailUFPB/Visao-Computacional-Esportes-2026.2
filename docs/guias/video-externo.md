# Guia: trazer um vídeo externo para o pipeline 3x3

> Todos os comandos deste documento rodam de dentro de `backend/ai/` (`cd backend/ai`). Os
> modelos de quadra `assets/court_3x3_*.json` agora ficam na biblioteca
> [`libs/homography`](../../libs/homography/README.md); os caminhos antigos continuam aceitos.

Passo a passo para repetir, com outra liga, o que foi feito na issue #21 com
o Campeonato Paulista 3x3: download → corte → calibração → execução →
avaliação. O relatório dessa rodada está em
[`outras-ligas-dupla3/`](../relatorios/dupla3-joao-sarah/outras-ligas-dupla3/README.md).

O pipeline (`main_3x3.py`) assume **câmera parada** e **uma calibração por
vídeo**. Transmissões têm replay, close-up e troca de câmera, então quase todo
o trabalho de preparação é isolar os trechos de plano aberto fixo.

## 0. Antes de começar

- Ambiente: `uv sync` (ver README).
- Pesos em `models/`: `detector/rfdetr-m-basketball.pth`,
  `seg/yolo26m-seg.pt` e `pose/yolo11n-pose.pt`. Os dois primeiros estão no
  Drive do README. O de pose é o oficial do Ultralytics
  (`github.com/ultralytics/assets`, release `v8.3.0`).
- Vídeos, pesos e `outputs/` não são versionados.

## 1. Escolher a partida e baixar só o intervalo

Transmissões inteiras têm horas. Baixe só o intervalo da partida, já em 720p
(H.264), com corte exato nos tempos:

```bash
uvx yt-dlp@latest -f "136/bv*[height<=720][vcodec^=avc1]" \
  --download-sections "*01:20:05-01:36:50" --force-keyframes-at-cuts \
  -o "videos/liga/brutas/NOME_DA_PARTIDA.%(ext)s" "https://www.youtube.com/watch?v=ID"
```

- Use `uvx yt-dlp@latest`: o `yt-dlp` do sistema costuma estar velho demais
  para o YouTube.
- Registre vídeo, início, fim e nome em
  `Corte_videos/templates/partidas_<liga>.csv`.

## 2. Limpar: só plano aberto, com bola em jogo

1. Liste os trechos a remover em `cortes_internos_<liga>.csv` (colunas
   `video,inicio,fim,motivo`), com tempos relativos ao recorte da partida.
   - `sem_bola_em_jogo`: marcados à mão.
   - `fora_do_plano_aberto`: o `Corte_videos/detectar_plano_aberto.py` sugere
     esses trechos (replay, close-up, câmera secundária, gráfico).
2. Remova os trechos com o `remover_trechos.py` do repositório
   `carlimmsantos/visao-computacional-3x3` (pasta `Corte_videos/`):

   ```bash
   python remover_trechos.py --csv cortes_internos_<liga>.csv \
     --videos_dir videos/liga/brutas --output_dir videos/liga/limpas
   ```

3. Confira o resultado:
   - Rode o `detectar_plano_aberto.py` no vídeo limpo: não deve sobrar bloco
     fora do plano aberto.
   - Veja se a câmera fica parada do início ao fim. Se o enquadramento mudar
     no meio, é preciso uma calibração por trecho.

Anote quanto da partida sobrou. No Paulista foram 54% e 35%; partida com pouco
plano aberto rende pouco material.

O vídeo limpo é uma colagem de pedaços, e em cada emenda as pessoas
reaparecem em outro lugar. Gere a lista de emendas, para o pipeline reiniciar
o rastreamento nelas (passo 4):

```bash
python Corte_videos/listar_emendas.py --csv Corte_videos/templates/cortes_internos_<liga>.csv \
  --video videos/liga/limpas/PARTIDA.mp4
```

O resultado fica em `Corte_videos/emendas/PARTIDA.json`.

## 3. Calibrar a homografia

```bash
uv run python scripts/calibrate_3x3_court.py --video videos/liga/limpas/PARTIDA.mp4 \
  --court assets/court_3x3_fiba.json
```

- `--court`: `court_3x3_fiba.json` para quadra oficial 3x3 (15 x 11 m, sem
  círculo central); o padrão `court_3x3_half.json` é a meia quadra de 5x5.
- Para não sobrescrever uma calibração existente, use `--out`.

O que funcionou:

- **Marque linhas e arcos, não só pontos.** Selecione a linha ou o arco no
  minimapa e clique 2 a 4 vezes ao longo da pintura, bem espalhado. O arco de
  2 pontos e as bordas do garrafão são as melhores referências.
- **Clique na pintura do piso, nunca na projeção amarela.**
- **Evite pontos sem marco visual** (topo do arco, onde a reta vira arco).
- **Elemento em vermelho** é o que mais discorda dos outros: selecione e
  apague com `d`. Pode ser uma linha de outro esporte.
- **Cantos fora do quadro não são problema.**

Meta: barra verde, erro abaixo de 0,3 m e projeção em cima das linhas. Com
linhas e arcos, as três partidas da issue #21 ficaram entre 0,10 e 0,13 m.

## 4. Rodar o pipeline

Primeiro um trecho curto, para conferir times e minimapa:

```bash
uv run python main_3x3.py --video videos/liga/limpas/PARTIDA.mp4 \
  --calibration assets/calibration/PARTIDA.json \
  --team-names "Time claro,Time escuro" --start-frame 900 --max-frames 300
```

Abra `outputs/PARTIDA/stats/teams_check.png`. Cada linha deve ter um time só.

- **Árbitros misturados aos times, ou um grupo só de árbitros:** rode com
  `--color-groups 3`. As cores são agrupadas em três, os dois maiores grupos
  viram os times e o terceiro fica sem time. Junte `--referee-by-color` para
  quem fica sem time contar como árbitro (recall de árbitro de 30% para 79% na
  Final do Paulista e de 3% para 87% na LPB).
- **`--segments Corte_videos/emendas/PARTIDA.json`:** reinicia o rastreamento
  em cada emenda. Use sempre que o vídeo vier do `remover_trechos.py`: no
  Paulista, subiu o acerto de time de 80% para 85%.
- **`--filter-before-tracking`:** tira do rastreador quem está fora da área de
  jogo e as caixas duplicadas. Melhora a precisão e reduz os IDs em cerca de
  8%; opcional.
- **`--roster-limit`:** aplica por frame o limite de 3 jogadores por time e 2
  árbitros. Quem excede troca de time se o outro tiver vaga; senão, é removido.

Depois o vídeo inteiro, já exportando o material da avaliação:

```bash
uv run python main_3x3.py --video videos/liga/limpas/PARTIDA.mp4 \
  --calibration assets/calibration/PARTIDA.json \
  --segments Corte_videos/emendas/PARTIDA.json \
  --team-names "Time claro,Time escuro" --dump-every 250
```

- `--dump-every N` salva um frame a cada N, com as previsões, em
  `outputs/PARTIDA/eval/`. Escolha N para dar 50 a 100 frames
  (frames do vídeo ÷ 60).
- Numa RTX 4050, cerca de 9 fps: 8 minutos de vídeo levam uns 25 minutos.

## 5. Anotar no CVAT

A anotação é feita corrigindo as caixas do pipeline, não desenhando do zero.

Gerar o pacote:

```bash
uv run python scripts/export_cvat_preannotations.py --eval-dir outputs/PARTIDA/eval
```

Isso cria `outputs/PARTIDA/eval/cvat/` com `images.zip`, `annotations.xml` e
`labels.json`.

No `app.cvat.ai`:

1. **Tasks → + → Create a new task.** Dê um nome; **Project** fica em branco.
2. **Labels → Raw:** apague o `[]`, cole o conteúdo do `labels.json`, **Save**.
3. **Select files:** envie o `images.zip`. **Submit & Open.**
4. **Actions → Upload annotations**, formato **CVAT 1.1**, arquivo
   `annotations.xml`. (Dentro do job, o mesmo fica em **Menu → Upload
   annotations**.)
5. Abra o job e confira, na aba **Objects**, se as caixas apareceram.

Critérios de anotação:

- **Entra** quem está com os pés dentro das linhas: jogadores e arbitragem,
  inclusive árbitro em cima da linha acompanhando o lance.
- **Não entra** banco, torcida e quem está fora das linhas.
- **Caixa** no corpo visível. Pessoa tapada ou cortada pela borda: só a parte
  que aparece, se der para ver um quarto do corpo ou mais. Só um pé: não marca.
- **Substituição:** quem entra e quem sai são marcados, mesmo passando de 3
  por time.
- **Duas caixas na mesma pessoa:** apague uma.
- **Rótulos:** `jogador_claro`, `jogador_escuro`, `arbitro`.
  `jogador_sem_time` só para jogador cujo time não dá para ver; em pessoa
  inteira e visível, troque pelo rótulo certo.
- Não ajuste caixa que está boa o bastante.

Em cada frame: tem caixa sobrando? tem duplicata? falta alguém? o rótulo está
certo? A conta esperada é 3 claros, 3 escuros e 1 ou 2 árbitros.

Atalhos: `N` nova caixa, `Del` apaga, `F`/`D` próximo/anterior, `Ctrl+S` salva.
Dá para parar no meio: salve e volte depois pelo mesmo job.

Exportar: **Menu → Export job dataset**, formato **CVAT for images 1.1**, sem
imagens. O arquivo fica em **Requests → ⋮ → Download**. Salve o zip em
`outputs/PARTIDA/eval/cvat/`.

## 6. Calcular as métricas

```bash
uv run python scripts/evaluate_against_cvat.py --eval-dir outputs/PARTIDA/eval \
  --annotations outputs/PARTIDA/eval/cvat/EXPORTADO.zip
```

Sai recall, precisão e AP de jogador e de árbitro, o mAP das duas classes,
recall e precisão de "pessoa em quadra" (sem olhar a classe) e o acerto de
time. Para comparar outra configuração nos mesmos frames, rode o pipeline com
`--dump-dir outra_pasta` e passe `--predictions outra_pasta/predictions.jsonl`.

Como ler:

- **Recall de pessoa alto e recall de árbitro baixo:** o detector acha as
  pessoas, mas erra a classe. Tente `--color-groups 3`.
- **Acerto de time perto de 50%:** os times não estão sendo separados. Olhe o
  `teams_check.png`.
- **Precisão baixa com muitas caixas pequenas:** confira se a branch tem a
  correção dos ids de classe do detector (commit `4169873`).

Limites da medida: a anotação parte das caixas do próprio pipeline, o que
tende a favorecê-lo, e as previsões já passaram pelo corte de confiança e pelo
filtro de quadra, então o AP é calculado numa curva truncada.

## Problemas conhecidos do pipeline

Valem para a LPB e para vídeos externos, e não se resolvem na preparação:

- **Fragmentação de IDs:** centenas de IDs para 6 jogadores, mesmo com
  `--segments`: cada emenda gera IDs novos e o rastreador ainda perde trilhas
  dentro dos trechos. Estatísticas por jogador não são confiáveis.
- **Arremessos em excesso.**
- **Velocidade máxima:** o valor reportado é o teto de 9 m/s do cálculo.
- **Acerto de time entre 88% e 95%** com `--segments` e o `--vote-decay`
  padrão; o que sobra vem principalmente de árbitro lido como jogador.
