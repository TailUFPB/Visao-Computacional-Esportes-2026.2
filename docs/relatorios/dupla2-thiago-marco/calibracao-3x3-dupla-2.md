# Calibração e Ajuste de Pontos da Quadra 3x3 — Dupla 2

**Dupla:** Thiago Lorhan & Marco Filho  
**Issue:** [#14 — [Calibração] Ajustar pontos da quadra 3x3](https://github.com/TailUFPB/Visao-Computacional-Esportes-2026.2/issues/14)  
**Branch:** `feature/validacao-pipeline/thiago-marco`  

---

## 1. Contexto e Objetivo

O pipeline herdado da rotação CV 2026.1 (basquete 5x5) utilizava um template de quadra inteira (`assets/Background.png` e `assets/dst_homo.json`). Para a modalidade de basquete 3x3 (meia quadra), esse template gerava incompatibilidades estruturais na determinação da matriz de homografia e cálculo de métricas espaciais (heatmaps, distâncias percorridas e localização de arremessos).

O objetivo desta etapa foi:
1. Mapear pontos de referência anatômicos no template de meia quadra (`assets/Background_2.png`).
2. Calibrar e gerar os arquivos de homografia para dois cenários reais:
   - **Vídeo LPB (Liga Paraíba):** `videos/Jogo12_OLIMPO_vs_MANÍACOS.mp4` (ginásio coberto, ângulo lateral de arquibancada).
   - **Vídeo Outdoor:** `videos/IMG_0107.MOV` (quadra aberta dedicada 3x3, ângulo frontal elevado, dataset Nagoya).
3. Validar visual e quantitativamente as transformações projetivas geradas.
4. Documentar a comparação entre os dois cenários, apontando divergências geométricas, distorções e melhorias recomendadas.

---

## 2. Metodologia e Mapeamento dos Pontos

Foi utilizada a ferramenta interativa de marcação `scripts/prepare_homography_points.py`, definindo 8 pontos-chave homólogos entre o frame original e o template de meia quadra (`assets/Background_2.png`, 640x366 px):

| Ponto (ID) | Descrição na Quadra Real | Posição no Template (`Background_2.png`) |
|:---:|:---|:---|
| **1** | Quina da linha de meio de quadra (lado esquerdo) | `(320.0, 13.0)` |
| **2** | Quina da linha de meio de quadra (lado direito) | `(321.0, 357.0)` |
| **3** | Vértice da linha de fundo / lateral (fundo esquerdo) | `(629.0, 11.0)` |
| **4** | Vértice da linha de fundo / lateral (fundo direito) | `(629.0, 355.0)` |
| **5** | Vértice do arco de 2 pontos (linha de 3 do 5x5, lado esquerdo) | `(459.0, 108.0)` |
| **6** | Vértice do arco de 2 pontos (linha de 3 do 5x5, lado direito) | `(465.0, 267.0)` |
| **7** | Canto do garrafão na linha de lance livre (lado esquerdo) | `(591.0, 162.0)` |
| **8** | Canto do garrafão na linha de lance livre (lado direito) | `(588.0, 211.0)` |

### Arquivos Gerados
- `assets/homografia_lpb.json` e `assets/dst_homo_3x3_lpb.json` (Cenário LPB).
- `assets/homografia_outdoor0107.json`, `assets/homografia_outdoor.json` e `assets/dst_homo_3x3_outdoor.json` (Cenário Outdoor).
- `assets/frame_lpb_jogo12.png` e `assets/frame_outdoor_img0107.png` (Frames de referência extraídos).

---

## 3. Resultados e Validação

### 3.1. Cenário 1: Vídeo LPB (Indoor — Jogo 12)

- **Condições:** Ginásio poliesportivo coberto, iluminação artificial irregular com reflexos no piso, câmera posicionada na arquibancada lateral com ângulo rasante/oblíquo.
- **Inliers RANSAC:** 5 / 8 pontos.
- **Erro Médio de Reprojeção:** ~17.4 px (máximo de 61.6 px).
- **Diagnóstico Visual:**
  - A projeção da imagem no template apresentou distorção acentuada nas extremidades longitudinais da quadra devido ao ângulo agudo de visualização.
  - A quadra do ginásio possui linhas poliesportivas sobrepostas (futsal e vôlei em azul/branco). O jogo de 3x3 foi disputado aproveitando a tabela lateral com demarcações parciais (fita branca para o arco de 2 pontos), o que introduziu inconsistências com as dimensões oficiais FIBA presentes no template digital.
  - **Conclusão LPB:** Resultado aceitável para estimativa aproximada de tracking, porém instável para mapeamento milimétrico de arremessos sem correções de distorção de lente e calibragem específica das dimensões do ginásio.

### 3.2. Cenário 2: Vídeo Outdoor (`IMG_0107.MOV`)

- **Condições:** Quadra modular externa dedicada de 3x3 (piso emborrachado azul/cinza, demarcações nítidas padrão FIBA 3x3), gravação 4K (3840x2160) com ângulo diagonal-frontal elevado em relação à tabela.
- **Inliers RANSAC:** 5 / 8 pontos (limiar 10px).
- **Erro Médio de Reprojeção (8 pontos):** ~10.2 px (pontos da quadra principal com erro < 5 px).
- **Diagnóstico Visual:**
  - O alinhamento das linhas da quadra projetadas (`imagens/val_court_overlay_outdoor.png`) sobre o frame original foi altamente satisfatório: as bordas laterais, o garrafão cinza, o semicírculo de lance livre e o arco de 2 pontos coincidiram com grande precisão.
  - O enquadramento frontal e a perspectiva aberta permitiram cobrir toda a área de jogo útil sem oclusões severas de borda.
  - **Conclusão Outdoor:** Homografia excelente e perfeitamente apta para suportar detecção de arremessos (dentro/fora do arco), mapas de calor de jogadores e cálculo de velocidade/distância.

---

## 4. Tabela Comparativa entre Cenários

| Critério | Vídeo LPB (Jogo 12) | Vídeo Outdoor (`IMG_0107.MOV`) |
|:---|:---|:---|
| **Tipo de Cenário** | Indoor / Ginásio Poliesportivo | Outdoor / Quadra Modular 3x3 |
| **Resolução do Frame** | 640 x 360 (upscaled) | 3840 x 2160 (4K Nativo) |
| **Posicionamento da Câmera** | Lateral / Arquibancada (oblíquo) | Frontal-Diagonal / Elevado |
| **Visibilidade das Linhas** | Média/Baixa (linhas sobrepostas) | Excelente (linhas brancas nítidas) |
| **Fidelidade às Dimensões FIBA** | Baixa (demarcação adaptada) | Alta (padrão oficial 3x3) |
| **Aderência ao Template 3x3** | Regular (distorção acentuada) | Muito Alta (alinhamento preciso) |
| **Erro Médio de Reprojeção** | 17.4 px | 10.2 px |
| **Impacto no Pipeline** | Risco de falsa detecção de arremesso | Pronto para geração de estatísticas |

---

## 5. Ajustes no Repositório

1. **`scripts/show_homography_points.py`:**
   - Atualizado para aceitar o caminho do arquivo JSON via linha de comando (`sys.argv[1]`).
   - Suporte transparente para ambos os formatos de dicionário (`dst_homo` e `pontos_target`).
   - Apontamento padrão atualizado para o template 3x3 (`dst_homo_3x3_outdoor.json`).
2. **Exportação Padronizada (`assets/dst_homo_3x3_*.json`):**
   - Criação dos arquivos com o schema padrão do pipeline, permitindo consumo direto pelas classes `HomographyStep` e `VideoProcessor`.
3. **Geração de Imagens de Validação:**
   - `imagens/val_warp_outdoor.png` e `imagens/val_warp_lpb.png`: Deformação direta sobre o template.
   - `imagens/val_court_overlay_outdoor.png` e `imagens/val_court_overlay_lpb.png`: Retroprojeção das linhas da quadra no frame de vídeo.

---

## 6. Recomendações e Próximos Passos

1. **Modelo de Keypoints 3x3:** O modelo YOLO de detecção de keypoints atual foi treinado no contexto 5x5 (quadra inteira). Recomenda-se retreinar o detector utilizando o dataset de frames anotados com o template `Background_2.png`.
2. **Filtro Temporal na Homografia:** No pipeline contínuo de vídeo, aplicar filtro de média móvel ou filtro de Kalman na matriz de homografia $H$ entre frames consecutivos para eliminar vibrações e pequenas oscilações.
3. **Calibração de Câmera (Intrínsecos):** Para transmissões em ginásios com ângulos rasantes como a LPB, modelar a distorção radial da lente antes de computar a homografia planar.
