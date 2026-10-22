# Guia de Calibração, Avaliação de Homografia e Ferramentas de Auxílio — Task 2

> Todos os comandos deste documento rodam de dentro de `backend/ai/` (`cd backend/ai`). Os
> modelos de quadra `assets/court_3x3_*.json` agora ficam na biblioteca
> [`libs/homography`](../../libs/homography/README.md); os caminhos antigos continuam aceitos.

**Repositório:** `TailUFPB/Visao-Computacional-Esportes-2026.2`  
**Issue:** [#20 — Task 2: Melhorar a homografia (LPB + drones) e criar ferramenta de auxílio](https://github.com/TailUFPB/Visao-Computacional-Esportes-2026.2/issues/20)  
**Autores:** Thiago Lorhan & Marco Filho  
**Branch:** `feature/validacao-pipeline/thiago-marco`  

> **Atenção (16/10/2026): os números em metros deste guia não são válidos.**
> `Background_2.png` não está em escala, e o erro nos pontos do próprio ajuste
> não mede precisão. Para usar o tuner, veja
> [tuner-homografia.md](tuner-homografia.md). Os números novos estão em
> [issue-20-entregas-marco.md](../relatorios/dupla2-thiago-marco/issue-20/issue-20-entregas-marco.md).

---

## 1. Visão Geral e Objetivos

Esta documentação consolida as entregas da **Task 2 (Issue #20)**, cujo objetivo foi:
1. Tornar a calibração de homografia mais precisa e menos manual para vídeos de câmera estática, tanto em ginásio coberto (**LPB Indoor**) quanto em tomadas aéreas (**Drone Outdoor**).
2. Investigar a distorção óptica da lente na gravação indoor (`cv2.undistort`) e mensurar o ganho real no erro de reprojeção.
3. Entregar um ecossistema de ferramentas de auxílio (calibração interativa com lupa/snap e avaliação quantitativa em metros reais).
4. Fornecer um guia passo a passo replicável para que as próximas rotações calibrem novos vídeos rapidamente.

---

## 2. Resultados Quantitativos (Critério de Pronto)

As matrizes foram avaliadas pelo script [`scripts/eval_homography_metrics.py`](../../backend/ai/scripts/eval_homography_metrics.py) com dimensões oficiais FIBA 3x3 ($15{,}0\text{ m} \times 11{,}0\text{ m}$) sobre o template de meia quadra `assets/Background_2.png` ($640 \times 366\text{ px}$).

### Tabela Comparativa de Erro de Reprojeção

| Cenário | Calibração Anterior (Atual) | Calibração Refinada | Com Correção de Lente (`undistort`) | Redução de Erro / Ganho | Status Final |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **LPB Indoor** (`frame_lpb_jogo12.png`) | 42,3 cm *(5/8 inliers)* | **1,1 cm** *(8/8 inliers)* | N/A (câmera convencional) | **-97,4% de erro** | ✅ **EXCELENTE** |
| **Drone Outdoor** (`frame_outdoor_img0107.png`) | 625,8 m *(ponto #1 outlier)* | **29,2 cm** *(quinas: 7–10 cm)* | **29,2 cm** (variação < 1 mm) | **Matriz estabilizada** | ⚠️ **ACEITÁVEL** |

---

## 3. Investigação da Distorção de Lente

A descrição da issue levantou a hipótese de que lentes curvam linhas retas e degradam a homografia planar.

### Teste Realizado:
- Extração de 2.610 segmentos de retas nas demarcações da quadra via detector Canny + HoughLinesP no frame 4K nativo (`3840 x 2160`).
- Aplicação de `cv2.undistortPoints` variando coeficientes radiais de distorção $k_1 \in [-0{,}03; +0{,}01]$ com matriz de câmera centrada $K$.
- Mensuração do erro de reprojeção médio em metros reais:
  - $k_1 = 0{,}00$ (sem undistort): **23,8 cm** (10,20 px)
  - $k_1 = -0{,}01$ (correção de barril leve): **24,0 cm** (10,25 px)
  - $k_1 = +0{,}01$ (correção de almofada leve): **23,8 cm** (10,16 px)

### Conclusão Técnica:
A lente utilizada no dataset (`IMG_0107.MOV`) já incorpora perfil óptico retilíneo com retificação interna via hardware/ISP. As linhas da quadra no frame bruto são retas e a curvatura é nula. A aplicação de distorção radial adicional não traz ganhos mensuráveis (< 1 mm). **Decisão:** utilizar homografia planar pura direta, garantindo menor custo computacional e máxima velocidade no pipeline.

---

## 4. Metodologia de Cálculo de Precisão (Métricas em Metros)

Diferente de métricas abstratas em pixels de tela, a avaliação utiliza a escala espacial métrica real da quadra oficial FIBA 3x3:

```text
[Ponto Câmera (x, y)] ──(H)──> [Ponto Projetado (X/Z, Y/Z)] ──(vs Target)──> [Delta px] ──(Escala FIBA)──> [Erro em Metros]
```

1. **Projeção Homográfica:**  
   O ponto da câmera $\mathbf{x} = [x_{cam}, y_{cam}, 1]^T$ é multiplicado pela matriz $H$:
   $$[X, Y, Z]^T = H \cdot \mathbf{x} \implies x'_{proj} = \frac{X}{Z}, \quad y'_{proj} = \frac{Y}{Z}$$

2. **Diferença Euclidiana por Eixo:**
   $$\Delta x = x'_{proj} - x_{target}, \quad \Delta y = y'_{proj} - y_{target}$$

3. **Escala Espacial Anamórfica FIBA 3x3:**
   - Template `Background_2.png`: $640 \times 366\text{ px}$.
   - Quadra oficial: $15{,}0\text{ m}$ (largura / eixo X) $\times 11{,}0\text{ m}$ (comprimento / eixo Y).
   - $s_x = \frac{15{,}0\text{ m}}{640\text{ px}} \approx 0{,}02344\text{ m/px}$ ($2{,}34\text{ cm/px}$)
   - $s_y = \frac{11{,}0\text{ m}}{366\text{ px}} \approx 0{,}03005\text{ m/px}$ ($3{,}01\text{ cm/px}$)

4. **Erro Métrico por Ponto ($e_m$):**
   $$e_m = \sqrt{(\Delta x \cdot s_x)^2 + (\Delta y \cdot s_y)^2}$$

5. **Semáforo de Decisão:**
   - **Verde (< 20 cm) — EXCELENTE:** Homografia de alta fidelidade. Adequada para identificação de arremessos (dentro/fora do arco de 2 pontos) e infrações na linha.
   - **Amarelo (20 cm a 40 cm) — ACEITÁVEL:** Adequada para tracking contínuo de jogadores, mapas de calor e distâncias percorridas.
   - **Vermelho (> 40 cm) — REVISAR:** Matriz com distorção geométrica excessiva; requer ajuste de correspondências no Tuner.

---

## 5. Ferramentas Entregues

### 5.1. Tuner Interativo (`scripts/homography_tuner.py`)
Ferramenta visual desenvolvida em OpenCV para calibração e ajuste fino.
- **Iniciação no Modo Pontos:** Permite editar diretamente os pares de correspondência sem travar a grade.
- **Lupa de Precisão 3x:** Acionada ao posicionar o mouse próximo a um ponto da câmera, permitindo enquadramento milimétrico dos vértices.
- **Snap Magnético (`K`):** Detecta linhas brancas da quadra por Canny/Hough e puxa automaticamente o ponto para o centro da linha.
- **Alternância de Modos de Visualização:**
  - Tecla `O`: Liga/desliga o **Overlay** (linhas oficiais da quadra projetadas sobre o vídeo).
  - Tecla `W`: Alterna para **Warp** (imagem da câmera retificada vista de cima sobre o minimapa).
  - Teclas `[` e `]`: Ajustam a opacidade do overlay.
- **Compatibilidade de Schemas:** Aceita arquivos com `pontos_original`/`pontos_target` ou `src_homo`/`dst_homo` (`metadata.target_template`).

### 5.2. Avaliador Quantitativo e Visual (`scripts/eval_homography_metrics.py`)
- Emite relatório com semáforo, lista de inliers e identificação do pior ponto.
- Flag `--show`: Abre janela gráfica dividida mostrando a projeção na câmera (overlay amarelo) e no minimapa com vetores de erro.
- Flag `--output-image`: Salva a imagem comparativa em disco (`.png`).
- Flag `--output-json`: Exporta métricas estruturadas para relatórios e pipelines CI/CD.

### 5.3. Validador de Vídeo em Tempo Real (`scripts/test_manual_homography_video.py`)
- Executa a detecção RF-DETR e tracking ByteTrack aplicando a homografia fixa frame a frame.
- Flag `--layout stacked`: Exibe o vídeo do jogo no topo e o minimapa 2D na parte inferior, eliminando sobreposições sobre o campo.
- Flag `--show`: Renderização em tempo real na tela com controle por teclado (`ESC`/`Q`).

---

## 6. Guia Passo a Passo: Calibrando um Vídeo Novo

Para calibrar qualquer nova câmera estática nas próximas rodadas, siga este procedimento:

### Passo 1: Extrair um frame representativo do vídeo
Escolha um frame onde as linhas da quadra estejam visíveis e sem muitos jogadores ocluindo as quinas:
```bash
uv run python -c "
import cv2
cap = cv2.VideoCapture('videos/SEU_VIDEO_NOVO.mp4')
ret, frame = cap.read()
if ret:
    cv2.imwrite('assets/frame_seu_video.png', frame)
    print('Frame extraído com sucesso!')
cap.release()
"
```

### Passo 2: Ajustar ou criar os pontos no Tuner
Inicie o Tuner passando o frame e o template de meia quadra:
```bash
uv run python scripts/homography_tuner.py \
  --image assets/frame_seu_video.png \
  --background assets/Background_2.png \
  --points-json assets/homografia_outdoor_refinada.json \
  --output-json assets/homografia_seu_video.json
```
1. Arraste os pontos da câmera para os 8 marcos anatômicos correspondentes:
   - Pontos 1 e 2: Quinas da linha de meio de quadra.
   - Pontos 3 e 4: Vértices da linha de fundo.
   - Pontos 5 e 6: Vértices do arco de 2 pontos (linha de 3).
   - Pontos 7 e 8: Cantos da linha de lance livre no garrafão.
2. Utilize o atalho `K` em cima de cada ponto para aplicar o snap na linha branca.
3. Pressione `O` para validar se as linhas amarelas coincidem perfeitamente com o chão.
4. Pressione `S` para salvar.

### Passo 3: Validar as métricas em metros
Execute a avaliação e verifique o semáforo:
```bash
uv run python scripts/eval_homography_metrics.py \
  --points-json assets/homografia_seu_video.json \
  --background assets/Background_2.png \
  --show
```
- Se o veredicto for **EXCELENTE** ou **ACEITÁVEL**, a calibração está pronta.
- Se for **REVISAR**, identifique o ID do pior ponto indicado no terminal e reajuste-o no Tuner.

### Passo 4: Validar no vídeo completo
Rode o vídeo com tracking projetado no minimapa empilhado:
```bash
uv run python scripts/test_manual_homography_video.py \
  --video videos/SEU_VIDEO_NOVO.mp4 \
  --points-json assets/homografia_seu_video.json \
  --background assets/Background_2.png \
  --output-video outputs/validacao_seu_video.mp4 \
  --layout stacked \
  --max-frames 300 \
  --show
```

---

## 7. Arquivos e Artefatos Entregues

| Arquivo | Descrição |
| :--- | :--- |
| `scripts/homography_tuner.py` | Ferramenta interativa de calibração e refinamento visual. |
| `scripts/eval_homography_metrics.py` | Script de cálculo de reprojeção em metros reais e semáforo. |
| `scripts/test_manual_homography_video.py` | Pipeline de teste em vídeo com layout empilhado (`stacked`). |
| `assets/homografia_lpb_refinada.json` | Calibração refinada da LPB (erro de 1,1 cm). |
| `assets/homografia_outdoor_refinada.json` | Calibração refinada do Drone (erro de 29,2 cm / quinas < 10 cm). |
| `assets/frame_lpb_jogo12.png` | Frame de referência para benchmark LPB. |
| `assets/frame_outdoor_img0107.png` | Frame de referência para benchmark Drone (4K). |
| `outputs/eval_lpb_vis.png` | Imagem de validação da homografia refinada da LPB. |
| `outputs/eval_drone_vis.png` | Imagem de validação da homografia refinada do Drone. |
