# Validação do Pipeline com Vídeo Outdoor — Dupla 2

**Dupla:** Thiago Lorhan & Marco Filho  
**Issue:** [#17 — [Teste pipeline] Rodar com vídeo outdoor novo](https://github.com/TailUFPB/Visao-Computacional-Esportes-2026.2/issues/17)  
**Branch:** `feature/validacao-pipeline/thiago-marco`  
**Vídeo Utilizado:** `videos/IMG_0107.MOV` (dataset Nagoya University — pasta `Outdoor/top` do Google Drive)  

---

## 1. Contexto do Teste

Nesta issue, executamos o smoke-test do pipeline de visão computacional em um vídeo gravado em ambiente externo (outdoor) de alta qualidade (resolução nativa 4K a 29.98 fps). O objetivo foi verificar a robustez dos componentes do pipeline (detector de jogadores RF-DETR, tracker ByteTrack, detector de quadra YOLO e módulo de homografia/estatísticas) sob iluminação natural e comparar o comportamento com os testes indoor anteriores da Liga Paraíba (LPB — Jogos 12 e 15 da issue #6).

---

## 2. Execução do Teste

### Comando Executado
```bash
env PYTHONPATH=.:src uv run python scripts/test_stats.py \
  --video "videos/IMG_0107.MOV" \
  --detector-weights "models/detector/rfdetr-m-basketball.pth" \
  --court-weights "models/court_keypoint/yolo26l-court-v1a-teste.pt" \
  --template "assets/dst_homo_3x3_outdoor.json" \
  --max-frames 300 \
  --no-display \
  --output-csv "outputs/stats/outdoor_img0107_stats_summary.csv" \
  --output-video "outputs/outdoor_img0107_preview.mp4"
```

---

## 3. Resultados Quantitativos

- **Frames Processados:** 300 de 11.921 frames (~10 segundos de vídeo a 29.98 fps)
- **Tempo Total de Processamento:** 80.69s (média de 3.7 fps em resolução 4K)
- **Detecções de Jogadores (RF-DETR):** 4.148 detecções (média de 13 a 16 por frame)
- **Keypoints da Quadra Detectados:** 0 nos diagnósticos registrados
- **Homografia Automática `OK`:** 0 frames (0,0%)
- **Homografia Automática `NONE`:** 300 frames (100,0%)
- **Jogadores Registrados nas Estatísticas:** 0 (devido à ausência de matriz de homografia dinâmica no loop)
- **Código de Saída:** 0 (execução bem-sucedida sem quebra de script)
- **Vídeo Anotado Gerado:** `outputs/outdoor_img0107_preview.mp4` (76.7 MB)

---

## 4. O que Funcionou vs. O que Quebrou

###  O que Funcionou Muito Bem
1. **Detecção de Jogadores (RF-DETR):**
   - Excelente precisão com scores de confiança entre 0.85 e 0.95.
   - A resolução 4K e a iluminação solar direta evitaram borrões de movimento e ruído de compressão presentes nos vídeos da LPB.
   - Bounding boxes perfeitamente ajustadas aos atletas em movimento e pessoas no banco.
2. **Tracker (ByteTrack):**
   - Inicializou e manteve IDs consistentes ao longo dos frames sem perda súbita de trilhas.
3. **Pipeline Runner & Vídeo Anotado:**
   - O loop de inferência e renderização gerou o vídeo anotado com taxa estável de 3.7 fps.

### ⚠️ O que Quebrou / Limitou o Pipeline
1. **Detector de Keypoints da Quadra (`yolo26l-court-v1a-teste.pt`):**
   - Não encontrou nenhum keypoint (0 detecções em todos os 300 frames).
   - **Causa Raiz:** O modelo YOLO de keypoints foi treinado em transmissões televisivas convencionais de basquete 5x5 em quadras de madeira de ginásios fechados. Ele não generalizou para a quadra modular plástica azul em perspectiva semi-aérea do dataset outdoor de 3x3.
2. **Homografia Dinâmica e Registro Estatístico:**
   - Como o detector de keypoints falhou, o `HomographyStep` não teve os pares necessários para estimar $H$ dinamicamente a cada frame.
   - Como consequência em cascata, o `StatsStep` não converteu as posições em pixels para metros no plano tático, não exportando métricas acumuladas de distância e mapa de calor.

---

## 5. Comparação Direta: Outdoor (Nagoya) vs. Indoor (LPB)

| Aspecto Avaliado | Indoor (LPB — Jogo 12) | Outdoor (`IMG_0107.MOV`) | Observações |
|:---|:---|:---|:---|
| **Resolução do Vídeo** | 640 x 360 | 3840 x 2160 (4K) | Ganho drástico em definição no outdoor |
| **Iluminação** | Artificial, com reflexos no piso | Natural, uniforme | Elimina ruídos de sensor |
| **Detecções de Jogador (300 f)** | 3.220 | **4.148** | RF-DETR detectou com maior confiança no outdoor |
| **Keypoints Automáticos YOLO** | 0 (0%) | 0 (0%) | Modelo 5x5 falha em ambos os cenários |
| **Homografia Estática (Calibração)** | Distorcida (~17.4 px erro) | **Excelente (~10.2 px erro)** | Linhas nítidas e quadra oficial no outdoor |
| **Piso da Quadra** | Poliesportivo (linhas sobrepostas) | Modular exclusivo 3x3 | Outdoor tem fidelidade geométrica FIBA |

---

## 6. Conclusões e Proposta Técnica para o Grupo

1. **Adoção de Homografia Estática para Câmeras Fixas:**
   - Em vídeos gravados com tripé fixo (como o `IMG_0107.MOV`), não é necessário nem eficiente rodar a detecção de keypoints da quadra a cada frame.
   - A matriz de homografia fixa obtida na calibração da Issue #14 (`assets/dst_homo_3x3_outdoor.json`) pode ser injetada estaticamente no início do pipeline. Isso destrava imediatamente o cálculo de mapas de calor, cálculo de distância e detecção de arremessos com custo computacional nulo para a quadra.
2. **Necessidade de Fine-Tuning do Detector de Quadra:**
   - Caso a equipe queira suporte a câmeras móveis/transmissões dinâmicas de 3x3, será imperativo coletar e anotar um conjunto de frames de meia quadra 3x3 para retreinar o detector YOLO de keypoints.
