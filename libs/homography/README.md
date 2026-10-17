# court-homography

**Da imagem da câmera para metros na quadra.** Biblioteca Python pequena e
independente (só NumPy, OpenCV e SciPy) que transforma pixels de um vídeo
em coordenadas reais da quadra. Nasceu no SpotAI (basquete 3x3) e serve para
qualquer esporte jogado num plano com linhas conhecidas: futsal, vôlei,
handebol, tênis…

```
   frame do vídeo (pixels)                      quadra vista de cima (metros)
  ┌───────────────────────────┐                 ┌───────────────────┐
  │        ____________       │        H        │ ┌───┐       ●     │
  │   ●   /   ┌────┐   \      │  ───────────►   │ │   │   ●         │
  │      /    │    │ ●  \     │   (3 x 3)       │ └───┘         ●   │
  │     /_____└────┘_____\    │                 │      ‿‿‿‿         │
  └───────────────────────────┘                 └───────────────────┘
   pé do jogador (u, v)                          posição (x, y) em m
```

## O que é homografia (em 30 segundos)

O piso da quadra é um **plano**. Qualquer foto de um plano é ligada à vista
de cima desse mesmo plano por uma matriz 3x3, a **homografia H**. Com ela,
o ponto onde o pé do jogador toca o chão `(u, v)` vira `(x, y)` em metros:

```
[x·w, y·w, w]ᵀ = H · [u, v, 1]ᵀ
```

H tem 8 graus de liberdade, então bastam 4 pontos conhecidos. Na prática,
usamos mais informação (linhas e arcos) para ter precisão de centímetros.
Atenção: H só vale para pontos **no chão**. Por isso projetamos o pé (base da
caixa do jogador), nunca o centro da caixa.

## Instalação

```bash
# dentro deste repositório (já é dependência do backend/ai)
uv pip install -e libs/homography

# em outro projeto
uv add "court-homography @ git+https://github.com/TailUFPB/Visao-Computacional-Esportes-2026.2#subdirectory=libs/homography"
```

## Uso em 10 linhas

```python
import numpy as np
from court_homography import load_calibration, foot_points, pixels_to_meters

result, court = load_calibration("backend/ai/assets/calibration/IMG_0105_1080p.json")
print(f"erro RMS da calibração: {result.rms_m * 100:.1f} cm")

detections = [[620, 300, 680, 470, 0.92, 3]]          # [x1, y1, x2, y2, score, classe]
feet, _ = foot_points(detections)                      # base da caixa = ponto no chão
xy_m = pixels_to_meters(result.H, feet, court.px_per_m)
print(xy_m)                                            # [[x, y]] em metros
```

## Módulos

| Módulo | Para que serve | Principais nomes |
|---|---|---|
| `court_model` | Modelo métrico da quadra (keypoints, linhas, arcos) e minimapa | `HalfCourtModel` / `CourtModel`, `resolve_template` |
| `calibration` | **Método recomendado.** H a partir de cliques em pontos, *linhas* e *arcos* (funciona com cantos fora da imagem) | `CalibrationObservations`, `solve_homography`, `load_calibration` |
| `point_pairs` | H a partir de 4+ pares de pontos com RANSAC (formato `pontos_original`/`pontos_target`) | `load_point_pairs`, `compute_fixed_homography` |
| `projection` | Projetar pontos, pé do jogador, dentro/fora da quadra | `project_points`, `pixels_to_meters`, `foot_points`, `points_inside_region`, `court_region` |
| `refine` | Ajuste fino pelas linhas pintadas (ICP), sem cliques extras; recalibra outro jogo da mesma câmera | `refine_with_lines`, `line_residuals_cm` |
| `evaluate` | Erro em metros em pontos independentes (holdout) | `evaluate_holdout`, `HoldoutReport` |
| `camera_guard` | Detecta corte de câmera/replay: a H fixa só vale com a câmera no lugar | `CameraGuard` |

### Templates de quadra incluídos (`templates/`)

| Nome | Arquivo | Quadra |
|---|---|---|
| `"half"` | `court_3x3_half.json` | Meia quadra de 5x5, 15 × 14 m (vídeos da LPB) |
| `"fiba"` | `court_3x3_fiba.json` | Quadra oficial FIBA 3x3, 15 × 11 m |

Sistema de coordenadas: `x` ao longo da linha de fundo (0 = lateral esquerda
olhando para a cesta), `y` da linha de fundo para fora. Para outro esporte,
crie um JSON no mesmo formato (`width`, `length`, `keypoints`, `lines`,
`arcs`) e passe o caminho: `CourtModel("minha_quadra.json")`.

## Formato do JSON de calibração

Gerado pela ferramenta `backend/ai/scripts/calibrate_3x3_court.py`:

```json
{
  "court_template": "fiba",
  "points": [{"id": 6, "u": 812.0, "v": 455.5}],
  "lines":  [{"name": "linha de fundo", "pixels": [[100, 700], [900, 690]]}],
  "arcs":   [{"name": "arco de 2 pontos", "pixels": [[300, 520], [640, 470]]}]
}
```

- **ponto** = posição exata de um keypoint (vale 2 restrições);
- **linha** = clique em *qualquer lugar* sobre uma linha conhecida (1 restrição por clique, até 2 por linha);
- **arco** = clique sobre um arco; só entra no refinamento não linear.

São necessárias pelo menos 8 restrições (ex.: 4 pontos, ou 2 pontos + 2 linhas).

## Como funciona `solve_homography`

1. **DLT linear normalizado** (Hartley) com pontos e linhas → chute inicial.
2. **Mínimos quadrados não lineares** (`scipy.optimize.least_squares`) minimizando a
   distância em **metros** de cada ponto, linha e arco ao modelo.
3. Checagens: posto da matriz (marcações ambíguas), sinal de `w` (perspectiva
   invertida) e erro por elemento, para apontar o clique errado.

## Calibrando um jogo novo (passo a passo)

1. Extraia um frame sem jogadores (mediana do vídeo): `backend/ai/scripts/make_median_frame.py`.
2. Rode `uv run python scripts/calibrate_3x3_court.py --video videos/jogo.mp4 --court assets/court_3x3_fiba.json`
   (em `backend/ai`) e clique pontos, linhas e arcos — as linhas da quadra aparecem sobrepostas ao vivo.
3. (Opcional) refine pelas linhas pintadas: `refine_with_lines(H_m, frame, court)`.
4. Meça com pontos que você **não** usou: `evaluate_holdout(H_m, pixels, metros)`.
   Meta da equipe: mediana < 10 cm.

## O que a equipe testou (e por que este é o método canônico)

| Método | Origem | Resultado |
|---|---|---|
| Pontos + linhas + arcos, refinamento em metros (`calibration`) | Carlos — `feature/pipeline-3x3` | **Melhor no conjunto**: mediana 5,4 cm (Paulista E2) e 7,4 cm (Final) em pontos holdout, com o menor p90 |
| Pares de pontos + RANSAC (`point_pairs`) | João & Sarah — `validacao-pipeline/joao-sarah`; mesmo núcleo do tuner do Marco | 9,1 cm (E2) e 7,3 cm (Final), mas precisa de 4+ pontos visíveis e erra mais nas bordas |
| ICP pelas linhas pintadas (`refine`) | Pedro & João — `validacao-pipeline/pedro-joao` | Ótimo para recalibrar jogos da mesma câmera sem cliques |
| Tuner interativo com lupa e erro ao vivo | Thiago & Marco — `homography_tuner.py` | Ferramenta de marcação (fica em `backend/ai/scripts`) |
| Guarda de câmera ORB + avaliação holdout (`camera_guard`, `evaluate`) | Thiago & Marco — issue #20 | Evita estatística errada em replays |
| Benchmark comparando tudo | Chaves — `docs/relatorios/chaves/task4` | Base da escolha acima |

Relatórios completos em [`docs/relatorios/`](../../docs/relatorios/).

## Limitações

- H assume câmera **fixa** e lente sem distorção forte; para câmera móvel use
  a H por frame (`backend/ai/src/homography/homography_step.py`) ou o `CameraGuard`.
- Pontos fora do chão (cabeça, bola no ar) não podem ser projetados.
- Precisão cai longe dos pontos clicados — espalhe as marcações pela quadra.

## Testes

```bash
cd libs/homography
uv run pytest
```
