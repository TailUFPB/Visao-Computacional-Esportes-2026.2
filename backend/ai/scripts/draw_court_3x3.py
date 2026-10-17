"""Desenha o template da meia quadra FIBA 3x3 em escala e salva os pontos-chave.

O assets/half_court_3x3.png é uma meia quadra 5x5 fora de escala (garrafão com
3,6 m em vez de 4,9 m, ~13,4 m de profundidade em vez de 11 m), então nenhuma
homografia encaixa cantos da quadra e garrafão ao mesmo tempo. Este template usa
as medidas oficiais do 3x3: 15 m x 11 m, garrafão 4,9 x 5,8 m, linha de 3 com
raio 6,75 m e retas a 0,9 m das laterais. Linha de fundo à direita, 25 px/m.

Uso:
    uv run python scripts/draw_court_3x3.py assets/court_3x3_fiba.png assets/court_3x3_fiba_keypoints.json
"""
import json, math, sys, cv2, numpy as np
PX, M = 25.0, 10          # px por metro, margem
W, D = 15.0, 11.0          # largura, profundidade
BX = M + D * PX            # x da linha de fundo
def p(depth, lat):         # depth: m a partir da linha de fundo; lat: m a partir da lateral de cima
    return (BX - depth * PX, M + lat * PX)
KEY_W, KEY_D, FT_R, R3, HOOP, CORNER, NC_R = 4.9, 5.8, 1.8, 6.75, 1.575, 0.9, 1.25
kt, kb = (W - KEY_W) / 2, (W + KEY_W) / 2
KP = {  # pontos-chave do template
    "fundo_lat_cima": p(0, 0), "fundo_lat_baixo": p(0, W),
    "fundo_3pt_cima": p(0, CORNER), "fundo_3pt_baixo": p(0, W - CORNER),
    "fundo_garrafao_cima": p(0, kt), "fundo_garrafao_baixo": p(0, kb),
    "lance_livre_cima": p(KEY_D, kt), "lance_livre_baixo": p(KEY_D, kb),
    "topo_lat_cima": p(D, 0), "topo_lat_baixo": p(D, W),
    "apice_circulo_ll": p(KEY_D + FT_R, W / 2), "apice_3pt": p(HOOP + R3, W / 2),
    "centro_aro": p(HOOP, W / 2), "apice_meia_lua": p(HOOP + NC_R, W / 2),
}
def draw(path):
    h, w = int(2 * M + W * PX), int(2 * M + D * PX)
    img = np.zeros((h, w, 3), np.uint8); c = (255, 255, 255); I = lambda q: (int(round(q[0])), int(round(q[1])))
    cv2.rectangle(img, I(p(D, 0)), I(p(0, W)), c, 2)
    cv2.rectangle(img, I(p(KEY_D, kt)), I(p(0, kb)), c, 2)
    ft = p(KEY_D, W / 2); hp = p(HOOP, W / 2)
    cv2.ellipse(img, I(ft), (int(FT_R * PX),) * 2, 0, 90, 270, c, 2)             # metade de fora
    for a in range(-90, 90, 20): cv2.ellipse(img, I(ft), (int(FT_R * PX),) * 2, 0, a, a + 10, c, 1)
    # linha de 3: retas nos cantos + arco
    dz = math.sqrt(R3**2 - (W / 2 - CORNER) ** 2)  # profundidade (a partir do aro) onde o arco encontra a reta
    for lat in (CORNER, W - CORNER):
        cv2.line(img, I(p(0, lat)), I(p(HOOP + dz, lat)), c, 2)
    ang = math.degrees(math.atan2(W / 2 - CORNER, dz))
    cv2.ellipse(img, I(hp), (int(R3 * PX),) * 2, 0, 180 - ang, 180 + ang, c, 2)
    cv2.ellipse(img, I(hp), (int(NC_R * PX),) * 2, 0, 90, 270, c, 1)            # meia-lua sem carga
    cv2.line(img, I(p(1.2, W / 2 - 0.9)), I(p(1.2, W / 2 + 0.9)), c, 2)        # tabela
    cv2.circle(img, I(p(HOOP, W / 2)), int(0.225 * PX), c, 1)
    cv2.imwrite(path, img)
if __name__ == "__main__":
    draw(sys.argv[1]); json.dump({k: [round(v[0], 2), round(v[1], 2)] for k, v in KP.items()}, open(sys.argv[2], "w"), indent=2)
