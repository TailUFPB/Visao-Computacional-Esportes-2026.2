"""Vídeo no estilo de transmissão: elipse no pé de cada jogadora, etiqueta com o ID na cor do time,
linhas da quadra pela homografia e minimapa com posição suavizada e rastro curto.

Posições estimadas (``interpolated`` da segunda passada) têm contorno tracejado e sem preenchimento.
Detecções sem ID aparecem só como um contorno cinza fino, sem etiqueta. A suavização (média móvel
centrada, sem atravessar lacunas nem frames sem câmera) é só para exibição.

Uso:
    .venv/bin/python experiments/homography_improvement/task4/render_broadcast.py \\
        <trecho> <config.json> <tracking.jsonl> <saida.mp4> [--before <tracking da rodada 1>]
"""
import argparse
import json
import os
import subprocess
import sys
import tempfile
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(HERE.parent))

import game_config  # noqa: E402
import offline_refine  # noqa: E402
from broadcast_replay import render_row  # noqa: E402
from geometry import court_curves  # noqa: E402

# Fontes por sistema, na ordem de preferência: (regular, negrito). Sem arquivo de negrito é
# fonte variável, e o negrito vem por variação (a SF do macOS). CV_FONT passa na frente de todas.
FONTS = {
    'darwin': [('/System/Library/Fonts/SFNS.ttf', None)],
    'win32': [('C:/Windows/Fonts/segoeui.ttf', 'C:/Windows/Fonts/segoeuib.ttf'),
              ('C:/Windows/Fonts/arial.ttf', 'C:/Windows/Fonts/arialbd.ttf')],
    'linux': [('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf', '/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf')],
}
TITLES = {'Paulista_E2': ('PAULISTA 3x3 · E2', 'DRIBLE CERTO IFC  ×  UNIMED COHAB'),
          'Paulista_Final': ('PAULISTA 3x3 · FINAL', 'BRANCO  ×  AZUL')}
# Cor (RGB) de preenchimento e do texto por time; o time escuro da Final é azul.
STYLE = {'white': ((246, 246, 246), (20, 20, 20)), 'black': ((232, 56, 84), (255, 255, 255)),
         'blue': ((40, 124, 255), (255, 255, 255))}
TEAM_LABEL = {'Paulista_E2': {'white': 'DRIBLE CERTO IFC (branco)', 'black': 'UNIMED COHAB (preto)'},
              'Paulista_Final': {'white': 'BRANCO', 'blue': 'AZUL'}}
SIDEBAR = 420
PANEL = (18, 20, 23)
UNKNOWN = (150, 150, 150)
RADIUS_M = .45
TRAIL = 22


def font_file(bold=False, candidates=None):
    """Arquivo de fonte do texto do vídeo: CV_FONT, depois a primeira fonte do sistema que existe."""
    if os.environ.get('CV_FONT'):
        if not Path(os.environ['CV_FONT']).exists():
            raise SystemExit(f"CV_FONT={os.environ['CV_FONT']!r} não existe")
        return os.environ['CV_FONT']
    for regular, negrito in FONTS.get(sys.platform, []) if candidates is None else candidates:
        # sem o arquivo de negrito, melhor a regular da mesma família do que trocar de fonte
        for path in ([negrito] if bold and negrito else []) + [regular]:
            if Path(path).exists():
                return path
    return None


def font(size, bold=False, candidates=None):
    path = font_file(bold, candidates)
    if path is None:
        # Melhor um vídeo com a fonte padrão (sem negrito) do que nenhum vídeo.
        print('aviso: nenhuma fonte do sistema encontrada; usando a padrão do Pillow. Defina CV_FONT.',
              file=sys.stderr)
        return ImageFont.load_default(size)
    f = ImageFont.truetype(path, size)
    try:
        f.set_variation_by_name('Bold' if bold else 'Regular')
    except (OSError, ValueError):
        pass  # fonte sem variações: o negrito, se houver, já veio pelo arquivo
    return f


def world_to_image(camera_to_world):
    inv = np.linalg.inv(np.array(camera_to_world))
    return inv * np.sign((inv @ [7.5, 5.5, 1])[2])  # a escala da homografia pode vir negativa


def project(points, h):
    p = np.c_[points, np.ones(len(points))] @ h.T
    return p[:, :2] / p[:, 2:]


def stable_teams(rows):
    """Linhas com o time de cada jogadora trocado pelo time mais votado do seu ID."""
    teams = offline_refine.track_teams(offline_refine.observations(rows))
    for r in rows:
        for p in r['players']:
            if p['id'] is not None and p['id'] in teams:
                p['team'] = teams[p['id']]
    return rows


def smooth_tracks(rows, half=3):
    """{(frame, id): (mundo suavizado, caixa suavizada)} por média móvel centrada em trechos contínuos."""
    seen = defaultdict(dict)
    for r in rows:
        if not r['valid']:
            continue
        for p in r['players']:
            if p['id'] is not None:
                seen[p['id']][r['frame']] = p
    out = {}
    for tid, by_frame in seen.items():
        frames = sorted(by_frame)
        runs, run = [], [frames[0]]
        for f in frames[1:]:
            if f == run[-1] + 1:
                run.append(f)
            else:
                runs.append(run)
                run = [f]
        runs.append(run)
        for run in runs:
            world = np.array([by_frame[f]['world'] for f in run], float)
            boxes = np.array([by_frame[f]['bbox'] for f in run], float)
            for k, f in enumerate(run):
                a, b = max(0, k - half), min(len(run), k + half + 1)
                out[f, tid] = (world[a:b].mean(axis=0), boxes[a:b].mean(axis=0))
    return out


def dashed(img, points, colour, thickness, dash=3):
    pts = points.astype(np.int32)
    for i in range(0, len(pts) - 1, 2 * dash):
        cv2.polylines(img, [pts[i:i + dash + 1]], False, colour, thickness, cv2.LINE_AA)


def ellipse(h, world):
    t = np.linspace(0, 2 * np.pi, 48)
    return project(np.c_[world[0] + RADIUS_M * np.cos(t), world[1] + RADIUS_M * np.sin(t)], h)


class Minimap:
    def __init__(self, width=SIDEBAR - 40, pad=18):
        self.scale = (width - 2 * pad) / 15
        self.pad = pad
        self.size = (width, int(11 * self.scale + 2 * pad))
        self.trails = defaultdict(list)

    def pixel(self, world):
        return (self.pad + world[0] * self.scale, self.pad + world[1] * self.scale)


def bgr(rgb):
    return tuple(int(c) for c in rgb[::-1])


def draw_camera(im, row, smooth, curves):
    """Linhas da quadra, elipses no pé e caixas das etiquetas sobre a imagem da câmera."""
    tags = []
    if not (row['valid'] and row['camera_to_world'] is not None):
        return im, tags
    h = world_to_image(row['camera_to_world'])
    lines = im.copy()
    for c in curves:
        cv2.polylines(lines, [project(c, h).round().astype(np.int32)], False, (255, 255, 255), 2, cv2.LINE_AA)
    im = cv2.addWeighted(lines, .38, im, .62, 0)
    layer = im.copy()
    rings = []
    for p in sorted(row['players'], key=lambda p: p['bbox'][3]):
        if p['id'] is None:
            if p.get('projectable', True):
                cv2.polylines(im, [ellipse(h, np.array(p['world'])).round().astype(np.int32)], True, bgr(UNKNOWN), 1, cv2.LINE_AA)
            continue
        world, box = smooth.get((row['frame'], p['id']), (np.array(p['world']), np.array(p['bbox'])))
        fill, text = STYLE.get(p['team'], (UNKNOWN, (0, 0, 0)))
        ring = ellipse(h, world).round().astype(np.int32)
        if not p.get('interpolated'):
            cv2.fillPoly(layer, [ring], bgr(fill), cv2.LINE_AA)
        rings.append((p, ring, fill))
        tags.append((p, box, fill, text))
    im = cv2.addWeighted(layer, .35, im, .65, 0)
    # O contorno fica por cima do preenchimento translúcido.
    for p, ring, fill in rings:
        if p.get('interpolated'):
            dashed(im, ring, bgr(fill), 2)
        else:
            cv2.polylines(im, [ring], True, bgr(fill), 3, cv2.LINE_AA)
    return im, tags


def draw_frame(im, row, smooth, minimap, curves, title, fonts, teams):
    h_img, w_img = im.shape[:2]
    im, tags = draw_camera(im, row, smooth, curves)
    canvas = np.empty((h_img, w_img + SIDEBAR, 3), np.uint8)
    canvas[:, :w_img] = im
    canvas[:, w_img:] = bgr(PANEL)
    x0 = w_img + 20
    mw, mh = minimap.size
    y_map = 150

    # Minimapa: quadra, rastros e (depois, no PIL) os pontos.
    cv2.rectangle(canvas, (x0, y_map), (x0 + mw, y_map + mh), (34, 31, 28), -1)
    for c in curves:
        px = np.array([minimap.pixel(q) for q in c]) + [x0, y_map]
        cv2.polylines(canvas, [px.round().astype(np.int32)], False, (190, 190, 190), 1, cv2.LINE_AA)
    dots = []
    if row['valid']:
        present = set()
        for p in row['players']:
            if p['id'] is None or not p.get('projectable', True):
                continue
            world, _ = smooth.get((row['frame'], p['id']), (np.array(p['world']), None))
            if not (-.5 <= world[0] <= 15.5 and -.5 <= world[1] <= 11.5):
                continue
            loc = np.array(minimap.pixel(world)) + [x0, y_map]
            trail = minimap.trails[p['id']]
            trail.append(loc)
            del trail[:-TRAIL]
            present.add(p['id'])
            dots.append((p, loc, trail))
        for tid in list(minimap.trails):
            if tid not in present:
                del minimap.trails[tid]
        for p, loc, trail in dots:
            fill, _ = STYLE.get(p['team'], (UNKNOWN, (0, 0, 0)))
            for k in range(1, len(trail)):
                alpha = k / len(trail)
                colour = tuple(int(alpha * c + (1 - alpha) * 34) for c in bgr(fill))
                cv2.line(canvas, tuple(np.int32(trail[k - 1])), tuple(np.int32(trail[k])), colour, 2, cv2.LINE_AA)
    else:
        minimap.trails.clear()

    pil = Image.fromarray(cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB))
    draw = ImageDraw.Draw(pil)
    # Etiquetas com o ID acima de cada jogadora.
    for p, box, fill, text in tags:
        estimated = p.get('interpolated', False)
        label = str(p['id'])
        cx, top = (box[0] + box[2]) / 2, box[1]
        w, hh = draw.textlength(label, font=fonts['tag']) + 18, 26
        x, y = cx - w / 2, max(4, top - hh - 8)
        edge = (30, 30, 30) if fill[0] > 200 and fill[1] > 200 else (255, 255, 255)
        if estimated:
            draw.rounded_rectangle([x, y, x + w, y + hh], radius=13, fill=(25, 25, 25), outline=fill, width=2)
            draw.text((cx, y + hh / 2), label, font=fonts['tag'], anchor='mm', fill=fill)
        else:
            draw.rounded_rectangle([x, y, x + w, y + hh], radius=13, fill=fill, outline=edge, width=2)
            draw.text((cx, y + hh / 2), label, font=fonts['tag'], anchor='mm', fill=text)
            draw.polygon([(cx - 5, y + hh), (cx + 5, y + hh), (cx, y + hh + 6)], fill=fill)
    # Barra lateral: título, mapa e legenda.
    head, sub = title
    draw.rectangle([x0, 24, x0 + 5, 84], fill=(230, 60, 60))
    draw.text((x0 + 18, 42), head, font=fonts['title'], anchor='lm', fill=(255, 255, 255))
    draw.text((x0 + 18, 70), sub, font=fonts['small'], anchor='lm', fill=(205, 205, 205))
    draw.text((x0, 125), 'MAPA DA QUADRA (homografia)', font=fonts['small_bold'], anchor='lm', fill=(235, 235, 235))
    if not row['valid']:
        draw.text((x0 + mw / 2, y_map + mh / 2), 'câmera em transição', font=fonts['small'], anchor='mm', fill=(235, 235, 235))
    for p, loc, _ in dots:
        fill, text = STYLE.get(p['team'], (UNKNOWN, (0, 0, 0)))
        r = 11
        if p.get('interpolated'):
            draw.ellipse([loc[0] - r, loc[1] - r, loc[0] + r, loc[1] + r], fill=(30, 30, 30), outline=fill, width=2)
            draw.text(tuple(loc), str(p['id']), font=fonts['dot'], anchor='mm', fill=fill)
        else:
            draw.ellipse([loc[0] - r, loc[1] - r, loc[0] + r, loc[1] + r], fill=fill, outline=(255, 255, 255), width=1)
            draw.text(tuple(loc), str(p['id']), font=fonts['dot'], anchor='mm', fill=text)
    y = y_map + mh + 34
    draw.text((x0, y), 'JOGADORAS EM QUADRA', font=fonts['small_bold'], anchor='lm', fill=(235, 235, 235))
    shown = {p['id']: p for p in row['players'] if p['id'] is not None} if row['valid'] else {}
    for k, (team, name) in enumerate(teams.items()):
        fill, text = STYLE[team]
        yy = y + 30 + 54 * k
        draw.text((x0, yy), name, font=fonts['small'], anchor='lm', fill=(205, 205, 205))
        ids = sorted(t for t, p in shown.items() if p['team'] == team)
        for j, tid in enumerate(ids):
            cx, cy, r = x0 + 14 + 34 * j, yy + 24, 12
            if shown[tid].get('interpolated'):
                draw.ellipse([cx - r, cy - r, cx + r, cy + r], fill=(30, 30, 30), outline=fill, width=2)
                draw.text((cx, cy), str(tid), font=fonts['dot'], anchor='mm', fill=fill)
            else:
                draw.ellipse([cx - r, cy - r, cx + r, cy + r], fill=fill)
                draw.text((cx, cy), str(tid), font=fonts['dot'], anchor='mm', fill=text)
    legend = ['jogadora vista pela câmera', 'posição estimada (coberta por outra)', 'detectada, sem identidade']
    for k, txt in enumerate(legend):
        cx, cy, r = x0 + 8, h_img - 92 + 24 * k, 7
        if k == 0:
            draw.ellipse([cx - r, cy - r, cx + r, cy + r], fill=(235, 235, 235))
        elif k == 1:
            for a in range(0, 360, 60):
                draw.arc([cx - r, cy - r, cx + r, cy + r], a, a + 30, fill=(235, 235, 235), width=2)
        else:
            draw.ellipse([cx - r, cy - r, cx + r, cy + r], outline=UNKNOWN, width=1)
        draw.text((x0 + 24, cy), txt, font=fonts['small'], anchor='lm', fill=(190, 190, 190))
    return cv2.cvtColor(np.array(pil), cv2.COLOR_RGB2BGR)


def main():
    a = argparse.ArgumentParser()
    a.add_argument('segment')
    a.add_argument('config')
    a.add_argument('tracking')
    a.add_argument('out')
    a.add_argument('--before', help='tracking da rodada 1: gera o vídeo lado a lado (antes em cima)')
    a.add_argument('--start', type=int, default=0)
    a.add_argument('--frames', type=int)
    args = a.parse_args()
    game_config.activate(game_config.load(args.config))
    curves = court_curves(11)
    rows = stable_teams([json.loads(l) for l in Path(args.tracking).read_text().splitlines()])
    before = [json.loads(l) for l in Path(args.before).read_text().splitlines()] if args.before else None
    smooth = smooth_tracks(rows)
    title = next(v for k, v in TITLES.items() if args.segment.startswith(k))
    teams = next(v for k, v in TEAM_LABEL.items() if args.segment.startswith(k))
    fonts = {'tag': font(17, True), 'dot': font(12, True), 'title': font(22, True), 'small': font(14), 'small_bold': font(13, True)}
    cap = cv2.VideoCapture(str(ROOT / 'videos/paulista/trechos' / f'{args.segment}.mp4'))
    minimap, trails = Minimap(), {}
    end = len(rows) if args.frames is None else min(len(rows), args.start + args.frames)
    with tempfile.TemporaryDirectory() as tmp:
        raw = Path(tmp) / 'raw.mp4'
        writer = None
        try:
            for i in range(end):
                ok, im = cap.read()
                if not ok:
                    break
                if i < args.start:
                    continue
                frame = draw_frame(im, rows[i], smooth, minimap, curves, title, fonts, teams)
                if before is not None:
                    old = render_row(im, before[i], 'ANTES (rodada 1): caixas, ? e IDs piscando', trails)
                    old = cv2.resize(old, (frame.shape[1], round(old.shape[0] * frame.shape[1] / old.shape[1])))
                    frame = np.vstack([old, frame])
                if writer is None:
                    writer = cv2.VideoWriter(str(raw), cv2.VideoWriter_fourcc(*'mp4v'), 15, (frame.shape[1], frame.shape[0]))
                writer.write(frame)
        finally:
            if writer is not None:
                writer.release()
            cap.release()
        subprocess.run(['ffmpeg', '-v', 'error', '-y', '-i', str(raw), '-c:v', 'libx264', '-crf', '18', '-preset', 'slow',
                        '-pix_fmt', 'yuv420p', '-movflags', '+faststart', str(args.out)], check=True)


if __name__ == '__main__':
    main()
