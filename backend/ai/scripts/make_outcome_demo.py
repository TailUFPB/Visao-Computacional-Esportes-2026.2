"""Vídeo de demonstração do acerto/erro: arremessos da validação com bola, rede e o veredito do GBM.

Para cada arremesso escolhido (jogos de validação, nunca vistos no treino):
- à esquerda, o jogo: arremessador em amarelo, a bola detectada em laranja,
  o aro marcado e a borda vermelha no release;
- à direita, o aro ampliado e a curva do movimento da rede crescendo;
- no fim, o veredito: previsão do modelo (com a probabilidade) x resultado real.

A seleção é automática: acertos e erros certos com confiança variada e um
erro do modelo, para mostrar o limite. Gera H.264 (abre no PowerPoint).

Uso:
    uv run python scripts/make_outcome_demo.py
    uv run python scripts/make_outcome_demo.py --clips LPB1_Jogo12:84:897 LPB1_Jogo4:3905:16199
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

# scripts/ esta fora do PYTHONPATH default — adiciona a raiz do projeto.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import av
import cv2
import joblib
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from src.actions.shot_dataset import (
    OUTCOME_MAKE,
    BallDetections,
    GameSplit,
    GameTracks,
    ShotDatasetLayout,
    load_clips,
    load_outcome_features,
    load_rims,
    net_motion_profile,
)
from src.actions.shot_dataset.outcome import RIM_WIDTH_FRAC, ball_track, labels, outcome_features
from eval_shot_outcome import load_tracks, net_features

W, H = 1280, 720          # quadro do jogo
SIDE = 400                # coluna da direita
FPS = 30
PRE_S, POST_S, HOLD_S = 1.0, 3.0, 2.2
YELLOW, ORANGE, GREEN, RED, WHITE, GREY = (0, 230, 255), (0, 140, 255), (90, 200, 90), (60, 60, 230), (255, 255, 255), (150, 150, 150)
BG = (24, 26, 30)
FONT_FILES = ("/System/Library/Fonts/Supplemental/Arial.ttf", "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
              "DejaVuSans.ttf", "DejaVuSans-Bold.ttf")
TRAIL_RADIUS = 4.0        # larguras de aro: trilha da bola só perto do aro (longe dele há detecções falsas)
TRAIL_MIN_CONF = 0.2
_fonts = {}


def _font(size: int, bold: bool):
    key = (size, bold)
    if key not in _fonts:
        for path in (FONT_FILES[1] if bold else FONT_FILES[0], FONT_FILES[3] if bold else FONT_FILES[2]):
            try:
                _fonts[key] = ImageFont.truetype(path, size)
                break
            except OSError:
                continue
        else:
            _fonts[key] = ImageFont.load_default()
    return _fonts[key]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset-dir", type=Path, default=ShotDatasetLayout().root)
    parser.add_argument("--clips", nargs="+", default=None, help="Clipes a mostrar (padrão: seleção automática).")
    parser.add_argument("--model", type=Path, default=Path("models/shooting/outcome_gbm.joblib"))
    parser.add_argument("--out", type=Path, default=Path("outputs/shooting/AAexemplo_acerto_erro.mp4"))
    return parser.parse_args()


def text(img, s, org, scale=0.7, color=WHITE, thick=1):
    """Texto com acentos (PIL) e contorno escuro; org é a linha de base, como no cv2.putText."""
    font = _font(int(32 * scale), thick > 1)
    x, y = org
    pil = Image.fromarray(img[..., ::-1])
    ImageDraw.Draw(pil).text((x, y), s, font=font, fill=color[::-1], anchor="ls",
                             stroke_width=2, stroke_fill=(0, 0, 0))
    img[:] = np.asarray(pil)[..., ::-1]


def choose(clips, probs, y, n_per_kind=3):
    """Acertos e erros certos (confiança alta, média e baixa) + o erro mais confiante do modelo, por jogo variado."""
    pred = probs >= 0.5
    picks = []
    for want_make in (True, False):
        idx = [i for i in np.flatnonzero((y == want_make) & (pred == want_make))]
        idx.sort(key=lambda i: -abs(probs[i] - 0.5))
        sel = [idx[int(round(q * (len(idx) - 1)))] for q in np.linspace(0, 0.7, n_per_kind)] if idx else []
        picks += sel
    wrong = sorted(np.flatnonzero(pred != y), key=lambda i: -abs(probs[i] - 0.5))
    picks += wrong[:1]
    order = sorted(set(picks), key=lambda i: (clips[i].game_id, clips[i].center_frame))
    return order


def rim_zoom(frame, rim, ball_xy, scale):
    side = 8 * scale
    cx, cy = rim.x, rim.y - 0.2 * side
    x1, y1 = int(cx - side / 2), int(cy - side / 2)
    x2, y2 = x1 + int(side), y1 + int(side)
    pad = max(0, -x1, -y1, x2 - frame.shape[1], y2 - frame.shape[0])
    src = cv2.copyMakeBorder(frame, pad, pad, pad, pad, cv2.BORDER_CONSTANT) if pad else frame
    crop = src[y1 + pad:y2 + pad, x1 + pad:x2 + pad]
    z = cv2.resize(crop, (SIDE, SIDE), interpolation=cv2.INTER_CUBIC)
    k = SIDE / (x2 - x1)
    ry = int((rim.y - y1) * k)
    rx1, rx2 = int((rim.x - scale / 2 - x1) * k), int((rim.x + scale / 2 - x1) * k)
    cv2.line(z, (rx1, ry), (rx2, ry), GREEN, 2)
    if ball_xy is not None:
        cv2.circle(z, (int((ball_xy[0] - x1) * k), int((ball_xy[1] - y1) * k)), 14, ORANGE, 3)
    return z


def net_plot(values, n_total, peak_ref):
    img = np.full((190, SIDE, 3), BG, np.uint8)
    text(img, "movimento da rede", (12, 26), 0.6, GREY)
    if len(values) > 1:
        ymax = max(peak_ref, 1e-6) * 1.15
        pts = [(int(12 + i * (SIDE - 24) / max(n_total - 1, 1)), int(178 - min(v / ymax, 1) * 135))
               for i, v in enumerate(values)]
        cv2.polylines(img, [np.array(pts, np.int32)], False, ORANGE, 2, cv2.LINE_AA)
    cv2.line(img, (12, 178), (SIDE - 12, 178), GREY, 1)
    return img


def verdict_card(prob, real_make, ok):
    img = np.full((130, SIDE, 3), BG, np.uint8)
    pred = "CESTA" if prob >= 0.5 else "ERRO"
    real = "CESTA" if real_make else "ERRO"
    text(img, f"modelo: {pred}  ({prob:.0%})".replace(".", ","), (14, 40), 0.75, GREEN if prob >= 0.5 else (200, 200, 255), 1)
    text(img, f"real:   {real}", (14, 78), 0.75, WHITE)
    text(img, "ACERTOU" if ok else "ERROU", (14, 118), 0.85, GREEN if ok else RED, 2)
    return img


def main() -> int:
    args = parse_args()
    layout = ShotDatasetLayout(args.dataset_dir)
    clips = load_clips(layout.clips_csv)
    split = GameSplit.load(layout.splits_json)
    rims = load_rims(layout.rims_json)
    bundle = joblib.load(args.model)

    val_clips, val_tracks, _ = load_tracks(layout, clips, split.val)
    x = np.hstack([np.stack([outcome_features(t) for t in val_tracks]),
                   net_features(val_clips, load_outcome_features(layout.outcome_features_csv))])
    probs = bundle["model"].predict_proba(x)[:, 1]
    y = labels(val_clips)
    by_id = {c.clip_id: i for i, c in enumerate(val_clips)}
    order = [by_id[c] for c in args.clips] if args.clips else choose(val_clips, probs, y)
    n_ok = sum((probs[i] >= 0.5) == y[i] for i in order)
    print(f"[*] {len(order)} arremessos ({n_ok} certos): " + ", ".join(val_clips[i].clip_id for i in order))

    args.out.parent.mkdir(parents=True, exist_ok=True)
    container = av.open(str(args.out), mode="w")
    stream = container.add_stream("libx264", rate=FPS)
    stream.width, stream.height, stream.pix_fmt = W + SIDE, H, "yuv420p"
    stream.options = {"crf": "20", "preset": "medium"}

    def emit(img):
        frame = av.VideoFrame.from_ndarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB), format="rgb24")
        for packet in stream.encode(frame):
            container.mux(packet)

    # abertura
    title = np.full((H, W + SIDE, 3), BG, np.uint8)
    text(title, "Acerto ou erro do arremesso", (80, 300), 1.6, WHITE, 2)
    text(title, "bola + movimento da rede + fluxo óptico → GBM", (80, 360), 0.9, GREY)
    text(title, f"{len(order)} arremessos de jogos de validação (nunca vistos no treino)", (80, 410), 0.9, GREY)
    for _ in range(int(2.5 * FPS)):
        emit(title)

    games = {}
    for n, i in enumerate(order, 1):
        clip, track = val_clips[i], val_tracks[i]
        if clip.game_id not in games:
            games[clip.game_id] = GameTracks.load(layout.tracks_path(clip.game_id))
        tracks = games[clip.game_id]
        rim = rims[clip.game_id].at(clip.center_frame)
        fh = tracks.frame_size[0]
        scale = RIM_WIDTH_FRAC * fh
        k = W / tracks.frame_size[1]

        start = clip.center_frame - int(PRE_S * FPS)
        end = clip.center_frame + int(POST_S * FPS)
        cap = cv2.VideoCapture(tracks.video_path)
        cap.set(cv2.CAP_PROP_POS_FRAMES, start)
        frames = []
        for _ in range(end - start + 1):
            ok, fr = cap.read()
            if not ok:
                break
            frames.append(fr)
        cap.release()
        rel = clip.center_frame - start
        net, _ = net_motion_profile(frames[rel:], rim)
        net = np.convolve(net, np.ones(5) / 5, "same") if len(net) >= 5 else net
        peak = float(net.max()) if len(net) else 1.0

        sel = tracks.track_ids == clip.track_id
        boxes = {int(f): b for f, b in zip(tracks.frame_ids[sel], tracks.boxes[sel])}
        ball_at = {int(f): (rim.x + dx * scale, rim.y + dy * scale)
                   for f, has, dx, dy, cf in zip(track.frames, track.has_ball, track.dx, track.dy, track.conf)
                   if has and cf >= TRAIL_MIN_CONF and np.hypot(dx, dy) <= TRAIL_RADIUS}
        segments, last_fid = [], None
        prob, real_make = float(probs[i]), bool(y[i])
        ok = (prob >= 0.5) == real_make

        for j, fr in enumerate(frames):
            fid = start + j
            canvas = np.full((H, W + SIDE, 3), BG, np.uint8)
            big = cv2.resize(fr, (W, H), interpolation=cv2.INTER_LINEAR)
            if fid in boxes:
                x1, y1, x2, y2 = (boxes[fid] * k).astype(int)
                cv2.rectangle(big, (x1, y1), (x2, y2), YELLOW, 3)
                text(big, "arremessador", (x1, max(y1 - 8, 20)), 0.6, YELLOW)
            if fid in ball_at and fid >= clip.center_frame:
                point = (int(ball_at[fid][0] * k), int(ball_at[fid][1] * k))
                if last_fid is not None and fid - last_fid <= 4:
                    segments.append((segments[-1][1] if segments else last_point, point))
                last_fid, last_point = fid, point
            for a, b in segments:
                cv2.line(big, a, b, ORANGE, 2, cv2.LINE_AA)
            if fid in ball_at:
                cv2.circle(big, (int(ball_at[fid][0] * k), int(ball_at[fid][1] * k)), 12, ORANGE, 3)
            cv2.circle(big, (int(rim.x * k), int(rim.y * k)), int(scale * k / 2) + 4, GREEN, 2)
            if abs(fid - clip.center_frame) <= 3:
                cv2.rectangle(big, (0, 0), (W - 1, H - 1), RED, 10)
                text(big, "RELEASE", (W // 2 - 70, 60), 1.1, RED, 2)
            label = f"{n}/{len(order)}  {clip.game_id.replace('_', ' ')}"
            text(big, label, (20, 40), 0.75, WHITE)
            text(big, f"{(fid - clip.center_frame) / FPS:+.1f} s".replace(".", ","), (W - 120, H - 24), 0.75, WHITE)
            canvas[:, :W] = big
            canvas[:SIDE, W:] = rim_zoom(fr, rim, ball_at.get(fid), scale)
            text(canvas, "aro ampliado", (W + 12, 28), 0.6, WHITE)
            done = max(0, fid - clip.center_frame)
            canvas[SIDE:SIDE + 190, W:] = net_plot(net[:done], len(net), peak)
            emit(canvas)
        last = canvas.copy()
        last[SIDE + 190:SIDE + 190 + 130, W:] = verdict_card(prob, real_make, ok)
        cv2.rectangle(last, (W, SIDE + 190), (W + SIDE - 1, SIDE + 319), GREEN if ok else RED, 3)
        for _ in range(int(HOLD_S * FPS)):
            emit(last)
        print(f"    {clip.clip_id}: modelo {prob:.2f} | real {'cesta' if real_make else 'erro'} | {'ok' if ok else 'ERRO'}")

    end = np.full((H, W + SIDE, 3), BG, np.uint8)
    text(end, "Validação cruzada nos 11 jogos (145 arremessos)", (80, 300), 1.1, WHITE, 2)
    text(end, "acurácia 0,86  [0,82–0,90]     F1 de acerto 0,81", (80, 370), 1.0, GREEN)
    text(end, "chutar “sempre erro” daria 0,64", (80, 420), 0.85, GREY)
    for _ in range(int(3 * FPS)):
        emit(end)
    for packet in stream.encode():
        container.mux(packet)
    container.close()
    print(f"[*] {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
