"""Lista os frames em que o video limpo emenda dois trechos da partida.

O remover_trechos.py concatena os pedacos mantidos num video so. Em cada
emenda os jogadores reaparecem em outro lugar, e um rastreador que nao saiba
disso leva identidades de um trecho para o outro. Este script recalcula, a
partir da mesma planilha de cortes, o frame inicial de cada pedaco no video
limpo, para o main_3x3.py reiniciar o rastreamento ali (--segments).

Uso:
    python Corte_videos/listar_emendas.py --csv Corte_videos/templates/cortes_internos_outras_ligas.csv \
        --video videos/paulista/limpas/PARTIDA.mp4
"""
import argparse, csv, json
from pathlib import Path


def hhmmss_to_seconds(t):
    partes = [float(p) for p in t.strip().split(":")]
    while len(partes) < 3:
        partes.insert(0, 0.0)
    h, m, s = partes
    return h * 3600 + m * 60 + s


def segment_starts(cuts, total_frames, fps):
    """Frame inicial de cada pedaco mantido, dado os cortes (inicio, fim) em segundos.

    Mesma regra do remover_trechos.py: os pedacos mantidos sao o complemento dos
    cortes. O ultimo pedaco vai ate o fim do video limpo, entao so os anteriores
    precisam ser medidos pela planilha.
    """
    kept, cursor = [], 0.0
    for inicio, fim in sorted(cuts):
        if inicio > cursor:
            kept.append(inicio - cursor)
        cursor = max(cursor, fim)

    starts, frame = [0], 0
    for duration in kept:
        frame += round(duration * fps)
        starts.append(frame)
    if starts[-1] > total_frames:
        raise ValueError(f"A planilha pede {starts[-1]} frames antes do ultimo pedaco, mas o video tem {total_frames}.")
    # O ultimo inicio so vale se ainda sobra video depois dele
    return [s for s in starts if s < total_frames]


def main():
    import cv2

    ap = argparse.ArgumentParser(description="Frames das emendas do video limpo")
    ap.add_argument("--csv", required=True, help="Planilha de cortes internos (video,inicio,fim,motivo)")
    ap.add_argument("--video", required=True, help="Video limpo")
    ap.add_argument("--output", default=None, help="JSON de saida (padrao: Corte_videos/emendas/<video>.json)")
    args = ap.parse_args()

    video = Path(args.video)
    with open(args.csv, newline="", encoding="utf-8") as f:
        cuts = [(hhmmss_to_seconds(r["inicio"]), hhmmss_to_seconds(r["fim"]))
                for r in csv.DictReader(f) if r["video"].strip() == video.name]
    if not cuts:
        raise SystemExit(f"Nenhum corte para {video.name} em {args.csv}")

    cap = cv2.VideoCapture(str(video))
    total, fps = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)), cap.get(cv2.CAP_PROP_FPS)
    cap.release()

    starts = segment_starts(cuts, total, fps)
    out = Path(args.output) if args.output else Path(__file__).parent / "emendas" / f"{video.stem}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"video": video.name, "fps": fps, "total_frames": total, "segment_starts": starts}, indent=2) + "\n",
                   encoding="utf-8")
    print(f"{video.name}: {len(starts)} pedacos -> {out}")


if __name__ == "__main__":
    main()
