"""Detecta os trechos em que a transmissao sai do plano aberto fixo da quadra
(replay, close-up, camera secundaria, grafico em tela cheia), gerando as linhas
a remover no formato de cortes_internos.csv.

Cascata: (1) referencia do plano aberto = mediana dos frames da partida ->
(2) correlacao normalizada de cada frame com a referencia -> (3) blocos abaixo
do limiar, com margem para cobrir fusoes entre cameras. A correlacao ignora
ganho e offset, entao a exposicao automatica da camera nao conta como troca de
plano; jogadores na frente da quadra so a derrubam um pouco.
"""
import argparse, csv, subprocess
from pathlib import Path
import cv2, numpy as np

FPS = 5
SW, SH = 256, 144


def ler_frames(video_path):
    cmd = ["ffmpeg", "-v", "error", "-i", str(video_path),
           "-vf", f"fps={FPS},scale={SW}:{SH}", "-pix_fmt", "gray", "-f", "rawvideo", "-"]
    out = subprocess.run(cmd, capture_output=True).stdout
    buf = np.frombuffer(out, dtype=np.uint8)
    n = len(buf) // (SW * SH)
    frames = buf[:n * SW * SH].reshape(n, SH, SW)
    return np.stack([cv2.GaussianBlur(f, (5, 5), 0) for f in frames]).astype(np.int16)


def zscore(frames):
    f = frames.astype(np.float32)
    f -= f.mean(axis=(1, 2), keepdims=True)
    return f / (f.std(axis=(1, 2), keepdims=True) + 1e-6)


def similaridade_ao_plano_aberto(frames):
    """Correlacao normalizada frame x referencia (1 = mesmo enquadramento). A
    referencia e refinada so com os frames que ja se parecem com ela, para as
    outras cameras nao a contaminarem."""
    fz = zscore(frames)
    ref = np.median(frames[::10], axis=0)
    for _ in range(2):
        sim = (fz * zscore(ref[None])).mean(axis=(1, 2))
        ref = np.median(frames[sim >= np.percentile(sim, 50)][::5], axis=0)
    return (fz * zscore(ref[None])).mean(axis=(1, 2)), ref


def blocos_fora(sim, limiar, margem, min_mantido):
    """Blocos (inicio, fim) em segundos fora do plano aberto. Trechos de plano
    aberto menores que min_mantido entre dois blocos sao removidos junto."""
    fora = sim < limiar
    blocos, i = [], 0
    while i < len(fora):
        if fora[i]:
            j = i
            while j < len(fora) and fora[j]:
                j += 1
            blocos.append([max(i / FPS - margem, 0), min(j / FPS + margem, len(fora) / FPS)])
            i = j
        else:
            i += 1
    unidos = []
    for b in blocos:
        if unidos and b[0] - unidos[-1][1] < min_mantido:
            unidos[-1][1] = b[1]
        else:
            unidos.append(b)
    return unidos


def hhmmss(s):
    return f"{int(s // 3600):02d}:{int(s % 3600 // 60):02d}:{s % 60:05.2f}"


def main():
    ap = argparse.ArgumentParser(description="Sugere os trechos fora do plano aberto por video")
    ap.add_argument("--videos_dir", required=True)
    ap.add_argument("--output", default="cortes_plano_aberto.csv")
    ap.add_argument("--limiar", type=float, default=0.6,
                    help="correlacao com a referencia abaixo da qual o frame esta fora do plano aberto")
    ap.add_argument("--margem", type=float, default=0.6, help="folga (s) em volta de cada bloco")
    ap.add_argument("--min-mantido", type=float, default=3.0,
                    help="plano aberto mais curto que isso (s) entre dois blocos tambem sai")
    ap.add_argument("--ref-dir", default=None, help="salva a referencia e o sinal de cada video")
    args = ap.parse_args()

    videos = sorted(Path(args.videos_dir).rglob("*.mp4"))
    linhas = []
    for v in videos:
        sim, ref = similaridade_ao_plano_aberto(ler_frames(v))
        blocos = blocos_fora(sim, args.limiar, args.margem, args.min_mantido)
        total, dur = sum(b - a for a, b in blocos), len(sim) / FPS
        print(f"{v.name:42s} blocos={len(blocos):3d} fora={total/60:4.1f} min "
              f"({100*total/dur:2.0f}%) plano aberto={100*(1-total/dur):2.0f}%")
        for a, b in blocos:
            linhas.append({"video": v.name, "inicio": hhmmss(a), "fim": hhmmss(b),
                           "motivo": "fora_do_plano_aberto"})
        if args.ref_dir:
            Path(args.ref_dir).mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(Path(args.ref_dir) / f"{v.stem}_ref.jpg"), ref.astype(np.uint8))
            np.save(Path(args.ref_dir) / f"{v.stem}.npy", sim)

    with open(args.output, "w", newline="", encoding="utf-8") as f:
        wr = csv.DictWriter(f, fieldnames=["video", "inicio", "fim", "motivo"])
        wr.writeheader(); wr.writerows(linhas)
    print(f"\n{len(linhas)} trechos -> {args.output}")


if __name__ == "__main__":
    main()
