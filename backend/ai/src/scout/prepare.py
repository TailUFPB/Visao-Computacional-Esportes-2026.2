"""Preparo do vídeo: tira os trechos fora do plano aberto e marca as emendas.

Reaproveita os scripts de Corte_videos como subprocessos, do mesmo jeito que o guia manual
(docs/guias/video-externo.md) manda rodar.
"""

import csv
import os
import shutil
import subprocess
import sys
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

AI_ROOT = Path(__file__).resolve().parents[2]
CORTE_DIR = AI_ROOT / "Corte_videos"
ERROR_TAIL_CHARS = 800

Runner = Callable[[Sequence[str]], None]


class StepError(RuntimeError):
    """Uma etapa do processamento falhou."""


@dataclass(frozen=True)
class Prepared:
    clean_video: Path
    # JSON de emendas para o main_3x3.py --segments; None quando nada foi cortado.
    segments: Path | None
    kept_fraction: float


def run_command(command: Sequence[str]) -> None:
    """Roda um comando a partir de backend/ai e transforma falha em StepError com o fim da saída."""
    try:
        done = subprocess.run(command, cwd=AI_ROOT, capture_output=True, text=True, encoding="utf-8",
                              errors="replace", check=False)
    except OSError as error:
        raise StepError(f"Não foi possível rodar {command[0]}: {error}") from error
    if done.returncode != 0:
        tail = (done.stderr or done.stdout or "").strip()[-ERROR_TAIL_CHARS:]
        raise StepError(f"{Path(command[1]).name if len(command) > 1 else command[0]} "
                        f"falhou (código {done.returncode}): {tail}")


def video_duration_s(video: Path) -> float:
    import cv2  # importado aqui para os testes do Scout não dependerem do OpenCV

    capture = cv2.VideoCapture(str(video))
    try:
        frames, fps = capture.get(cv2.CAP_PROP_FRAME_COUNT), capture.get(cv2.CAP_PROP_FPS)
    finally:
        capture.release()
    if not frames or not fps:
        raise StepError(f"Não consegui ler a duração de {video}; o arquivo pode estar corrompido.")
    return frames / fps


def _to_seconds(timestamp: str) -> float:
    parts = [float(part) for part in timestamp.strip().split(":")]
    hours, minutes, seconds = [0.0] * (3 - len(parts)) + parts
    return hours * 3600 + minutes * 60 + seconds


def cut_seconds(cuts_csv: Path, video_name: str) -> float:
    """Soma dos trechos que a planilha manda remover de um vídeo."""
    with cuts_csv.open(newline="", encoding="utf-8") as handle:
        return sum(_to_seconds(row["fim"]) - _to_seconds(row["inicio"])
                   for row in csv.DictReader(handle) if row["video"].strip() == video_name)


def _link_or_copy(source: Path, target: Path) -> None:
    if target.exists():
        return
    try:
        os.link(source, target)  # sem ocupar disco duas vezes quando está na mesma unidade
    except OSError:
        shutil.copy2(source, target)


def prepare(raw_video: Path, work_dir: Path, run: Runner = run_command,
            duration_of: Callable[[Path], float] = video_duration_s) -> Prepared:
    if not raw_video.is_file():
        raise StepError(f"Arquivo de vídeo não encontrado: {raw_video}")
    raw_dir, clean_dir = work_dir / "raw", work_dir / "clean"
    raw_dir.mkdir(parents=True, exist_ok=True)
    # Os scripts trabalham por pasta; o vídeo fica sozinho na dele para não arrastar outros jogos.
    _link_or_copy(raw_video, raw_dir / raw_video.name)
    cuts_csv = work_dir / "cortes.csv"

    run([sys.executable, str(CORTE_DIR / "detectar_plano_aberto.py"), "--videos_dir", str(raw_dir),
         "--output", str(cuts_csv)])
    removed_s = cut_seconds(cuts_csv, raw_video.name) if cuts_csv.is_file() else 0.0
    if removed_s == 0.0:
        return Prepared(clean_video=raw_dir / raw_video.name, segments=None, kept_fraction=1.0)

    run([sys.executable, str(CORTE_DIR / "remover_trechos.py"), "--csv", str(cuts_csv),
         "--videos_dir", str(raw_dir), "--output_dir", str(clean_dir)])
    clean_video = clean_dir / raw_video.name
    if not clean_video.is_file():
        raise StepError(f"remover_trechos.py terminou sem gerar {clean_video}")
    segments = work_dir / "emendas.json"
    run([sys.executable, str(CORTE_DIR / "listar_emendas.py"), "--csv", str(cuts_csv),
         "--video", str(clean_video), "--output", str(segments)])
    kept_fraction = max(0.0, 1.0 - removed_s / duration_of(raw_video))
    return Prepared(clean_video=clean_video, segments=segments, kept_fraction=kept_fraction)
