"""Acha o vídeo de um jogo do cache, mesmo quando ele mudou de pasta ou de nome."""

import re
import unicodedata
from pathlib import Path
from typing import Optional

import cv2

from .tracks import GameTracks

VIDEO_ROOT = Path("videos")
GAME_PREFIX = re.compile(r"^LPB\d+_")   # o cache às vezes grava "LPB1_Jogo11_...", o arquivo é "Jogo11_..."


def frame_count(path: Path) -> int:
    cap = cv2.VideoCapture(str(path))
    try:
        return int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    finally:
        cap.release()


def _nfc(name: str) -> str:
    """Mesma forma para acentos: o cache pode gravar "Í" como I + acento (NFD) e o disco como Í (NFC)."""
    return unicodedata.normalize("NFC", name)


def find_video(tracks: GameTracks, video_dir: Optional[Path] = None) -> Optional[Path]:
    """Vídeo do jogo: o caminho do cache ou um arquivo de mesmo nome com o número de frames certo.

    O nome é procurado com e sem o prefixo "LPBn_", em video_dir e em
    videos/. Entre os que têm frames suficientes, fica o de contagem mais
    próxima: isso separa a versão "limpa" da "bruta" do mesmo jogo, e com a
    errada os boxes cairiam fora dos jogadores.
    """
    stored = Path(tracks.video_path)
    if stored.exists():
        return stored
    names = {_nfc(stored.name), _nfc(GAME_PREFIX.sub("", stored.name))}
    roots = [r for r in (video_dir, VIDEO_ROOT) if r is not None and r.exists()]
    candidates = {p for root in roots for p in root.rglob("*.mp4") if _nfc(p.name) in names}
    expected = int(tracks.frame_ids.max()) + 1     # o último frame com detecção: o vídeo tem pelo menos isso
    counts = {path: frame_count(path) for path in candidates}
    fits = [path for path, n in counts.items() if n >= expected]
    return min(fits, key=lambda path: (counts[path] - expected, str(path))) if fits else None
