"""Obtém o arquivo de vídeo de um jogo aprovado.

O caminho padrão é o parceiro entregar o arquivo original numa pasta (`file_source`), com o id
do vídeo do YouTube no nome. Baixar do YouTube só acontece em canais com `allow_download`, que
exige autorização do dono do canal: as políticas da API do YouTube restringem cópias de vídeo.
"""

from pathlib import Path

from .config import ChannelConfig
from .prepare import AI_ROOT, Runner, StepError, run_command
from .store import VideoMeta

VIDEO_SUFFIXES = (".mp4", ".mov", ".mkv")
# O mesmo formato do guia docs/guias/video-externo.md: H.264 até 720p, que o OpenCV lê sem conversão.
YTDLP_FORMAT = "136/bv*[height<=720][vcodec^=avc1]"


def find_partner_file(channel: ChannelConfig, video: VideoMeta) -> Path | None:
    """Procura na pasta do parceiro um vídeo cujo nome contenha o id do YouTube."""
    if not channel.file_source:
        return None
    folder = Path(channel.file_source)
    folder = folder if folder.is_absolute() else AI_ROOT / folder
    if not folder.is_dir():
        return None
    matches = sorted(path for path in folder.rglob("*")
                     if path.suffix.lower() in VIDEO_SUFFIXES and video.video_id in path.stem)
    return matches[0] if matches else None


def download(video: VideoMeta, target_dir: Path, run: Runner = run_command) -> Path:
    target_dir.mkdir(parents=True, exist_ok=True)
    target = target_dir / f"{video.video_id}.mp4"
    if not target.is_file():
        run(["uvx", "yt-dlp@latest", "-f", YTDLP_FORMAT, "--merge-output-format", "mp4",
             "-o", str(target), video.url])
    if not target.is_file():
        raise StepError(f"O download terminou sem gerar {target}")
    return target


def acquire(channel: ChannelConfig | None, video: VideoMeta, download_dir: Path,
            run: Runner = run_command) -> Path | None:
    """Devolve o arquivo do jogo, ou None quando ele ainda não foi entregue."""
    if channel is None or channel.kind != "partner":
        return None
    found = find_partner_file(channel, video)
    if found is not None:
        return found
    if channel.allow_download:
        return download(video, download_dir, run)
    return None
