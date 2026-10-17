import os
import shutil
import subprocess

import cv2
from rich.progress import BarColumn, MofNCompleteColumn, Progress, SpinnerColumn, TextColumn, TimeElapsedColumn, TimeRemainingColumn

from typing import Callable, List, Any, Optional

from .console import console, step as console_step
from .pipeline_step import PipelineStep
from .frame_data import FrameData



class VideoProcessor:
    def __init__(self, pipeline_steps: List[PipelineStep]):
        self.pipeline_steps = pipeline_steps

    def run(
        self,
        input_path: str,
        output_path: str,
        show_video: bool = False,
        start_frame: int = 0,
        max_frames: Optional[int] = None,
        status_fn: Optional[Callable[[FrameData], str]] = None,
    ):
        """Processa o vídeo frame a frame.

        status_fn, se informado, recebe o FrameData já processado e devolve um
        texto curto exibido ao lado da barra de progresso (ex.: jogadores em quadra).
        """
        cap = cv2.VideoCapture(input_path)
        if not cap.isOpened():
            raise ValueError("Erro ao abrir o vídeo.")

        # Configurações do VideoWriter
        fps = cap.get(cv2.CAP_PROP_FPS)
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
        
        frames_to_process = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) - start_frame
        if max_frames is not None:
            frames_to_process = min(frames_to_process, max_frames)
        if start_frame > 0:
            cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)
        frame_count  = start_frame
        progress = Progress(
            SpinnerColumn(),
            TextColumn("[bold cyan]Processando vídeo"),
            BarColumn(bar_width=None),
            MofNCompleteColumn(),
            TextColumn("[magenta]{task.fields[fps]}"),
            TimeElapsedColumn(),
            TextColumn("[dim]restam[/]"),
            TimeRemainingColumn(),
            TextColumn("{task.fields[status]}"),
            console=console,
        )
        with progress:
            task = progress.add_task("video", total=frames_to_process, fps="", status="")
            for _ in range(frames_to_process):
                ret, frame = cap.read()
                if not ret:
                    break

                # 1. Empacota o frame no nosso Objeto de Estado
                frame_data = FrameData(frame_id=frame_count, image=frame, fps=fps)

                # 2. Passa o frame pela Chain of Responsibility
                for step in self.pipeline_steps:
                    frame_data = step.process(frame_data)

                # 3. Grava o frame processado (anotado pelo DrawStep)
                out.write(frame_data.image)
                frame_count += 1

                speed = progress.tasks[0].speed
                progress.update(
                    task,
                    advance=1,
                    fps=f"{speed:.1f} fps" if speed else "",
                    status=status_fn(frame_data) if status_fn else "",
                )

                if show_video:
                    cv2.imshow('Processing', frame_data.image)
                    if cv2.waitKey(1) & 0xFF == ord('q'):
                        break

        cap.release()
        out.release()
        cv2.destroyAllWindows()
        self._convert_to_h264(output_path)

        # 4. Finaliza cada etapa do pipeline (lifecycle hooks)
        for step in self.pipeline_steps:
            if hasattr(step, "finish") and callable(step.finish):
                step.finish()

    @staticmethod
    def _convert_to_h264(path: str) -> None:
        """Converte o vídeo para H.264, formato que players e navegadores abrem.

        O OpenCV só grava 'mp4v' (MPEG-4 Part 2), que o player do Windows, o
        VS Code e os navegadores não reproduzem. Usa o ffmpeg se estiver instalado.
        """
        ffmpeg = shutil.which("ffmpeg")
        if ffmpeg is None:
            console.print(f"[yellow]![/] ffmpeg não encontrado: {path} ficou em mp4v (abra com o VLC, "
                          "ou instale o ffmpeg com 'winget install Gyan.FFmpeg').")
            return
        tmp_path = path + ".h264.mp4"
        cmd = [ffmpeg, "-y", "-loglevel", "error", "-i", path, "-c:v", "libx264", "-pix_fmt", "yuv420p",
               "-crf", "23", "-preset", "fast", "-movflags", "+faststart", tmp_path]
        with console_step("Convertendo o vídeo para H.264"):
            ok = subprocess.run(cmd).returncode == 0
        if ok:
            os.replace(tmp_path, path)
        else:
            console.print(f"[yellow]![/] Falha ao converter para H.264; {path} ficou em mp4v.")
