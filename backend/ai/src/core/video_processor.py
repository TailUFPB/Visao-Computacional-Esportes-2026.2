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

    def run_live(
        self,
        source,
        output_path: Optional[str] = None,
        show_video: bool = False,
        max_seconds: Optional[float] = None,
        status_fn: Optional[Callable[[FrameData], str]] = None,
        output_fps: float = 15.0,
    ) -> dict:
        """Processa uma LiveSource no presente: sempre o frame mais novo, descartando os atrasados.

        O vídeo de saída tem fps fixo e repete o último frame processado, para
        durar o mesmo tempo que o jogo. Devolve fps, latência e descartes.
        """
        out = None
        if output_path:
            out = cv2.VideoWriter(output_path, cv2.VideoWriter_fourcc(*"mp4v"), output_fps, source.size)
        ages, written, processed, first, last = [], 0, 0, None, 0.0
        progress = Progress(SpinnerColumn(), TextColumn("[bold cyan]Ao vivo"), TextColumn("[magenta]{task.fields[fps]}"),
                            TimeElapsedColumn(), TextColumn("{task.fields[status]}"), console=console)
        try:
            with progress:
                task = progress.add_task("vivo", total=None, fps="", status="")
                while True:
                    frame = source.read()
                    if frame is None:
                        break
                    data = FrameData(frame_id=frame.frame_id, image=frame.image, fps=source.fps)
                    data.timestamp = frame.timestamp
                    for step in self.pipeline_steps:
                        data = step.process(data)
                    processed += 1
                    ages.append(source.age(frame))
                    first = frame.timestamp if first is None else first
                    last = frame.timestamp
                    elapsed = last - first
                    if out is not None:
                        while written <= elapsed * output_fps:
                            out.write(data.image)
                            written += 1
                    progress.update(task, fps=f"{processed / elapsed:.1f} fps" if elapsed > 0 else "",
                                    status=status_fn(data) if status_fn else "")
                    if show_video:
                        cv2.imshow("Ao vivo", data.image)
                        if cv2.waitKey(1) & 0xFF == ord("q"):
                            break
                    if max_seconds is not None and elapsed >= max_seconds:
                        break
        except KeyboardInterrupt:
            console.print("[yellow]Interrompido; salvando o que já foi processado.[/]")
        finally:
            source.close()
            if out is not None:
                out.release()
            if show_video:
                cv2.destroyAllWindows()
        if out is not None and processed:
            self._convert_to_h264(output_path)
        for step in self.pipeline_steps:
            if hasattr(step, "finish") and callable(step.finish):
                step.finish()
        duration = max(last - (first or 0.0), 1e-9)
        ages = sorted(ages) or [0.0]
        return {"frames_processados": processed, "frames_descartados": source.dropped,
                "fps_processado": round(processed / duration, 2), "latencia_mediana_s": round(ages[len(ages) // 2], 3),
                "latencia_p95_s": round(ages[min(len(ages) - 1, int(len(ages) * .95))], 3)}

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
