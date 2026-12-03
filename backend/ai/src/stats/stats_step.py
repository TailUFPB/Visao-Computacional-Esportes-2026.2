import numpy as np
import cv2
import pandas as pd
import pathlib

from rich import box
from rich.columns import Columns
from rich.panel import Panel
from rich.table import Table

from ..core.console import console, step
from ..core.frame_data import FrameData
from ..core.pipeline_step import PipelineStep
from ..export import build_results, write_results
from .player_heatmap_stats import PlayerHeatmapTracker

class StatsStep(PipelineStep):
    def __init__(
        self,
        tracker: PlayerHeatmapTracker,
        court_length_meters: float = 28.0,
        output_dir: str = "outputs/stats/",
        min_track_seconds: float = 0.0,
        table_min_seconds: float = 3.0,
        pixels_per_meter: float = None,
        court_image: np.ndarray = None,
        results_meta: dict = None,
        shot_outcomes=None,
    ):
        """
        Inicializa o step de estatísticas do jogador.
        
        Args:
            tracker (PlayerHeatmapTracker): O acumulador de estatísticas e heatmaps.
            court_length_meters (float): O comprimento real da quadra em metros (padrão FIBA: 28.0).
            output_dir (str): O diretório onde serão salvos todos os outputs (CSV e heatmaps).
            pixels_per_meter (float): Escala conhecida do template (ex.: HalfCourtModel.px_per_m).
                Quando informada, substitui a estimativa via court_length_meters.
            court_image (np.ndarray): Fundo do shotmap. Se None, usa a quadra 5x5 procedural (300x161).
            results_meta (dict): Metadados do jogo ("title", "court_template"...). Quando informado,
                grava também results.json (contrato da API, ver docs/contrato-resultados.md).
            shot_outcomes: função (arremessos, fps) -> (arremessos mantidos, "make"/"miss" de cada um),
                chamada no fim do vídeo (ShotOutcomePredictor.apply). Sem ela, result fica null.
        """
        self.tracker = tracker
        self.court_length_meters = court_length_meters
        self.output_dir = output_dir
        self.pixels_per_meter = pixels_per_meter
        # IDs vistos por menos tempo que isso (detecções soltas, IDs quebrados) ficam fora do relatório
        self.min_track_seconds = min_track_seconds
        # Na tabela do terminal só entram IDs com pelo menos esse tempo em quadra (o CSV tem todos)
        self.table_min_seconds = table_min_seconds
        self.team_names = {}
        self.saved_files = []  # (descrição, caminho) de tudo que o finish() gravou
        # True quando quem chamou lista os arquivos (ex.: main_3x3.py); senão o finish() lista
        self.defer_file_listing = False
        self.court_image = court_image
        self.results_meta = results_meta
        self.scale_calibrated = False
        self.shot_outcomes = shot_outcomes
        self.shot_results = None
        self._last_segment = None

    def process(self, data: FrameData) -> FrameData:
        # Atualiza dinamicamente o FPS do tracker a partir do frame_data
        if hasattr(data, "fps") and data.fps is not None and data.fps > 0:
            self.tracker.fps = data.fps

        # Auto-detecta as dimensões da quadra a partir dos pontos do template se ainda não configurado
        if self.tracker.court_width is None and getattr(data, "template_points", None) is not None:
            self.tracker.set_court_dimensions_from_template(data.template_points)
            
        # Calibra a escala física se ainda não foi feito e temos template_points
        if not self.scale_calibrated and getattr(data, "template_points", None) is not None:
            if self.tracker.court_width is None:
                self.tracker.set_court_dimensions_from_template(data.template_points)
            if self.pixels_per_meter is not None:
                pixels_per_meter = self.pixels_per_meter
            else:
                max_template_dim = max(self.tracker.court_width, self.tracker.court_length)
                pixels_per_meter = max_template_dim / self.court_length_meters
            self.tracker.set_world_scale(pixels_per_meter)
            self.scale_calibrated = True

        if getattr(data, "team_names", None):
            self.team_names = data.team_names

        # Homografia automática: sem H, ou em outro segmento, a trajetória é interrompida
        segment = getattr(data, "homography_segment", None)
        if segment is not None:
            if data.homography_matrix is None or segment != self._last_segment:
                self.tracker.break_continuity()
            self._last_segment = segment if data.homography_matrix is not None else None

        # Atualiza as estatísticas com as detecções do frame, homografia, times e arremessos
        self.tracker.update_from_frame(
            frame_id=data.frame_id,
            detections=data.detections,
            homography_matrix=data.homography_matrix,
            team_ids=getattr(data, "team_ids", None),
            shooting_flags=getattr(data, "shooting_flags", None)
        )

        # Propaga a lista de arremessos acumulados para o FrameData (usado pelo DrawStep para desenhar no minimapa)
        data.recorded_shots = list(self.tracker.recorded_shots)

        return data

    def _draw_court_template(self) -> np.ndarray:
        """Desenha uma quadra de basquete procedural em tamanho 300x161."""
        minimap = np.zeros((161, 300, 3), dtype=np.uint8)
        
        bg_color = (30, 30, 30)
        court_color = (200, 150, 100)
        paint_color = (150, 90, 40)
        line_color = (255, 255, 255)
        
        minimap[:] = bg_color
        
        x_min, y_min = 0, 0
        x_max, y_max = 300, 161
        x_center, y_center = 150, 80
        
        cv2.rectangle(minimap, (x_min, y_min), (x_max, y_max), court_color, -1)
        cv2.rectangle(minimap, (x_min, y_min), (x_max, y_max), line_color, 2)
        
        cv2.line(minimap, (x_center, y_min), (x_center, y_max), line_color, 2)
        cv2.circle(minimap, (x_center, y_center), 19, line_color, 2)
        
        cv2.rectangle(minimap, (x_min, 54), (62, 106), paint_color, -1)
        cv2.rectangle(minimap, (x_min, 54), (62, 106), line_color, 2)
        cv2.ellipse(minimap, (62, y_center), (19, 19), 0, -90, 90, line_color, 2)
        
        cv2.rectangle(minimap, (238, 54), (x_max, 106), paint_color, -1)
        cv2.rectangle(minimap, (238, 54), (x_max, 106), line_color, 2)
        cv2.ellipse(minimap, (238, y_center), (19, 19), 0, 90, 270, line_color, 2)
        
        cv2.ellipse(minimap, (x_min, y_center), (90, 80), 0, -70, 70, line_color, 2)
        cv2.ellipse(minimap, (x_max, y_center), (90, 80), 0, 110, 250, line_color, 2)
        
        return minimap

    # Cores das linhas da tabela, na mesma ordem do DrawStep (time 0 verde, time 1 laranja)
    TEAM_STYLES = {0: "green", 1: "dark_orange"}

    def _team_label(self, team_id: int) -> str:
        if team_id < 0:
            return "?"
        return self.team_names.get(team_id, f"Time {team_id + 1}")

    @staticmethod
    def _save_heatmap(heatmap: np.ndarray, path: pathlib.Path) -> bool:
        if heatmap.max() <= 0:
            return False
        hm_norm = cv2.normalize(heatmap, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
        cv2.imwrite(str(path), cv2.applyColorMap(hm_norm, cv2.COLORMAP_JET))
        return True

    def finish(self):
        """Fim do vídeo: mostra o relatório no terminal e salva CSV, heatmaps e shotmap."""
        min_frames = int(self.min_track_seconds * self.tracker.fps)
        df = self.tracker.get_stats_dataframe(min_frames=min_frames)
        if df.empty:
            console.print("[yellow]![/] Nenhuma estatística foi registrada (confira a calibração da quadra).")
            return

        df.insert(1, "team", [self._team_label(self.tracker.player_teams.get(t, -1)) for t in df["track_id"]])
        df = df.sort_values("total_distance (m)", ascending=False)

        if self.shot_outcomes is not None and self.tracker.recorded_shots:
            # Antes do shotmap e do results.json: a checagem da bola tira passes e dribles da lista
            try:
                with step("Acerto/erro dos arremessos (bola e rede)"):
                    shots, results = self.shot_outcomes(self.tracker.recorded_shots, self.tracker.fps)
                self.tracker.recorded_shots, self.shot_results = shots, results
            except Exception as e:  # o acerto/erro é opcional: não pode impedir de salvar o resto
                console.print(f"[yellow]![/] Acerto/erro falhou ({e}); seguindo com result null.")
                self.shot_results = None

        self._print_report(df)
        self._save_outputs(df)

    def _print_report(self, df: pd.DataFrame) -> None:
        shown = df[df["active_time (s)"] >= self.table_min_seconds]
        hidden = len(df) - len(shown)

        table = Table(
            title="Estatísticas dos jogadores",
            title_style="bold",
            box=box.ROUNDED,
            header_style="bold cyan",
            caption=(f"+{hidden} IDs com menos de {self.table_min_seconds:.0f} s em quadra (estão no CSV)"
                     if hidden else None),
            caption_style="dim",
        )
        table.add_column("ID", justify="right")
        table.add_column("Time")
        table.add_column("Distância (m)", justify="right")
        table.add_column("Vel. média (km/h)", justify="right")
        table.add_column("Vel. máx (km/h)", justify="right")
        table.add_column("Área (m²)", justify="right")
        table.add_column("Em quadra (s)", justify="right")
        for _, row in shown.iterrows():
            team_id = self.tracker.player_teams.get(int(row["track_id"]), -1)
            table.add_row(
                str(int(row["track_id"])),
                row["team"],
                f"{row['total_distance (m)']:.1f}",
                f"{row['avg_speed (km/h)']:.1f}",
                f"{row['max_speed (km/h)']:.1f}",
                f"{row['movement_area (m^2)']:.1f}",
                f"{row['active_time (s)']:.1f}",
                style=self.TEAM_STYLES.get(team_id, "white"),
            )
        console.print()
        console.print(table)

        base = shown if not shown.empty else df
        top_dist = base.iloc[0]
        top_speed = base.loc[base["max_speed (km/h)"].idxmax()]
        cards = [
            Panel(f"[bold]{top_dist['total_distance (m)']:.1f} m[/]\nID {int(top_dist['track_id'])} · {top_dist['team']}",
                  title="Mais correu", border_style="cyan", padding=(0, 2)),
            Panel(f"[bold]{top_speed['max_speed (km/h)']:.1f} km/h[/]\nID {int(top_speed['track_id'])} · {top_speed['team']}",
                  title="Maior velocidade", border_style="magenta", padding=(0, 2)),
        ]
        for team_id, name in sorted(self.team_names.items()):
            total = df.loc[df["team"] == name, "total_distance (m)"].sum()
            cards.append(Panel(f"[bold]{total:.1f} m[/]\ncorridos pelo time", title=name,
                               border_style=self.TEAM_STYLES.get(team_id, "white"), padding=(0, 2)))
        shots = len(self.tracker.recorded_shots)
        made = f" · {self.shot_results.count('make')} cestas" if self.shot_results is not None else ""
        cards.append(Panel(f"[bold]{shots}[/]\ndetectados{made}", title="Arremessos", border_style="yellow", padding=(0, 2)))
        console.print(Columns(cards))

    def _save_outputs(self, df: pd.DataFrame) -> None:
        base_path = pathlib.Path(self.output_dir)
        players_path = base_path / "players"
        teams_path = base_path / "teams"
        try:
            for path in (base_path, players_path, teams_path):
                path.mkdir(parents=True, exist_ok=True)
        except Exception as e:
            console.print(f"[red]✘[/] Não foi possível criar as pastas de saída: {e}")
            return

        csv_path = base_path / "stats_summary.csv"
        try:
            df.to_csv(csv_path, index=False)
            self.saved_files.append(("Tabela de estatísticas (CSV)", csv_path))
        except Exception as e:
            console.print(f"[red]✘[/] Não foi possível salvar o CSV: {e}")

        if self.results_meta:
            self._save_results_json(df, base_path / "results.json")

        try:
            path_whole = base_path / "heatmap_whole.png"
            if self._save_heatmap(self.tracker.get_player_heatmap(blur_sigma=2.0), path_whole):
                self.saved_files.append(("Mapa de calor geral", path_whole))
        except Exception as e:
            console.print(f"[yellow]![/] Não foi possível salvar o heatmap geral: {e}")

        saved_teams = 0
        for team_id in set(self.tracker.player_teams.values()):
            if team_id < 0:
                continue
            try:
                hm_team = self.tracker.get_team_heatmap(team_id=team_id, blur_sigma=2.0)
                if self._save_heatmap(hm_team, teams_path / f"heatmap_team_{team_id}.png"):
                    saved_teams += 1
            except Exception as e:
                console.print(f"[yellow]![/] Heatmap do time {team_id} falhou: {e}")
        if saved_teams:
            self.saved_files.append((f"Mapas de calor por time ({saved_teams})", teams_path))

        saved_players = 0
        for track_id in df["track_id"]:
            try:
                hm_player = self.tracker.get_player_heatmap(track_id=int(track_id), blur_sigma=2.0)
                if self._save_heatmap(hm_player, players_path / f"heatmap_player_{int(track_id)}.png"):
                    saved_players += 1
            except Exception as e:
                console.print(f"[yellow]![/] Heatmap do ID {track_id} falhou: {e}")
        if saved_players:
            self.saved_files.append((f"Mapas de calor por jogador ({saved_players})", players_path))

        try:
            shotmap = self.court_image.copy() if self.court_image is not None else self._draw_court_template()
            map_h, map_w = shotmap.shape[:2]
            for _, _, x_world, y_world in self.tracker.recorded_shots:
                xi, yi = int(x_world), int(y_world)
                if 0 <= xi < map_w and 0 <= yi < map_h:
                    length = 4
                    # Borda preta para contraste + cruz vermelha (arremesso)
                    cv2.line(shotmap, (xi - length, yi - length), (xi + length, yi + length), (0, 0, 0), 3)
                    cv2.line(shotmap, (xi - length, yi + length), (xi + length, yi - length), (0, 0, 0), 3)
                    cv2.line(shotmap, (xi - length, yi - length), (xi + length, yi + length), (0, 0, 255), 1)
                    cv2.line(shotmap, (xi - length, yi + length), (xi + length, yi - length), (0, 0, 255), 1)

            # Redimensiona 3x para maior nitidez
            shotmap_resized = cv2.resize(shotmap, (map_w * 3, map_h * 3), interpolation=cv2.INTER_CUBIC)
            shotmap_path = base_path / "shotmap.png"
            cv2.imwrite(str(shotmap_path), shotmap_resized)
            self.saved_files.append(("Mapa de arremessos", shotmap_path))
        except Exception as e:
            console.print(f"[yellow]![/] Não foi possível gerar o shotmap: {e}")

        if not self.defer_file_listing:
            for label, path in self.saved_files:
                console.print(f"   [dim]{label}:[/] {path}")

    def _save_results_json(self, df: pd.DataFrame, path: pathlib.Path) -> None:
        """results.json: o que `scripts/publish_results.py` envia para a API do site."""
        tracker = self.tracker
        try:
            px_per_m = 1.0 / tracker._world_to_metres
            results = build_results(
                stats=df,
                player_positions=tracker.player_positions,
                player_teams=tracker.player_teams,
                shots=tracker.recorded_shots,
                team_names=self.team_names,
                px_per_m=px_per_m,
                court_width_m=tracker.court_width / px_per_m,
                court_length_m=tracker.court_length / px_per_m,
                game=self.results_meta,
                fps=tracker.fps,
                shot_results=self.shot_results,
            )
            write_results(results, path)
            self.saved_files.append(("Resultados para o site (results.json)", path))
        except Exception as e:
            console.print(f"[yellow]![/] Não foi possível gerar o results.json: {e}")
