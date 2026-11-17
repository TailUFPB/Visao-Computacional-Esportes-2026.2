"""Limiares de qualidade: decidem se um jogo processado pode ser publicado sem revisão humana.

Os limites refletem problemas conhecidos do pipeline (IDs fragmentados, arremessos em excesso,
velocidade travada no teto). Enquanto eles existirem, a maior parte dos jogos cai em revisão;
isso é o comportamento esperado, não um defeito do Scout.
"""

from dataclasses import dataclass
from typing import Any

SECONDS_PER_MINUTE = 60.0


@dataclass(frozen=True)
class QualityThresholds:
    # Mesmo limite que o main_3x3.py trata como calibração boa.
    max_reprojection_error_m: float = 0.3
    min_kept_fraction: float = 0.6
    # Um jogo de 3x3 tem 6 em quadra e até 2 reservas; a folga cobre uma ou outra troca de ID.
    min_players: int = 4
    max_players: int = 10
    min_duration_s: float = 300.0
    # Acima disto o arquivo provavelmente é uma transmissão com várias partidas.
    max_duration_s: float = 1800.0
    max_shots_per_minute: float = 8.0
    # O cálculo de velocidade satura em 9 m/s (32,4 km/h); valor no teto indica rastreamento ruim.
    max_speed_kmh: float = 32.0


@dataclass(frozen=True)
class Check:
    name: str
    passed: bool
    detail: str


@dataclass(frozen=True)
class QualityReport:
    checks: tuple[Check, ...]

    @property
    def passed(self) -> bool:
        return all(check.passed for check in self.checks)

    @property
    def failures(self) -> tuple[Check, ...]:
        return tuple(check for check in self.checks if not check.passed)

    def summary(self) -> str:
        if self.passed:
            return "Passou em todos os limiares de qualidade."
        return "Reprovado em: " + "; ".join(f"{check.name} ({check.detail})" for check in self.failures)


def evaluate(results: dict[str, Any], reprojection_error_m: float | None, kept_fraction: float,
             thresholds: QualityThresholds) -> QualityReport:
    game = results["game"]
    players = results.get("players", [])
    shots = results.get("shots", [])
    duration_s = float(game.get("duration_s") or 0.0)
    shots_per_minute = len(shots) / (duration_s / SECONDS_PER_MINUTE) if duration_s else 0.0
    top_speed = max((player.get("max_speed_kmh") or 0.0 for player in players), default=0.0)
    error_known = reprojection_error_m is not None
    checks = (
        Check("calibração", error_known and reprojection_error_m <= thresholds.max_reprojection_error_m,
              f"erro de {reprojection_error_m:.2f} m, limite {thresholds.max_reprojection_error_m:.2f} m"
              if error_known else "calibração sem erro de reprojeção registrado"),
        Check("plano aberto", kept_fraction >= thresholds.min_kept_fraction,
              f"{kept_fraction:.0%} do vídeo mantido, mínimo {thresholds.min_kept_fraction:.0%}"),
        Check("duração", thresholds.min_duration_s <= duration_s <= thresholds.max_duration_s,
              f"{duration_s:.0f} s, esperado entre {thresholds.min_duration_s:.0f} e {thresholds.max_duration_s:.0f} s"),
        Check("times", len(results.get("teams", [])) == 2, f"{len(results.get('teams', []))} times, esperado 2"),
        Check("jogadores", thresholds.min_players <= len(players) <= thresholds.max_players,
              f"{len(players)} jogadores, esperado entre {thresholds.min_players} e {thresholds.max_players}"),
        Check("arremessos", 0 < shots_per_minute <= thresholds.max_shots_per_minute,
              f"{len(shots)} arremessos ({shots_per_minute:.1f} por minuto), "
              f"esperado mais que 0 e até {thresholds.max_shots_per_minute:.1f}"),
        Check("velocidade", top_speed < thresholds.max_speed_kmh,
              f"máxima de {top_speed:.1f} km/h, limite {thresholds.max_speed_kmh:.1f} km/h"),
    )
    return QualityReport(checks)
