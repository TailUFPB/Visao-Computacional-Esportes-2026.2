"""Relatório em Markdown do que uma execução do Scout fez."""

from datetime import datetime
from pathlib import Path

from .discover import Decision, RunSummary
from .store import State, VideoRecord

STATE_LABELS: dict[State, str] = {
    State.DISCOVERED: "Aguardando triagem",
    State.REJECTED: "Rejeitados",
    State.SUGGESTED: "Sugestões (pedir autorização ou conferir)",
    State.AWAITING_FILE: "Aprovados, aguardando arquivo",
    State.PREPARED: "Preparados",
    State.AWAITING_CALIBRATION: "Aguardando calibração",
    State.READY: "Prontos para processar",
    State.PROCESSED: "Processados",
    State.PUBLISHED: "Publicados",
    State.IN_REVIEW: "Em revisão",
    State.FAILED: "Com falha",
}
# Ordem do relatório: primeiro o que pede ação de alguém.
REPORT_ORDER = (State.AWAITING_FILE, State.SUGGESTED, State.REJECTED)


def _line(decision: Decision) -> str:
    video = decision.video
    minutes = round(video.duration_s / 60)
    return f"- [{video.title}]({video.url}) · {video.channel_title} · {minutes} min\n  {decision.reason}"


def render_report(summary: RunSummary, counts: dict[State, int], when: datetime) -> str:
    lines = [
        f"# Scout: descoberta de {when:%d/%m/%Y %H:%M}",
        "",
        f"{summary.new_videos} vídeos novos, {len(summary.decisions)} triados, {len(summary.errors)} erros.",
    ]
    if summary.spent_usd or summary.credits_usd is not None:
        balance = f", saldo de US$ {summary.credits_usd:.2f}" if summary.credits_usd is not None else ""
        lines.append(f"Triagem: US$ {summary.spent_usd:.5f} gastos{balance}.")
    if summary.deferred:
        lines.append(f"{summary.deferred} vídeos ficaram para a próxima execução (teto de gasto ou saldo mínimo).")
    for state in REPORT_ORDER:
        chosen = [d for d in summary.decisions if d.state == state]
        if chosen:
            lines += ["", f"## {STATE_LABELS[state]} ({len(chosen)})", "", *(_line(d) for d in chosen)]
    if summary.errors:
        lines += ["", f"## Erros ({len(summary.errors)})", "", *(f"- {error}" for error in summary.errors)]
    lines += ["", "## Fila completa", ""]
    lines += [f"- {STATE_LABELS[state]}: {counts[state]}" for state in State if counts.get(state)]
    return "\n".join(lines) + "\n"


def render_jobs(jobs: tuple[VideoRecord, ...]) -> str:
    """Seção do relatório com o que aconteceu a cada jogo que o Scout tentou avançar."""
    if not jobs:
        return "\n## Processamento\n\nNenhum jogo avançou nesta execução.\n"
    lines = ["", f"## Processamento ({len(jobs)})", ""]
    lines += [f"- [{job.meta.title}]({job.meta.url}) · {STATE_LABELS[job.state]}\n  {job.reason or '-'}"
              for job in jobs]
    return "\n".join(lines) + "\n"


def write_report(text: str, reports_dir: Path, when: datetime) -> Path:
    reports_dir.mkdir(parents=True, exist_ok=True)
    path = reports_dir / f"scout-{when:%Y%m%d-%H%M%S}.md"
    path.write_text(text, encoding="utf-8")
    return path
