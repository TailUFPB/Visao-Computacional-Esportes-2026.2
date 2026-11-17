"""Scout: acha jogos de 3x3 no YouTube e cuida da fila até a publicação no site.

Rode de backend/ai/. Antes da primeira vez, copie scout/channels.example.toml para
scout/channels.toml e preencha YOUTUBE_API_KEY e FEATHERLESS_API_KEY no .env.

    uv run python scripts/scout.py run               # execução completa (é o que o agendador chama)
    uv run python scripts/scout.py discover          # só lista vídeos novos e faz a triagem
    uv run python scripts/scout.py status            # resumo da fila
    uv run python scripts/scout.py status --state suggested
    uv run python scripts/scout.py process <video_id> --file videos/lpb/brutas/jogo.mp4
    uv run python scripts/scout.py process <video_id> --calibration assets/calibration/jogo.json
    uv run python scripts/scout.py review            # jogos que não passaram nos limiares
    uv run python scripts/scout.py approve <video_id> --team 0=IFPB --team 1=BSL
    uv run python scripts/scout.py reject <video_id> --reason "câmera tremida"

A descoberta lê só metadados: nenhum vídeo é baixado. O process recebe o arquivo original
entregue pelo parceiro, prepara, calibra, roda o pipeline e publica se passar nos limiares.
"""

import argparse
import logging
import os
import sys
from datetime import datetime
from pathlib import Path

from dotenv import load_dotenv

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.export.publish import PublishError, post_results  # noqa: E402
from src.scout.acquire import acquire  # noqa: E402
from src.scout.calibration import find_calibration  # noqa: E402
from src.scout.config import (  # noqa: E402
    DEFAULT_CONFIG_PATH,
    DEFAULT_DB_PATH,
    DEFAULT_LOCK_PATH,
    DEFAULT_REPORTS_DIR,
    DEFAULT_WORK_DIR,
    ConfigError,
    ScoutConfig,
    load_config,
)
from src.scout.discover import run_discovery  # noqa: E402
from src.scout.jobs import Steps, advance, approve, reject  # noqa: E402
from src.scout.prepare import prepare  # noqa: E402
from src.scout.process import run_pipeline  # noqa: E402
from src.scout.report import STATE_LABELS, render_jobs, render_report, write_report  # noqa: E402
from src.scout.runner import AlreadyRunning, RunLock, notify, run_once  # noqa: E402
from src.scout.store import InvalidTransition, ScoutStore, State, VideoRecord  # noqa: E402
from src.scout.triage import Triager, TriageError, make_triager  # noqa: E402
from src.scout.youtube import YouTubeClient, YouTubeError  # noqa: E402


def add_provider_option(command: argparse.ArgumentParser) -> None:
    command.add_argument("--triage-provider", choices=["featherless", "anthropic"],
                         help="Quem faz a triagem (padrão: triage_provider do arquivo de canais)")


def triager_for(args: argparse.Namespace, config: ScoutConfig) -> Triager:
    return make_triager(args.triage_provider or config.triage_provider, config.triage_model)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH, help="Arquivo de canais (TOML)")
    parser.add_argument("--db", type=Path, default=DEFAULT_DB_PATH, help="Banco SQLite com a fila")
    commands = parser.add_subparsers(dest="command", required=True)

    discover = commands.add_parser("discover", help="Lista vídeos novos dos canais e faz a triagem")
    discover.add_argument("--reports-dir", type=Path, default=DEFAULT_REPORTS_DIR, help="Onde gravar o relatório")
    add_provider_option(discover)

    run = commands.add_parser("run", help="Execução completa: descobre, processa a fila e avisa")
    run.add_argument("--reports-dir", type=Path, default=DEFAULT_REPORTS_DIR, help="Onde gravar o relatório")
    add_provider_option(run)
    run.add_argument("--work-dir", type=Path, default=DEFAULT_WORK_DIR, help="Pasta de trabalho")

    status = commands.add_parser("status", help="Mostra a fila")
    status.add_argument("--state", choices=[state.value for state in State], help="Lista os vídeos de um estado")

    process = commands.add_parser("process", help="Avança um vídeo: prepara, calibra, processa e publica")
    process.add_argument("video_id")
    process.add_argument("--file", type=Path, help="Arquivo original do jogo, entregue pelo parceiro")
    process.add_argument("--calibration", type=Path, help="JSON do calibrate_3x3_court.py feito para este vídeo")
    process.add_argument("--work-dir", type=Path, default=DEFAULT_WORK_DIR, help="Pasta de trabalho")

    commands.add_parser("review", help="Lista os jogos em revisão, com o motivo")

    approve_cmd = commands.add_parser("approve", help="Libera uma sugestão ou publica um jogo em revisão")
    approve_cmd.add_argument("video_id")
    approve_cmd.add_argument("--team", action="append", default=[], metavar="ID=NOME",
                             help="Nome de um time, ex.: --team 0=IFPB (0 = uniforme claro, 1 = escuro)")

    reject_cmd = commands.add_parser("reject", help="Descarta um vídeo")
    reject_cmd.add_argument("video_id")
    reject_cmd.add_argument("--reason", default="Rejeitado na revisão", help="Motivo, para o histórico")
    return parser.parse_args()


def make_steps() -> Steps:
    def publish(payload: dict) -> str:
        return post_results(payload, os.environ.get("SPOTAI_API_URL"), os.environ.get("SPOTAI_INGEST_TOKEN"))

    return Steps(prepare=prepare, find_calibration=find_calibration, run_pipeline=run_pipeline, publish=publish)


def show(record: VideoRecord) -> None:
    print(f"{record.meta.video_id}  {record.meta.title}")
    print(f"    estado: {STATE_LABELS[record.state]} ({record.state.value})")
    print(f"    {record.reason or '-'}")


def parse_teams(items: list[str]) -> dict[str, str]:
    names = {}
    for item in items:
        key, sep, name = item.partition("=")
        if not sep or not name.strip():
            raise SystemExit(f"--team precisa ser ID=NOME, recebi: {item!r}")
        names[key.strip()] = name.strip()
    return names


def cmd_discover(args: argparse.Namespace) -> int:
    config = load_config(args.config)
    source = YouTubeClient(os.environ.get("YOUTUBE_API_KEY", ""))
    now = datetime.now()
    with ScoutStore(args.db) as store:
        summary = run_discovery(config, store, source, triager_for(args, config))
        text = render_report(summary, store.counts(), now)
    path = write_report(text, args.reports_dir, now)
    print(text)
    print(f"Relatório gravado em {path}")
    return 1 if summary.errors else 0


def cmd_run(args: argparse.Namespace) -> int:
    config = load_config(args.config)
    source = YouTubeClient(os.environ.get("YOUTUBE_API_KEY", ""))
    now = datetime.now()
    with RunLock(DEFAULT_LOCK_PATH), ScoutStore(args.db) as store:
        result = run_once(config, store, source, triager_for(args, config), make_steps(), acquire,
                          args.work_dir.resolve())
        text = render_report(result.discovery, store.counts(), now) + render_jobs(result.jobs)
    path = write_report(text, args.reports_dir, now)
    print(text)
    print(f"Relatório gravado em {path}")
    notify(text, os.environ.get("SCOUT_WEBHOOK_URL"))
    failed = any(job.state == State.FAILED for job in result.jobs)
    return 1 if result.discovery.errors or failed else 0


def cmd_status(args: argparse.Namespace) -> int:
    if not args.db.is_file():
        raise SystemExit(f"Fila não encontrada em {args.db}. Rode 'discover' primeiro.")
    with ScoutStore(args.db) as store:
        if args.state:
            for record in store.list_by_state(State(args.state)):
                print(f"{record.meta.video_id}  {record.meta.title}\n    {record.meta.url}\n    {record.reason or '-'}")
            return 0
        counts = store.counts()
    for state in State:
        if counts.get(state):
            print(f"{counts[state]:>5}  {STATE_LABELS[state]} ({state.value})")
    if not counts:
        print("Fila vazia.")
    return 0


def cmd_process(args: argparse.Namespace) -> int:
    config = load_config(args.config)
    with ScoutStore(args.db) as store:
        # Caminhos absolutos: as etapas rodam como subprocessos a partir de backend/ai.
        record = advance(store, args.video_id, config, make_steps(), args.work_dir.resolve(),
                         file=args.file.resolve() if args.file else None,
                         calibration=args.calibration.resolve() if args.calibration else None)
    show(record)
    return 1 if record.state == State.FAILED or record.attempts else 0


def cmd_review(args: argparse.Namespace) -> int:
    with ScoutStore(args.db) as store:
        records = store.list_by_state(State.IN_REVIEW)
    for record in records:
        show(record)
        results = record.job.get("results")
        if results:
            print(f"    conferência: {Path(results).parent / 'teams_check.png'}")
    if not records:
        print("Nenhum jogo em revisão.")
    return 0


def cmd_approve(args: argparse.Namespace) -> int:
    config = load_config(args.config)
    with ScoutStore(args.db) as store:
        show(approve(store, args.video_id, config, make_steps(), parse_teams(args.team)))
    return 0


def cmd_reject(args: argparse.Namespace) -> int:
    with ScoutStore(args.db) as store:
        show(reject(store, args.video_id, args.reason))
    return 0


COMMANDS = {"run": cmd_run, "discover": cmd_discover, "status": cmd_status, "process": cmd_process, "review": cmd_review,
            "approve": cmd_approve, "reject": cmd_reject}


def main() -> int:
    load_dotenv()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    args = parse_args()
    try:
        return COMMANDS[args.command](args)
    except (ConfigError, YouTubeError, TriageError, PublishError, InvalidTransition, AlreadyRunning,
            ValueError) as error:
        raise SystemExit(str(error)) from error
    except KeyError as error:
        raise SystemExit(error.args[0]) from error


if __name__ == "__main__":
    raise SystemExit(main())
