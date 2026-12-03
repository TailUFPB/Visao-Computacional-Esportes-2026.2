"""Publica o results.json de um jogo processado no site.

O main_3x3.py grava outputs/<video>/stats/results.json. Este script completa
os metadados que o pipeline não sabe (título, liga, data, link do vídeo, nome
dos times) e publica o jogo de um destes dois jeitos:

1. --to-site: grava o jogo em frontend/src/data/games/<slug>.json e atualiza o
   índice. Depois é só commit + merge na main: o deploy do site é automático.

    uv run python scripts/publish_results.py outputs/Jogo8/stats/results.json \\
        --title "IFPB x BSL" --league "LPB 3x3" --date 2026-09-20 \\
        --team 0=IFPB --team 1=BSL --to-site

2. Sem --to-site: envia para POST /v1/ingest da API (que grava no Supabase).

    # credenciais via variáveis de ambiente (ou .env, nunca versionado)
    export SPOTAI_API_URL=https://spotai-api.vercel.app
    export SPOTAI_INGEST_TOKEN=...

    uv run python scripts/publish_results.py outputs/Jogo8/stats/results.json \\
        --title "IFPB x BSL" --league "LPB 3x3" --date 2026-09-20 \\
        --video-url "https://drive.google.com/..." --team 0=IFPB --team 1=BSL

Use --dry-run para só conferir o que seria enviado.
"""

import argparse
import json
import os
import sys
from pathlib import Path

import httpx
from dotenv import load_dotenv

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.export import slugify  # noqa: E402

TIMEOUT_S = 60.0
SITE_GAMES_DIR = Path(__file__).resolve().parents[3] / "frontend" / "src" / "data" / "games"
SITE_INDEX_HEADER = (
    "// Gerado por backend/ai/scripts/publish_results.py --to-site. Não edite à mão.\n"
    "// Cada jogo publicado é um <slug>.json nesta pasta; sem nenhum, o site usa os de src/data/demo.\n"
)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("results", type=Path, help="Caminho do results.json")
    parser.add_argument("--title", help="Título do jogo (padrão: nome do vídeo)")
    parser.add_argument("--slug", help="Identificador na URL (padrão: gerado do título)")
    parser.add_argument("--league", help="Liga/campeonato, ex.: 'LPB 3x3'")
    parser.add_argument("--date", help="Data do jogo (AAAA-MM-DD)")
    parser.add_argument("--video-url", help="Link do vídeo (Drive/YouTube)")
    parser.add_argument("--team", action="append", default=[], metavar="ID=NOME",
                        help="Nome de um time, ex.: --team 0=IFPB (pode repetir)")
    parser.add_argument("--api-url", default=os.environ.get("SPOTAI_API_URL"), help="URL da API (ou SPOTAI_API_URL)")
    parser.add_argument("--to-site", action="store_true",
                        help="Grava o jogo no front (frontend/src/data/games) em vez de enviar para a API")
    parser.add_argument("--site-dir", type=Path, default=SITE_GAMES_DIR,
                        help="Pasta dos jogos do site (padrão: frontend/src/data/games)")
    parser.add_argument("--dry-run", action="store_true", help="Só mostra o resumo, não envia")
    return parser.parse_args(argv)


def apply_metadata(results: dict, args: argparse.Namespace) -> dict:
    game = dict(results["game"])
    for field, value in (("title", args.title), ("league", args.league), ("played_at", args.date),
                         ("video_url", args.video_url)):
        if value:
            game[field] = value
    game["slug"] = slugify(args.slug or game["title"])

    names = {}
    for item in args.team:
        key, sep, name = item.partition("=")
        if not sep or not name:
            raise SystemExit(f"--team precisa ser ID=NOME, recebi: {item!r}")
        names[key.strip()] = name.strip()
    teams = [{**t, "name": names.get(t["key"], t["name"])} for t in results.get("teams", [])]
    return {**results, "game": game, "teams": teams}


def write_site_index(site_dir: Path) -> list[str]:
    """Regera o index.ts da pasta de jogos do site a partir dos *.json; devolve os slugs."""
    slugs = sorted(path.stem for path in site_dir.glob("*.json"))
    imports = [f'import game{i} from "./{slug}.json";' for i, slug in enumerate(slugs)]
    names = ", ".join(f"game{i}" for i in range(len(slugs)))
    sections = [SITE_INDEX_HEADER, *(["\n".join(imports) + "\n"] if imports else []),
                f"export const GAMES: unknown[] = [{names}];\n"]
    (site_dir / "index.ts").write_text("\n".join(sections), encoding="utf-8", newline="\n")
    return slugs


def save_to_site(payload: dict, site_dir: Path) -> Path:
    """Grava (ou substitui) o jogo em <site_dir>/<slug>.json e atualiza o índice."""
    site_dir.mkdir(parents=True, exist_ok=True)
    target = site_dir / f"{payload['game']['slug']}.json"
    if target.exists():
        print(f"  aviso: {target.name} já existia e foi substituído")
    target.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")
    slugs = write_site_index(site_dir)
    print(f"Gravado: {target}  ({len(slugs)} jogo(s) no site)")
    print("Próximo passo: commit desses arquivos numa branch, PR e merge na main (o deploy é automático).")
    return target


def send_to_api(payload: dict, api_url: str | None) -> None:
    token = os.environ.get("SPOTAI_INGEST_TOKEN")
    if not api_url or not token:
        raise SystemExit("Defina SPOTAI_API_URL e SPOTAI_INGEST_TOKEN (variáveis de ambiente ou .env).")
    try:
        response = httpx.post(f"{api_url.rstrip('/')}/v1/ingest", json=payload,
                              headers={"Authorization": f"Bearer {token}"}, timeout=TIMEOUT_S)
    except httpx.HTTPError as error:
        raise SystemExit(f"Não foi possível falar com a API: {error}") from error
    if response.status_code != 201:
        raise SystemExit(f"A API recusou o envio ({response.status_code}): {response.text[:500]}")
    print(f"Publicado: {api_url.rstrip('/')}/v1/games/{payload['game']['slug']}")


def main(argv: list[str] | None = None) -> int:
    load_dotenv()
    args = parse_args(argv)
    if not args.results.is_file():
        raise SystemExit(f"Arquivo não encontrado: {args.results}")
    payload = apply_metadata(json.loads(args.results.read_text(encoding="utf-8")), args)
    game = payload["game"]
    print(f"Jogo: {game['title']}  (slug: {game['slug']})")
    print(f"  {len(payload['players'])} jogadores · {len(payload['shots'])} arremessos · "
          f"times: {', '.join(t['name'] for t in payload['teams']) or '-'}")
    if args.dry_run:
        return 0
    if args.to_site:
        save_to_site(payload, args.site_dir)
    else:
        send_to_api(payload, args.api_url)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
