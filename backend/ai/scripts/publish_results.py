"""Publica o results.json de um jogo processado na API do site (que grava no Supabase).

O main_3x3.py grava outputs/<video>/stats/results.json. Este script completa
os metadados que o pipeline não sabe (título, liga, data, link do vídeo, nome
dos times) e envia para POST /v1/ingest.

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


def parse_args() -> argparse.Namespace:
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
    parser.add_argument("--dry-run", action="store_true", help="Só mostra o resumo, não envia")
    return parser.parse_args()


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


def main() -> int:
    load_dotenv()
    args = parse_args()
    if not args.results.is_file():
        raise SystemExit(f"Arquivo não encontrado: {args.results}")
    payload = apply_metadata(json.loads(args.results.read_text(encoding="utf-8")), args)
    game = payload["game"]
    print(f"Jogo: {game['title']}  (slug: {game['slug']})")
    print(f"  {len(payload['players'])} jogadores · {len(payload['shots'])} arremessos · "
          f"times: {', '.join(t['name'] for t in payload['teams']) or '-'}")
    if args.dry_run:
        return 0

    token = os.environ.get("SPOTAI_INGEST_TOKEN")
    if not args.api_url or not token:
        raise SystemExit("Defina SPOTAI_API_URL e SPOTAI_INGEST_TOKEN (variáveis de ambiente ou .env).")
    try:
        response = httpx.post(f"{args.api_url.rstrip('/')}/v1/ingest", json=payload,
                              headers={"Authorization": f"Bearer {token}"}, timeout=TIMEOUT_S)
    except httpx.HTTPError as error:
        raise SystemExit(f"Não foi possível falar com a API: {error}") from error
    if response.status_code != 201:
        raise SystemExit(f"A API recusou o envio ({response.status_code}): {response.text[:500]}")
    print(f"Publicado: {args.api_url.rstrip('/')}/v1/games/{game['slug']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
