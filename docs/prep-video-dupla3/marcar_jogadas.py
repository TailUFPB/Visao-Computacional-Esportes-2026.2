"""
marcar_jogadas.py — marca as JOGADAS e gera o CSV de cortes automaticamente.

Complementa o CourtSlicer. No CourtSlicer você marca com F os trechos que
QUER MANTER (bola em jogo). Este script inverte essas marcações e escreve o
`cortes_internos.csv` com os trechos a REMOVER, no formato que o
`remover_trechos.py` espera.

Marcar jogada é mais fácil e menos sujeito a erro do que marcar tempo morto:
a jogada tem início e fim nítidos (posse começa / bola morre), enquanto o
tempo morto é o resto.

USO
---
Marcar todas as partidas de uma pasta, uma após a outra:

    python marcar_jogadas.py \
        --videos "partidas_cortadas/Torneio 3X3 - LPB - 3" \
        --csv templates/cortes_internos_bola_em_jogo.csv

Cada vídeo abre no CourtSlicer. Marque as jogadas com F (par a par:
início e fim de cada posse) e feche com Q. O script inverte, grava as linhas
no CSV e abre o próximo vídeo.

O CSV é acumulativo e a execução é retomável: vídeos que já têm linhas no
CSV são pulados. Use --refazer para remarcar um vídeo já processado.

Converter um log já existente do CourtSlicer, sem reabrir o vídeo:

    python marcar_jogadas.py \
        --videos "partidas_cortadas/.../Jogo1_X_vs_Y.mp4" \
        --csv templates/cortes_internos_bola_em_jogo.csv \
        --de-log /caminho/do/log.txt

DEPOIS
------
    python remover_trechos.py \
        --csv templates/cortes_internos_bola_em_jogo.csv \
        --videos_dir partidas_cortadas \
        --output_dir partidas_limpas
"""

from __future__ import annotations

import argparse
import csv
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

AQUI = Path(__file__).resolve().parent
COURT_SLICER = AQUI.parent / "CourtSlicer" / "court_slicer.py"

CABECALHO = ["video", "inicio", "fim", "motivo"]
MOTIVO_PADRAO = "sem_bola_em_jogo"
LIMIAR_PAUSA_LONGA = 45.0

RE_MARCACAO = re.compile(r"^\[MARCAÇÃO\]\s+\S+\s+\(([0-9]+(?:\.[0-9]+)?)s\)")
RE_DESFEITO = re.compile(r"^\[DESFEITO\]")
RE_LIMPO = re.compile(r"^\[INFO\] Todas as marcações foram removidas")


# =============================================================================
# Parsing das marcações
# =============================================================================

def secao_do_log(linhas: list[str], nome_video: str) -> list[str]:
    """Recorta a parte do log referente a um vídeo, se for log de fila."""
    cabecalho = re.compile(r"^\[\d+/\d+\] (.+\.mp4)$")

    secoes: dict[str, list[str]] = {}
    atual: list[str] = []
    nome: str | None = None

    for linha in linhas:
        casou = cabecalho.match(linha.strip())
        if casou:
            if nome is not None:
                secoes[nome] = atual
            nome, atual = casou.group(1), []
        elif nome is not None:
            atual.append(linha)

    if nome is not None:
        secoes[nome] = atual

    if not secoes:
        return linhas

    if nome_video not in secoes:
        print(
            f"[ERRO] O log não tem seção para '{nome_video}'.",
            file=sys.stderr,
        )
        sys.exit(1)

    return secoes[nome_video]


def marcas_do_log(linhas: list[str]) -> list[float]:
    """Reconstrói a lista final de marcações, respeitando desfazer e limpar."""
    marcas: list[float] = []

    for bruta in linhas:
        linha = bruta.strip()

        casou = RE_MARCACAO.match(linha)
        if casou:
            marcas.append(float(casou.group(1)))
        elif RE_DESFEITO.match(linha):
            if marcas:
                marcas.pop()
        elif RE_LIMPO.match(linha):
            marcas.clear()

    return marcas


def emparelhar(
    marcas: list[float],
    duracao: float,
    fechar_no_fim: bool = True,
) -> list[tuple[float, float]]:
    """Agrupa as marcações em pares (início, fim).

    Uma marcação de início sem fim significa que a jogada seguia quando o
    vídeo acabou (ou quando o CourtSlicer foi fechado). Por padrão ela é
    fechada na duração do vídeo: descartá-la apagaria uma jogada real.
    """
    marcas = sorted(marcas)

    if len(marcas) % 2:
        solta = marcas[-1]

        if fechar_no_fim and solta < duracao:
            print(
                f"[AVISO] Marcação sem fim em {hhmmss(solta)}: fechada no fim "
                f"do vídeo ({hhmmss(duracao)}), preservando "
                f"{duracao - solta:.0f}s de jogada."
            )
            marcas = marcas + [duracao]
        else:
            print(
                f"[AVISO] Marcação sem fim em {hhmmss(solta)} descartada.",
                file=sys.stderr,
            )
            marcas = marcas[:-1]

    return [(marcas[i], marcas[i + 1]) for i in range(0, len(marcas), 2)]


def complemento(
    jogadas: list[tuple[float, float]],
    duracao: float,
) -> list[tuple[float, float]]:
    """Trechos SEM bola em jogo = tudo que não é jogada."""
    lacunas: list[tuple[float, float]] = []
    cursor = 0.0

    for inicio, fim in sorted(jogadas):
        if inicio > cursor:
            lacunas.append((cursor, inicio))
        cursor = max(cursor, fim)

    if cursor < duracao:
        lacunas.append((cursor, duracao))

    return lacunas


# =============================================================================
# Helpers
# =============================================================================

def hhmmss(segundos: float) -> str:
    total = int(round(segundos))
    horas, resto = divmod(total, 3600)
    minutos, segs = divmod(resto, 60)
    return f"{horas:02d}:{minutos:02d}:{segs:02d}"


def duracao_video(video: Path) -> float:
    saida = subprocess.run(
        [
            "ffprobe", "-v", "error",
            "-show_entries", "format=duration",
            "-of", "default=noprint_wrappers=1:nokey=1",
            str(video),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    return float(saida.stdout.strip())


def coletar_videos(caminhos: list[str]) -> list[Path]:
    videos: list[Path] = []

    for bruto in caminhos:
        alvo = Path(bruto)

        if alvo.is_dir():
            videos.extend(sorted(alvo.rglob("*.mp4")))
        elif alvo.is_file():
            videos.append(alvo)
        else:
            print(f"[AVISO] Ignorando caminho inexistente: {alvo}", file=sys.stderr)

    return videos


def videos_ja_no_csv(csv_path: Path) -> set[str]:
    if not csv_path.exists() or csv_path.stat().st_size == 0:
        return set()

    with open(csv_path, newline="", encoding="utf-8") as arquivo:
        return {
            linha["video"].strip()
            for linha in csv.DictReader(arquivo)
            if linha.get("video")
        }


def gravar_linhas(
    csv_path: Path,
    nome_video: str,
    cortes: list[tuple[float, float]],
    motivo: str,
) -> None:
    """Escreve as linhas do vídeo, substituindo as que já existirem."""
    csv_path.parent.mkdir(parents=True, exist_ok=True)

    anteriores: list[dict[str, str]] = []
    if csv_path.exists() and csv_path.stat().st_size:
        with open(csv_path, newline="", encoding="utf-8") as arquivo:
            anteriores = [
                linha
                for linha in csv.DictReader(arquivo)
                if linha.get("video", "").strip() != nome_video
            ]

    with open(csv_path, "w", newline="", encoding="utf-8") as arquivo:
        escritor = csv.writer(arquivo)
        escritor.writerow(CABECALHO)

        for linha in anteriores:
            escritor.writerow([linha[coluna] for coluna in CABECALHO])

        for inicio, fim in cortes:
            escritor.writerow([nome_video, hhmmss(inicio), hhmmss(fim), motivo])


# =============================================================================
# Execução do CourtSlicer
# =============================================================================

def python_serve(executavel: str) -> bool:
    """True se o interpretador tem Python >= 3.10 e tkinter."""
    codigo = "import sys, tkinter; sys.exit(0 if sys.version_info >= (3, 10) else 1)"

    try:
        pronto = subprocess.run([executavel, "-c", codigo], capture_output=True)
    except OSError:
        return False

    return pronto.returncode == 0


def candidatos_python() -> list[str]:
    candidatos: list[str] = [sys.executable]

    for nome in ("python3.13", "python3.12", "python3.11", "python3.10", "python3"):
        caminho = shutil.which(nome)
        if caminho:
            candidatos.append(caminho)

    raiz_uv = Path.home() / ".local" / "share" / "uv" / "python"
    if raiz_uv.is_dir():
        candidatos.extend(
            str(p) for p in sorted(raiz_uv.glob("*/bin/python3"), reverse=True)
        )

    return list(dict.fromkeys(candidatos))


def resolver_python(preferido: str | None) -> str:
    """Escolhe um interpretador capaz de abrir a interface do CourtSlicer."""
    if preferido:
        if python_serve(preferido):
            return preferido

        print(
            f"[ERRO] {preferido} não serve: é preciso Python >= 3.10 com tkinter.",
            file=sys.stderr,
        )
        sys.exit(1)

    for candidato in candidatos_python():
        if python_serve(candidato):
            return candidato

    print("[ERRO] Nenhum Python >= 3.10 com tkinter encontrado.", file=sys.stderr)
    print("       macOS:          brew install python-tk", file=sys.stderr)
    print("       Debian/Ubuntu:  sudo apt install python3-tk", file=sys.stderr)
    sys.exit(1)


def checar_binarios() -> None:
    erros: list[str] = []

    if not COURT_SLICER.exists():
        erros.append(f"court_slicer.py não encontrado em {COURT_SLICER}")

    for binario in ("mpv", "ffmpeg", "ffprobe"):
        if shutil.which(binario) is None:
            erros.append(f"{binario} não encontrado no PATH")

    if erros:
        print("[ERRO] Ambiente incompleto:", file=sys.stderr)
        for erro in erros:
            print(f"  - {erro}", file=sys.stderr)
        sys.exit(1)


def rodar_court_slicer(video: Path, python_exe: str) -> list[str]:
    """Abre o CourtSlicer e devolve as linhas impressas por ele."""
    ambiente = {**os.environ, "PYTHONUNBUFFERED": "1"}

    processo = subprocess.Popen(
        [python_exe, str(COURT_SLICER), str(video)],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
        env=ambiente,
    )

    linhas: list[str] = []

    assert processo.stdout is not None
    for linha in processo.stdout:
        sys.stdout.write(linha)
        sys.stdout.flush()
        linhas.append(linha)

    processo.wait()
    return linhas


# =============================================================================
# Fluxo por vídeo
# =============================================================================

def processar(
    video: Path,
    linhas: list[str],
    csv_path: Path,
    motivo: str,
    min_corte: float,
) -> bool:
    marcas = marcas_do_log(linhas)

    if not marcas:
        print(f"[AVISO] Nenhuma marcação para '{video.name}'. Nada gravado.")
        return False

    duracao = duracao_video(video)
    jogadas = emparelhar(marcas, duracao)
    lacunas = complemento(jogadas, duracao)

    cortes = [
        (inicio, fim)
        for inicio, fim in lacunas
        if (fim - inicio) >= min_corte and hhmmss(inicio) != hhmmss(fim)
    ]

    if not cortes:
        print(f"[INFO] '{video.name}': nenhum corte acima do mínimo. Nada gravado.")
        return False

    gravar_linhas(csv_path, video.name, cortes, motivo)

    tempo_jogo = sum(fim - inicio for inicio, fim in jogadas)
    tempo_corte = sum(fim - inicio for inicio, fim in cortes)
    longas = [(i, f) for i, f in cortes if (f - i) >= LIMIAR_PAUSA_LONGA]

    print()
    print(f"[OK] {video.name}")
    print(f"     jogadas marcadas : {len(jogadas)}  ({tempo_jogo / 60:.1f} min)")
    print(f"     cortes gerados   : {len(cortes)}  ({tempo_corte / 60:.1f} min)")
    print(f"     duração original : {duracao / 60:.1f} min")
    print(f"     vídeo limpo ~    : {(duracao - tempo_corte) / 60:.1f} min")

    if longas:
        print(f"     pausas longas (>= {int(LIMIAR_PAUSA_LONGA)}s) — reveja o motivo à mão:")
        for inicio, fim in longas:
            print(f"       {hhmmss(inicio)} -> {hhmmss(fim)}  ({fim - inicio:.0f}s)")

    print(f"     gravado em: {csv_path}")
    print()

    return True


# =============================================================================
# CLI
# =============================================================================

def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Marca as jogadas no CourtSlicer e gera o CSV de cortes "
            "(inverte as marcações automaticamente)."
        )
    )
    parser.add_argument(
        "--videos",
        nargs="+",
        required=True,
        help="Arquivos .mp4 e/ou pastas com .mp4",
    )
    parser.add_argument(
        "--csv",
        required=True,
        help="CSV de saída (acumulativo)",
    )
    parser.add_argument(
        "--de-log",
        default=None,
        help=(
            "Converte um log já salvo do CourtSlicer em vez de abrir o vídeo. "
            "Exige exatamente um vídeo em --videos."
        ),
    )
    parser.add_argument(
        "--python",
        default=None,
        help="Interpretador com tkinter (default: detecta sozinho)",
    )
    parser.add_argument(
        "--motivo",
        default=MOTIVO_PADRAO,
        help=f"Valor da coluna motivo (default: {MOTIVO_PADRAO})",
    )
    parser.add_argument(
        "--min-corte",
        type=float,
        default=0.0,
        help="Descarta cortes menores que N segundos (default: 0, corta tudo)",
    )
    parser.add_argument(
        "--refazer",
        action="store_true",
        help="Reprocessa vídeos que já aparecem no CSV",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    csv_path = Path(args.csv)
    videos = coletar_videos(args.videos)

    if not videos:
        print("[ERRO] Nenhum vídeo encontrado.", file=sys.stderr)
        sys.exit(1)

    # --- modo conversão de log -------------------------------------------
    if args.de_log:
        if len(videos) != 1:
            print(
                "[ERRO] --de-log exige exatamente um vídeo em --videos.",
                file=sys.stderr,
            )
            sys.exit(1)

        log_path = Path(args.de_log)
        if not log_path.exists():
            print(f"[ERRO] Log não encontrado: {log_path}", file=sys.stderr)
            sys.exit(1)

        linhas = secao_do_log(
            log_path.read_text(encoding="utf-8", errors="replace").splitlines(),
            videos[0].name,
        )
        processar(videos[0], linhas, csv_path, args.motivo, args.min_corte)
        return

    # --- modo interativo --------------------------------------------------
    checar_binarios()
    python_exe = resolver_python(args.python)

    ja_feitos = set() if args.refazer else videos_ja_no_csv(csv_path)
    pendentes = [v for v in videos if v.name not in ja_feitos]

    if ja_feitos:
        print(f"[INFO] {len(videos) - len(pendentes)} vídeo(s) já no CSV — pulando.")

    if not pendentes:
        print("[INFO] Nada a fazer: todos os vídeos já estão no CSV.")
        return

    print()
    print("=" * 70)
    print(f"MARCAÇÃO DE JOGADAS — {len(pendentes)} vídeo(s) na fila")
    print("=" * 70)
    print("Em cada vídeo, marque com F o INÍCIO e o FIM de cada jogada")
    print("(bola em jogo). Feche com Q. O resto vira corte automaticamente.")
    print()

    for indice, video in enumerate(pendentes, start=1):
        print("-" * 70)
        print(f"[{indice}/{len(pendentes)}] {video.name}")
        print("-" * 70)

        linhas = rodar_court_slicer(video, python_exe)
        processar(video, linhas, csv_path, args.motivo, args.min_corte)

    print("=" * 70)
    print(f"Concluído. CSV: {csv_path}")
    print()
    print("Próximo passo:")
    print(
        f"  python remover_trechos.py --csv {csv_path} "
        f"--videos_dir partidas_cortadas --output_dir partidas_limpas"
    )


if __name__ == "__main__":
    main()
