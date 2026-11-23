"""Figuras de apresentação dos modelos de arremesso (outputs/shooting/AA*.png).

Lê os relatórios JSON das avaliações e gera:
    AAresultados.png          detecção do arremesso: regra x v2 x v3 x v3 + refratário, e a varredura
    AAmatriz_confusao.png     detecção do arremesso: matriz por evento, regra x v3 + refratário
    AAacerto_resultados.png   acerto/erro: métodos na validação e FG% por jogo
    AAacerto_matriz.png       acerto/erro: matriz da regra da trajetória x GBM

Uso:
    uv run python scripts/plot_shooting_figures.py
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

BG = "#fbfbfa"
INK = "#111111"
MUTED = "#555555"
GRID = "#e4e4e4"
RULE = "#2878d6"
V2 = "#ea6a35"
V3 = "#8fd0b4"
V3R = "#1cae78"
MISS_REF = "#9a9a9a"
BLUES = ["#6ea8ec", "#2a6cc0", "#18508f"]   # claro → escuro, pela contagem

plt.rcParams.update({
    "figure.facecolor": BG, "axes.facecolor": BG, "savefig.facecolor": BG,
    "axes.edgecolor": GRID, "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED,
    "font.size": 11, "axes.spines.top": False, "axes.spines.right": False,
    "axes.formatter.use_locale": False,
})


def br(x: float, d: int = 2) -> str:
    return f"{x:.{d}f}".replace(".", ",")


def pct(x: float) -> str:
    return f"{round(100 * x)}%"


def comma_axis(ax, axis="y"):
    fmt = matplotlib.ticker.FuncFormatter(lambda v, _: br(v, 1) if v else "0")
    (ax.yaxis if axis == "y" else ax.xaxis).set_major_formatter(fmt)


def bars(ax, groups, series, colors, ymax):
    """Barras agrupadas com o valor em cima: series = [(nome, [valores por grupo])]."""
    n = len(series)
    width = 0.8 / n
    for i, ((name, values), color) in enumerate(zip(series, colors)):
        xs = [g + (i - (n - 1) / 2) * width for g in range(len(groups))]
        ax.bar(xs, values, width * 0.9, color=color, label=name, zorder=3)
        for x, v in zip(xs, values):
            ax.text(x, v + ymax * 0.015, br(v), ha="center", va="bottom", fontsize=10, color=MUTED)
    ax.set_xticks(range(len(groups)), groups, fontsize=13, color=INK)
    ax.set_ylim(0, ymax)
    ax.grid(axis="y", color=GRID, zorder=0)
    ax.tick_params(axis="x", length=0)
    comma_axis(ax)


def matrix(ax, title, cells, footer):
    """cells = [[(valor|None, rótulo), ...] x 2 linhas]; None = não se aplica."""
    values = [v for row in cells for v, _ in row if v is not None]
    lo, hi = min(values), max(values)
    ax.set_xlim(-1.25, 2.05)
    ax.set_ylim(-0.45, 2.55)
    ax.axis("off")
    ax.text(0.9, 2.45, title, ha="center", va="center", fontsize=16, fontweight="bold", color=INK)
    for r, row in enumerate(cells):
        for c, (value, label) in enumerate(row):
            x, y = c * 1.0 + 0.0, 1.0 - r * 1.0
            if value is None:
                ax.add_patch(Rectangle((x, y), 0.96, 0.96, facecolor="#efeeec", hatch="//", edgecolor="#fbfbfa", lw=0))
                ax.text(x + 0.48, y + 0.48, label, ha="center", va="center", color=MUTED, fontsize=11)
                continue
            level = 0 if hi == lo else min(2, int(3 * (value - lo) / (hi - lo + 1e-9)))
            color = BLUES[level]
            text = INK if level == 0 else "white"
            ax.add_patch(Rectangle((x, y), 0.96, 0.96, facecolor=color, lw=0))
            ax.text(x + 0.48, y + 0.6, str(value), ha="center", va="center", fontsize=30, fontweight="bold", color=text)
            ax.text(x + 0.48, y + 0.25, label, ha="center", va="center", fontsize=11, color=text)
    return ax


def matrix_axes(ax, cols, rows):
    for c, name in enumerate(cols):
        ax.text(c + 0.48, 2.08, name, ha="center", va="center", color=MUTED, fontsize=12)
    for r, name in enumerate(rows):
        ax.text(-0.06, 1.48 - r, name, ha="right", va="center", color=MUTED, fontsize=12)


def fig_detection(reports, out: Path):
    rule = reports["v3r"]["methods"]["regra"]
    names = [("Regra (baseline)", rule, RULE), ("Modelo v2", reports["v2"]["methods"]["modelo"], V2),
             ("Modelo v3", reports["v3"]["methods"]["modelo"], V3),
             ("v3 + refratário", reports["v3r"]["methods"]["modelo"], V3R)]
    fig, (a, b) = plt.subplots(1, 2, figsize=(20, 8), gridspec_kw={"width_ratios": [1.15, 1]})
    fig.suptitle("Detecção de tentativa de arremesso: regra × modelo aprendido (GBM)", x=0.01, ha="left",
                 fontsize=19, fontweight="bold", color=INK)
    bars(a, ["Precisão", "Recall", "F1"],
         [(n, [m["precision"], m["recall"], m["f1"]]) for n, m, _ in names], [c for *_, c in names], 0.88)
    a.set_title("No ponto de operação (55 arremessos de validação)", loc="left", fontsize=15, color=INK, pad=14)
    a.legend(loc="upper left", ncols=4, frameon=False, fontsize=11)

    for name, method, color in ((names[0][0], rule, RULE), (names[3][0], names[3][1], V3R)):
        # limiares em que o método não dispara nada não são pontos da curva
        sweep = sorted((p for p in method["sweep"] if p["tp"] + p["fp"] > 0), key=lambda p: p["recall"])
        b.plot([s["recall"] for s in sweep], [s["precision"] for s in sweep], "-o", color=color, lw=2.5, ms=5, label=name)
        b.plot(method["recall"], method["precision"], "o", color=color, ms=13)
        b.annotate(f"ponto de operação\nP {br(method['precision'])} · R {br(method['recall'])}",
                   (method["recall"], method["precision"]), xytext=(18, 6), textcoords="offset points",
                   fontsize=10.5, color=MUTED)
    b.set_xlim(0, 1)
    b.set_ylim(0, 1.05)
    b.grid(color=GRID)
    b.set_xlabel("Recall (arremessos encontrados)")
    b.set_ylabel("Precisão (disparos corretos)")
    b.set_title("Varredura de limiares: o modelo fica acima da regra", loc="left", fontsize=15, color=INK, pad=14)
    b.legend(loc="lower left", frameon=False, fontsize=12)
    comma_axis(b)
    comma_axis(b, "x")
    fig.text(0.01, 0.015, "Validação por evento (mesmo jogador, ±1 s) em 4 jogos nunca vistos no treino "
             "(LPB1 Jogos 4, 11, 12, 16). Refratário: o mesmo jogador não dispara de novo por 45 frames (~1,5 s). "
             "Todos os disparos no ponto de operação conferidos à mão.", fontsize=10.5, color=MUTED)
    fig.tight_layout(rect=(0, 0.04, 1, 0.94))
    fig.savefig(out, dpi=104)
    plt.close(fig)


def fig_detection_matrix(reports, out: Path):
    rule, model = reports["v3r"]["methods"]["regra"], reports["v3r"]["methods"]["modelo"]
    n = rule["tp"] + rule["fn"]
    fig, axes = plt.subplots(1, 2, figsize=(17, 7.5))
    fig.suptitle(f"Matriz de confusão por evento: {n} arremessos de validação", x=0.02, ha="left",
                 fontsize=19, fontweight="bold", color=INK)
    for ax, title, m in ((axes[0], "Regra (baseline)", rule), (axes[1], "Modelo v3 + refratário", model)):
        matrix(ax, title, [[(m["tp"], "acertos (TP)"), (m["fn"], "perdidos (FN)")],
                           [(m["fp"], "alarmes falsos (FP)"), (None, "TN\nnão se aplica")]], "")
        matrix_axes(ax, ["Disparou", "Não disparou"], ["Era arremesso", "Não era\narremesso"])
        ax.text(0.98, -0.3, f"Precisão {br(m['precision'])}  ·  Recall {br(m['recall'])}  ·  F1 {br(m['f1'])}",
                ha="center", va="center", fontsize=14, color=INK)
    fig.text(0.02, 0.02, "Precisão = TP/(TP+FP)  ·  Recall = TP/(TP+FN)  ·  F1 = 2·TP/(2·TP+FP+FN).  "
             "Acerto = mesmo jogador, até 1 s do arremesso anotado.  TN não é contável em detecção de eventos.",
             fontsize=10.5, color=MUTED)
    fig.tight_layout(rect=(0, 0.04, 1, 0.93))
    fig.savefig(out, dpi=104)
    plt.close(fig)


NET = "#8a5cc2"
OUTCOME_METHODS = [("regra ball-in-basket", "Regra ball-in-basket", RULE),
                   ("regra trajetória", "Regra da trajetória", V2), ("regra da rede", "Regra da rede", NET),
                   ("GBM bola", "GBM bola", V3), ("GBM", "GBM bola + rede + fluxo", V3R)]
FG_METHODS = [("regra trajetória", "Regra da trajetória", V2), ("regra da rede", "Regra da rede", NET),
              ("GBM", "GBM bola + rede + fluxo", V3R)]


def fig_outcome(report, out: Path):
    methods = report["methods"]
    base = methods["sempre erro"]["val"]["accuracy"]
    n = methods["GBM"]["val"]["n"]
    fig, (a, b) = plt.subplots(1, 2, figsize=(20, 8), gridspec_kw={"width_ratios": [1.25, 1]})
    fig.suptitle("Acerto ou erro do arremesso: regras × modelo aprendido (GBM)", x=0.01, ha="left",
                 fontsize=19, fontweight="bold", color=INK)
    keys = [("accuracy", "Acurácia"), ("f1_make", "F1 de acerto"), ("precision_make", "Precisão"),
            ("recall_make", "Recall")]
    bars(a, [label for _, label in keys],
         [(name, [methods[k]["val"][m] for m, _ in keys]) for k, name, _ in OUTCOME_METHODS],
         [c for *_, c in OUTCOME_METHODS], 1.1)
    a.axhline(base, color=MISS_REF, ls="--", lw=1.8, zorder=2, label=f'"Sempre erro" (acurácia {br(base)})')
    a.set_title(f"Na validação ({n} arremessos, {pct(1 - base)} de acertos)", loc="left", fontsize=15,
                color=INK, pad=14)
    a.legend(loc="upper left", ncols=2, frameon=False, fontsize=11)

    fg = methods["GBM"]["fg_by_game"]
    games = list(fg)
    labels = [g.replace("LPB1_Jogo", "Jogo ") + f"\n({fg[g][2]} arrem.)" for g in games]
    series = [("Real", [fg[g][0] for g in games])] + [
        (name, [methods[k]["fg_by_game"][g][1] for g in games]) for k, name, _ in FG_METHODS]
    width = 0.8 / len(series)
    for i, ((name, values), color) in enumerate(zip(series, [INK] + [c for *_, c in FG_METHODS])):
        xs = [g + (i - (len(series) - 1) / 2) * width for g in range(len(games))]
        b.bar(xs, values, width * 0.9, color=color, label=name, zorder=3, alpha=0.85 if name == "Real" else 1)
        for x, v in zip(xs, values):
            b.text(x, v + 0.012, pct(v), ha="center", va="bottom", fontsize=10, color=MUTED)
    b.set_xticks(range(len(games)), labels, fontsize=12, color=INK)
    b.tick_params(axis="x", length=0)
    b.set_ylim(0, 1.0)
    b.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: pct(v)))
    b.grid(axis="y", color=GRID, zorder=0)
    b.set_title("Aproveitamento (FG%) por jogo: real × previsto", loc="left", fontsize=15, color=INK, pad=14)
    b.legend(loc="upper left", ncols=2, frameon=False, fontsize=11)
    fig.text(0.01, 0.015, "Validação em 4 jogos nunca vistos no treino (LPB1 Jogos 4, 11, 12, 16). Incertos fora; "
             "o mesmo arremesso em dois tracks conta uma vez. Limiares das regras escolhidos só no treino; "
             "GBM com limiar 0,5. Regra da rede: movimento dos pixels da rede abaixo do aro (Pedro).", fontsize=10.5, color=MUTED)
    fig.tight_layout(rect=(0, 0.04, 1, 0.94))
    fig.savefig(out, dpi=104)
    plt.close(fig)


def fig_outcome_matrix(report, out: Path):
    methods = report["methods"]
    n = methods["GBM"]["val"]["n"]
    fig, axes = plt.subplots(1, 2, figsize=(17, 7.5))
    fig.suptitle(f"Matriz de confusão do resultado: {n} arremessos de validação", x=0.02, ha="left",
                 fontsize=19, fontweight="bold", color=INK)
    for ax, (key, title) in zip(axes, (("regra da rede", "Regra da rede (baseline)"), ("GBM", "GBM bola + rede + fluxo"))):
        v = methods[key]["val"]
        (tn, fp), (fn, tp) = v["confusion"]
        matrix(ax, title, [[(tp, "acertos vistos"), (fn, "acertos perdidos")],
                           [(fp, "erros vistos como acerto"), (tn, "erros vistos")]], "")
        matrix_axes(ax, ["Previu cesta", "Previu erro"], ["Foi cesta", "Errou"])
        ax.text(0.98, -0.3, f"Acurácia {br(v['accuracy'])}  ·  Precisão {br(v['precision_make'])}  ·  "
                f"Recall {br(v['recall_make'])}  ·  F1 {br(v['f1_make'])}", ha="center", va="center",
                fontsize=13, color=INK)
    fig.text(0.02, 0.02, "Linha = o que aconteceu (anotado à mão); coluna = o que o método previu. "
             "\"Sempre erro\" acertaria 33 de 51 (acurácia 0,65).", fontsize=10.5, color=MUTED)
    fig.tight_layout(rect=(0, 0.04, 1, 0.93))
    fig.savefig(out, dpi=104)
    plt.close(fig)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dir", type=Path, default=Path("outputs/shooting"))
    parser.add_argument("--v2", default="eval_v2_4val.json")
    parser.add_argument("--v3", default="eval_v3_4val.json")
    parser.add_argument("--v3-refractory", default="eval_v3_refratario_4val.json")
    parser.add_argument("--outcome", default="eval_outcome.json")
    args = parser.parse_args()
    load = lambda name: json.loads((args.dir / name).read_text(encoding="utf-8"))
    reports = {"v2": load(args.v2), "v3": load(args.v3), "v3r": load(args.v3_refractory)}
    fig_detection(reports, args.dir / "AAresultados.png")
    fig_detection_matrix(reports, args.dir / "AAmatriz_confusao.png")
    outcome = load(args.outcome)
    fig_outcome(outcome, args.dir / "AAacerto_resultados.png")
    fig_outcome_matrix(outcome, args.dir / "AAacerto_matriz.png")
    print(f"[*] figuras em {args.dir}/AA*.png")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
