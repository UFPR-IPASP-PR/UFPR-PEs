"""054: refaz F2, F3 (forest) e F4 (funil) do 052 com layout corrigido.

F2/F3: grade 3x3 (linhas = esquema de estratos, colunas = estratos), eixo x comum a todos os paineis (F2 em escala
log), marcador cheio = relevante pelos quatro quintos (IC inteiro > 1,25), vazio = nao relevante ou inconclusivo
(so F2). F4: sem rotulos no fim das linhas. Le os csv do 046/049/051; escreve na pasta --out (nova).
"""
import argparse
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.ticker import FixedLocator, NullLocator  # noqa: E402

AV = "/nobackup3/face_rec_pep/UFPR_PEs/aval_v2_completa"
R049 = f"{AV}/diferencas_049/t1/diferencas_identidade.csv"
R051 = f"{AV}/razao_padronizada_051/t1/razao_padronizada.csv"
B5 = f"{AV}/revisao_046/B5_funil_por_grupo.csv"
MODELS = ["kprpe", "adaface", "topofr", "lvface", "magface", "curricularface", "elasticface"]
NOME = {"kprpe": "KP-RPE", "adaface": "AdaFace", "topofr": "TopoFR", "lvface": "LVFace", "magface": "MagFace",
        "curricularface": "CurricularFace", "elasticface": "ElasticFace"}
GRADE = [("cs", "Difficulty", ["all", "medium", "hard"]),
         ("fiqaq_tercis", "CLIB-FIQA tertiles", ["easy", "medium", "hard"]),
         ("fiqaq_2075", "CLIB-FIQA 20/75", ["easy", "medium", "hard"])]
COR = ["#2a78d6", "#eb6834", "#1baf7a"]
MARC = ["o", "s", "^"]
INK, INK2, GRID = "#1f1f1f", "#5c5c5c", "#e4e4e4"


def estilo():
    plt.rcParams.update({"font.size": 8, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
                         "ytick.color": INK2, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
                         "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
                         "savefig.dpi": 300, "pdf.fonttype": 42, "lines.linewidth": 1.6})


def forest(R, col, lo, hi, esc, xlab, refs, logx, xlim, ticks, relevante, nome, out):
    fig, axs = plt.subplots(3, 3, figsize=(7.16, 6.2), sharex=True, sharey=True)
    y = np.arange(len(MODELS))[::-1]
    for i, (esq, nesq, ests) in enumerate(GRADE):
        for j, est in enumerate(ests):
            ax = axs[i, j]
            d = R[(R.esquema == esq) & (R.estrato == est)].set_index("modelo").reindex(MODELS)
            for r, ls in refs:
                ax.axvline(r, color=INK2 if ls == "-" else "#9a9a9a", lw=0.8, ls=ls, zorder=0)
            x, xl, xh = d[col] * esc, d[lo] * esc, d[hi] * esc
            ax.hlines(y, xl, xh, color=COR[0], lw=1.4)
            rel = relevante(d) if relevante else np.ones(len(d), bool)
            ax.scatter(x[rel], y[rel], s=22, color=COR[0], zorder=3)
            ax.scatter(x[~rel], y[~rel], s=22, facecolor="white", edgecolor=COR[0], lw=1.2, zorder=3)
            ax.set_title(f"{nesq} — {est}", fontsize=7.5, color=INK)
            ax.grid(axis="y", visible=False)
            if logx:
                ax.set_xscale("log")
            ax.set_xlim(*xlim)
            ax.xaxis.set_major_locator(FixedLocator(ticks))
            ax.xaxis.set_minor_locator(NullLocator())
            ax.set_xticklabels([f"{t:g}" for t in ticks], fontsize=7)
    axs[0, 0].set_yticks(y)
    axs[0, 0].set_yticklabels([NOME[m] for m in MODELS])
    fig.supxlabel(xlab, fontsize=8)
    fig.tight_layout()
    fig.savefig(f"{out}/{nome}.pdf")
    fig.savefig(f"{out}/{nome}.png")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=False)
    estilo()

    R = pd.read_csv(R051)
    R = R[R.contraste == "BRANCA-PARDA"]
    forest(R, "razao_pad", "razao_pad_lo", "razao_pad_hi", 1,
           "Standardized error ratio, Parda / White (log scale); filled: relevant (95% CI above 1.25)",
           [(1.0, "-"), (0.8, "--"), (1.25, "--")], True, (0.75, 2.5), [0.8, 1, 1.25, 1.5, 2, 2.5],
           lambda d: (d.razao_pad_lo > 1.25).to_numpy(), "F2_forest_razao", a.out)
    D = pd.read_csv(R049)
    D = D[D.contraste == "BRANCA-PARDA"]
    forest(D, "d_std_ident", "d_std_ident_lo", "d_std_ident_hi", 100,
           "Standardized difference in identity-averaged rank-1, White − Parda (p.p.)",
           [(0.0, "-")], False, (-0.5, 13.5), [0, 2, 4, 6, 8, 10, 12], None, "F3_forest_diferenca", a.out)

    b5 = pd.read_csv(B5)
    if "grupo" not in b5.columns:
        b5 = b5.set_index(b5.columns[0]).T.reset_index().rename(columns={"index": "grupo"})
    b5 = b5.set_index("grupo")
    etapas = [("pids_catalogo", "Catalogued"), ("pids_com_par", "With a video"),
              ("pids_com_aceito", "With an accepted pair"), ("pids_com_selected", "With selected frames")]
    fr = pd.DataFrame({lab: b5[c].astype(float) / b5["pids_catalogo"].astype(float) for c, lab in etapas})
    fig, ax = plt.subplots(figsize=(3.5, 2.5))
    x = np.arange(len(etapas))
    for i, (g, ng) in enumerate([("BRANCA", "White"), ("PARDA", "Parda"), ("PRETA", "Black")]):
        ax.plot(x, fr.loc[g], color=COR[i], marker=MARC[i], ms=4, label=ng)
    ax.set_xticks(x)
    ax.set_xticklabels(["Catalogued", "With a\nvideo", "With an\naccepted pair", "With selected\nframes"], fontsize=7)
    ax.set_ylabel("Share of catalogued identities")
    ax.set_ylim(0, 1.05)
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(f"{a.out}/F4_funil.pdf")
    fig.savefig(f"{a.out}/F4_funil.png")
    plt.close(fig)
    print("funil (fracao do catalogo):")
    print(fr.round(3).to_string())
    print("arquivos:", sorted(os.listdir(a.out)))


if __name__ == "__main__":
    main()
