"""052: tabelas e figuras que faltam no paper (pre-validacao).

  T1  rank-1 e rank-5 por identidade (media das identidades) e por frame, por modelo x esquema x estrato x grupo,
      com IC95 do bootstrap por identidade (B=2000; sorteio de identidades dentro do grupo, ou entre todas em "todos")
  T2  rank-1 por identidade em faixas (decis) do CLIB-FIQA, por modelo, todos os grupos e Branca/Parda/Preta, com IC95
  F1  rank-1 por identidade x faixa de CLIB-FIQA, uma curva por modelo (rotulo direto e marcador por modelo)
  F2  forest: razao de erros padronizada Parda/Branca (051) por modelo e estrato, linhas em 0,80 / 1 / 1,25
  F3  forest: diferenca padronizada por identidade Branca-Parda em p.p. (049)
  F4  funil por grupo: catalogo -> com par -> com par aceito -> com frame selecionado (fracao do catalogo) (046 B5)
  F5  distribuicao do CLIB-FIQA por grupo (Branca, Parda, Preta), com os cortes dos tercis

O rank vem do perframe_openset do 046 (rank do retrato do proprio PID na galeria completa); confere rank==1 contra o
perframe do 040. Le so; escreve na pasta --out (nova).
"""
import argparse
import glob
import os
import sys
import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, "/home/adsouza/pipelineV2/model-benchmark")
import group_diff as gd  # noqa: E402

AV = "/nobackup3/face_rec_pep/UFPR_PEs/aval_v2_completa"
OUT40 = f"{AV}/output"
R046 = f"{AV}/revisao_046"
R049 = f"{AV}/diferencas_049/t1/diferencas_identidade.csv"
R051 = f"{AV}/razao_padronizada_051/t1/razao_padronizada.csv"
MODELS = ["kprpe", "adaface", "topofr", "lvface", "magface", "curricularface", "elasticface"]
NOME = {"kprpe": "KP-RPE", "adaface": "AdaFace", "topofr": "TopoFR", "lvface": "LVFace", "magface": "MagFace",
        "curricularface": "CurricularFace", "elasticface": "ElasticFace"}
ESQUEMAS = {"cs": "estratos_cs.npz", "fiqaq_tercis": "estratos_fiqaq_tercis.npz", "fiqaq_2075": "estratos_fiqaq_2075.npz"}
NOME_ESQ = {"cs": "Difficulty (ArcFace)", "fiqaq_tercis": "CLIB-FIQA tertiles", "fiqaq_2075": "CLIB-FIQA 20/75"}
GRUPOS = ["BRANCA", "PARDA", "PRETA", "AMARELA", "INDÍGENA"]
NOME_G = {"BRANCA": "White", "PARDA": "Parda", "PRETA": "Black", "AMARELA": "Yellow", "INDÍGENA": "Indigenous"}
# paleta categorica validada (light, superficie branca): 7 modelos com marcador e rotulo direto; 3 grupos = 3 primeiros
COR = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6"]
MARC = ["o", "s", "^", "D", "v", "P", "X"]
INK, INK2, GRID = "#1f1f1f", "#5c5c5c", "#e4e4e4"


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def estilo():
    plt.rcParams.update({"font.size": 8, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
                         "ytick.color": INK2, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
                         "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
                         "savefig.dpi": 300, "pdf.fonttype": 42, "lines.linewidth": 1.6})


def boot_media(v, B, rng, batch=200):
    """media e IC95 percentil de v (uma taxa por identidade), sorteando identidades com reposicao."""
    n = len(v)
    if n == 0:
        return np.nan, np.nan, np.nan
    ms = []
    feito = 0
    while feito < B:
        b = min(batch, B - feito)
        ms.append(v[rng.integers(0, n, size=(b, n))].mean(1))
        feito += b
    lo, hi = np.percentile(np.concatenate(ms), [2.5, 97.5])
    return float(v.mean()), float(lo), float(hi)


def por_identidade(pid_codes, x):
    """taxa por identidade de um vetor booleano x, para os codigos de PID dados."""
    s = np.bincount(pid_codes, weights=x.astype(np.float64))
    t = np.bincount(pid_codes)
    ok = t > 0
    return s[ok] / t[ok]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--boot", type=int, default=2000)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=False)
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 40)
    pd.set_option("display.max_rows", 600)
    estilo()
    rng = np.random.default_rng(0)

    q = pd.read_parquet(f"{AV}/data/queries.parquet", columns=["key", "PID", "DS_COR_RACA"]).set_index("key")
    q["race"] = q.DS_COR_RACA.map(gd.nfc_upper)
    for e, f in ESQUEMAS.items():
        s = np.load(f"{OUT40}/{f}")
        q[e] = pd.Series(s["estrato"].astype(str), index=s["keys"].astype(str))
    fz = np.load(f"{AV}/fiqa_scores.npz")
    q["fiqa"] = pd.Series(fz["embeddings"][:, 0], index=fz["keys"].astype(str))
    log(f"frames {len(q)} | sem fiqa {q.fiqa.isna().sum()} | sem estrato {q[list(ESQUEMAS)].isna().sum().to_dict()}")
    q["pidc"] = pd.factorize(q.PID)[0]
    dec = np.quantile(q.fiqa.dropna(), np.linspace(0, 1, 11))
    q["fbin"] = np.where(q.fiqa.isna(), -1, np.clip(np.searchsorted(dec, q.fiqa.fillna(0), side="right") - 1, 0, 9))
    centro = q.groupby("fbin").fiqa.median()

    T1, T2 = [], []
    for m in MODELS:
        f = sorted(glob.glob(f"{R046}/{m}_t*/perframe_openset_{m}.npz"))[0]
        z = np.load(f, allow_pickle=True)  # gerado pelo 046 (chaves como objeto)
        rank = pd.Series(z["rank"], index=z["keys"].astype(str)).reindex(q.index)
        assert rank.notna().all(), m
        rank = rank.to_numpy()
        pf = np.load(f"{OUT40}/cs/perframe_{m}.npz")
        hit = pd.Series(pf["hit"], index=pf["keys"].astype(str)).reindex(q.index).to_numpy().astype(bool)
        r1, r5 = rank == 1, rank <= 5
        log(f"{m}: rank==1 x perframe 040 divergentes {(r1 != hit).sum()} | {f}")
        for esq in ESQUEMAS:
            for est in ("all", "easy", "medium", "hard"):
                if est == "all" and esq != "cs":
                    continue
                sel_e = np.ones(len(q), bool) if est == "all" else (q[esq] == est).to_numpy()
                for g in ["todos"] + GRUPOS:
                    sel = sel_e if g == "todos" else sel_e & (q.race == g).to_numpy()
                    pc = q.pidc.to_numpy()[sel]
                    row = {"modelo": m, "esquema": esq, "estrato": est, "grupo": g, "frames": int(sel.sum()),
                           "ids": int(len(np.unique(pc)))}
                    for nome, x in (("r1", r1), ("r5", r5)):
                        v = por_identidade(pc, x[sel])
                        row[f"{nome}_ident"], row[f"{nome}_ident_lo"], row[f"{nome}_ident_hi"] = boot_media(v, a.boot, rng)
                        row[f"{nome}_frame"] = float(x[sel].mean()) if sel.any() else np.nan
                    T1.append(row)
        for g in ["todos", "BRANCA", "PARDA", "PRETA"]:
            for b in range(10):
                sel = (q.fbin == b).to_numpy() & (np.ones(len(q), bool) if g == "todos" else (q.race == g).to_numpy())
                v = por_identidade(q.pidc.to_numpy()[sel], r1[sel])
                mu, lo, hi = boot_media(v, a.boot, rng)
                T2.append({"modelo": m, "grupo": g, "faixa": b, "fiqa_mediana": float(centro[b]), "frames": int(sel.sum()),
                           "ids": len(v), "r1_ident": mu, "r1_ident_lo": lo, "r1_ident_hi": hi})
        log(f"{m} ok")
    T1, T2 = pd.DataFrame(T1), pd.DataFrame(T2)
    T1.to_csv(f"{a.out}/T1_rank1_rank5_identidade.csv", index=False)
    T2.to_csv(f"{a.out}/T2_rank1_faixa_fiqa.csv", index=False)

    print("\n=== T1. rank-1 / rank-5 por identidade [IC95], todos os grupos")
    v = T1[T1.grupo == "todos"].copy()
    for nome in ("r1", "r5"):
        v[nome] = v.apply(lambda r: f"{r[nome + '_ident']:.3f} [{r[nome + '_ident_lo']:.3f},{r[nome + '_ident_hi']:.3f}]",
                          axis=1)
        print(f"\n{nome}")
        print(v.pivot_table(index=["esquema", "estrato"], columns="modelo", values=nome, aggfunc="first")
              [MODELS].to_string())
    print("\n=== T1. rank-1 por identidade por grupo (AdaFace e KP-RPE)")
    w = T1[T1.modelo.isin(["adaface", "kprpe"])]
    print(w.pivot_table(index=["esquema", "estrato", "grupo"], columns="modelo",
                        values=["r1_ident", "r5_ident", "ids"], aggfunc="first").round(4).to_string())
    print("\n=== T2. rank-1 por identidade por decil de CLIB-FIQA (todos os grupos)")
    print(T2[T2.grupo == "todos"].pivot_table(index=["faixa", "fiqa_mediana"], columns="modelo", values="r1_ident",
                                              aggfunc="first")[MODELS].round(3).to_string())

    # ---------- F1
    fig, ax = plt.subplots(figsize=(3.5, 2.6))
    t = T2[T2.grupo == "todos"]
    for i, m in enumerate(MODELS):
        d = t[t.modelo == m].sort_values("faixa")
        ax.fill_between(d.fiqa_mediana, d.r1_ident_lo, d.r1_ident_hi, color=COR[i], alpha=0.15, lw=0)
        ax.plot(d.fiqa_mediana, d.r1_ident, color=COR[i], marker=MARC[i], ms=3.5, label=NOME[m])
    ax.set_xlabel("CLIB-FIQA score (decile median)")
    ax.set_ylabel("Identity-averaged rank-1")
    ax.set_ylim(0, 1)
    ax.legend(fontsize=6.5, loc="lower right", ncol=2, handlelength=1.8)
    fig.tight_layout()
    fig.savefig(f"{a.out}/F1_rank1_fiqa.pdf")
    fig.savefig(f"{a.out}/F1_rank1_fiqa.png")
    plt.close(fig)

    # ---------- F2 e F3 (forest)
    linhas = [(e, s) for e in ESQUEMAS for s in ("all", "easy", "medium", "hard")
              if not (e == "cs" and s == "easy") and not (e != "cs" and s == "all")]
    for fonte, col, lo, hi, xlab, ref, nomef in (
            (R051, "razao_pad", "razao_pad_lo", "razao_pad_hi", "Standardized error ratio (Parda / White)",
             (0.8, 1.0, 1.25), "F2_forest_razao"),
            (R049, "d_std_ident", "d_std_ident_lo", "d_std_ident_hi",
             "Standardized difference in identity-averaged rank-1, White − Parda (p.p.)", (0.0,), "F3_forest_diferenca")):
        if not os.path.exists(fonte):
            log(f"falta {fonte}; {nomef} nao gerada")
            continue
        R = pd.read_csv(fonte)
        R = R[R.contraste == "BRANCA-PARDA"]
        esc = 100 if col.startswith("d_") else 1
        fig, axs = plt.subplots(1, len(linhas), figsize=(7.16, 2.9), sharey=True)
        for j, (e, s) in enumerate(linhas):
            ax = axs[j]
            d = R[(R.esquema == e) & (R.estrato == s)].set_index("modelo").reindex(MODELS)
            y = np.arange(len(MODELS))[::-1]
            for r in ref:
                ax.axvline(r, color=INK2 if r in (1.0, 0.0) else "#b0b0b0", lw=0.8, ls="-" if r in (1.0, 0.0) else "--",
                           zorder=0)
            ax.errorbar(d[col] * esc, y, xerr=[(d[col] - d[lo]) * esc, (d[hi] - d[col]) * esc], fmt="o", ms=3.5,
                        color=COR[0], ecolor=COR[0], elinewidth=1.2, capsize=0)
            ax.set_title(f"{NOME_ESQ[e].split(' (')[0]}\n{s}", fontsize=7, color=INK)
            ax.grid(axis="y", visible=False)
            ax.tick_params(axis="x", labelsize=6.5)
        axs[0].set_yticks(np.arange(len(MODELS))[::-1])
        axs[0].set_yticklabels([NOME[m] for m in MODELS])
        fig.supxlabel(xlab, fontsize=8)
        fig.tight_layout()
        fig.savefig(f"{a.out}/{nomef}.pdf")
        fig.savefig(f"{a.out}/{nomef}.png")
        plt.close(fig)

    # ---------- F4 funil
    f5 = glob.glob(f"{R046}/B5_funil_por_grupo.csv") + sorted(glob.glob(f"{R046}/*_t*/B5_funil_por_grupo.csv"))
    if f5:
        b5 = pd.read_csv(f5[0])
        if "grupo" not in b5.columns:
            b5 = b5.set_index(b5.columns[0]).T.reset_index().rename(columns={"index": "grupo"})
        b5 = b5.set_index("grupo")
        etapas = [("pids_catalogo", "Catalogued"), ("pids_com_par", "With a video"),
                  ("pids_com_aceito", "With an accepted pair"), ("pids_com_selected", "With selected frames")]
        print("\n=== F4. funil por grupo (fracao do catalogo)")
        fr = pd.DataFrame({lab: b5[c].astype(float) / b5["pids_catalogo"].astype(float) for c, lab in etapas})
        print(pd.concat([b5[[c for c, _ in etapas]], fr.round(3)], axis=1).to_string())
        fig, ax = plt.subplots(figsize=(3.5, 2.4))
        x = np.arange(len(etapas))
        for i, g in enumerate(["BRANCA", "PARDA", "PRETA"]):
            ax.plot(x, fr.loc[g], color=COR[i], marker=MARC[i], ms=4, label=NOME_G[g])
            ax.annotate(f"{fr.loc[g].iloc[-1]:.2f}", (x[-1], fr.loc[g].iloc[-1]), xytext=(4, 0),
                        textcoords="offset points", fontsize=6.5, color=INK, va="center")
        ax.set_xticks(x)
        ax.set_xticklabels([lab for _, lab in etapas], fontsize=6.5, rotation=12)
        ax.set_ylabel("Share of catalogued identities")
        ax.set_ylim(0, 1.05)
        ax.legend(fontsize=7)
        fig.tight_layout()
        fig.savefig(f"{a.out}/F4_funil.pdf")
        fig.savefig(f"{a.out}/F4_funil.png")
        plt.close(fig)
    else:
        log("B5_funil_por_grupo.csv nao encontrado; F4 nao gerada")

    # ---------- F5 CLIB-FIQA por grupo
    fig, ax = plt.subplots(figsize=(3.5, 2.4))
    bins = np.linspace(q.fiqa.min(), q.fiqa.max(), 61)
    cort = np.quantile(q.fiqa.dropna(), [1 / 3, 2 / 3])
    for c in cort:
        ax.axvline(c, color="#b0b0b0", lw=0.8, ls="--", zorder=0)
    for i, g in enumerate(["BRANCA", "PARDA", "PRETA"]):
        h, _ = np.histogram(q.fiqa[q.race == g].dropna(), bins=bins, density=True)
        ax.plot((bins[1:] + bins[:-1]) / 2, h, color=COR[i], label=f"{NOME_G[g]} (median "
                                                                     f"{q.fiqa[q.race == g].median():.3f})")
    ax.set_xlabel("CLIB-FIQA score")
    ax.set_ylabel("Density of frames")
    ax.legend(fontsize=6.5, loc="upper left")
    fig.tight_layout()
    fig.savefig(f"{a.out}/F5_fiqa_grupo.pdf")
    fig.savefig(f"{a.out}/F5_fiqa_grupo.png")
    plt.close(fig)
    print(f"\ncortes dos tercis do CLIB-FIQA (global): {np.round(cort, 4)} | decis: {np.round(dec, 4)}")
    print("\narquivos:", sorted(os.listdir(a.out)))


if __name__ == "__main__":
    main()
