"""049: diferencas entre grupos com a metrica primaria do paper (rank-1 medio por identidade), inclusive na versao
padronizada por pose e tamanho do rosto.

No group_diff (040) a diferenca padronizada usa, em cada celula (quartil de yaw x quartil de altura do rosto), a taxa
somando os frames de todas as identidades (ponderada por frame); so o bootstrap e por identidade. Aqui, em cada celula,
a taxa e a media das taxas das identidades presentes na celula; as celulas sao ponderadas pela mesma distribuicao
conjunta (frames dos dois grupos) do group_diff. Mesmas celulas, mesmo bootstrap por identidade (B=2000, separado por
grupo, intervalo percentil). Reporta tambem a versao por frame (deve repetir o 040), a razao de erros e os p-valores
bilaterais com Holm (contraste primario Branca-Parda, familia = 7 modelos em cada estrato) e BH (o resto).

Le so; escreve na pasta --out (nova).
"""
import argparse
import os
import sys
import time
import warnings

import numpy as np
import pandas as pd

sys.path.insert(0, "/home/adsouza/pipelineV2/model-benchmark")
import group_diff as gd  # noqa: E402

AV = "/nobackup3/face_rec_pep/UFPR_PEs/aval_v2_completa"
OUT40 = f"{AV}/output"
MODELS = ["adaface", "lvface", "kprpe", "curricularface", "elasticface", "magface", "topofr"]
ESQUEMAS = {"cs": "estratos_cs.npz", "fiqaq_tercis": "estratos_fiqaq_tercis.npz", "fiqaq_2075": "estratos_fiqaq_2075.npz"}
PAREs = [("BRANCA", "PARDA"), ("BRANCA", "PRETA")]
warnings.filterwarnings("ignore", category=RuntimeWarning)


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def taxas(h, t):
    """h, t: (..., n_ids, n_cells) -> frame-pooled por celula, media por identidade por celula, ident geral, frame geral."""
    hs, ts = h.sum(-2), t.sum(-2)
    frame_cel = np.where(ts > 0, hs / np.maximum(ts, 1), np.nan)
    r_id = np.where(t > 0, h / np.maximum(t, 1), np.nan)
    ident_cel = np.nanmean(r_id, axis=-2)
    ident = (h.sum(-1) / t.sum(-1)).mean(-1)
    frame = hs.sum(-1) / ts.sum(-1)
    return frame_cel, ident_cel, ident, frame


def boot(h, t, B, batch, rng):
    out = [[], [], [], []]
    feito = 0
    while feito < B:
        b = min(batch, B - feito)
        idx = rng.integers(0, len(h), size=(b, len(h)))
        for lst, v in zip(out, taxas(h[idx], t[idx])):
            lst.append(v)
        feito += b
    return [np.concatenate(x) for x in out]


def p_bilateral(d):
    B = len(d)
    lo = (np.sum(d <= 0) + 1) / (B + 1)
    hi = (np.sum(d >= 0) + 1) / (B + 1)
    return float(min(1.0, 2 * min(lo, hi)))


def comparar(sub, a, b, n_cells, B, batch, rng):
    pair = sub[sub.race.isin([a, b])]
    w = np.bincount(pair.cell.to_numpy(), minlength=n_cells) / len(pair)
    P, BT, N = {}, {}, {}
    for g in (a, b):
        s = pair[pair.race == g]
        h, t = gd.per_identity(s, n_cells)
        P[g] = taxas(h, t)
        BT[g] = boot(h, t, B, batch, rng)
        N[g] = (len(h), len(s))
    r = {"ids_a": N[a][0], "frames_a": N[a][1], "ids_b": N[b][0], "frames_b": N[b][1],
         "r1_ident_a": P[a][2], "r1_ident_b": P[b][2], "r1_frame_a": P[a][3], "r1_frame_b": P[b][3]}
    for nome, k in (("ident", 2), ("frame", 3)):
        d = BT[a][k] - BT[b][k]
        r[f"d_{nome}"] = P[a][k] - P[b][k]
        r[f"d_{nome}_lo"], r[f"d_{nome}_hi"] = np.percentile(d, [2.5, 97.5])
        r[f"p_{nome}"] = p_bilateral(d)
    for nome, k in (("std_frame", 0), ("std_ident", 1)):
        d = gd.std_diff(BT[a][k], BT[b][k], w)
        r[f"d_{nome}"] = float(gd.std_diff(P[a][k], P[b][k], w))
        r[f"d_{nome}_lo"], r[f"d_{nome}_hi"] = np.percentile(d, [2.5, 97.5])
        r[f"p_{nome}"] = p_bilateral(d)
    ra = (1 - BT[b][2]) / np.maximum(1 - BT[a][2], 1e-9)
    r["razao_erro_ident"] = (1 - P[b][2]) / max(1 - P[a][2], 1e-9)
    r["razao_erro_ident_lo"], r["razao_erro_ident_hi"] = np.percentile(ra, [2.5, 97.5])
    return r


def holm(p):
    p = np.asarray(p, float)
    o = np.argsort(p)
    adj = np.empty_like(p)
    m = len(p)
    run = 0.0
    for i, j in enumerate(o):
        run = max(run, (m - i) * p[j])
        adj[j] = min(1.0, run)
    return adj


def bh(p):
    p = np.asarray(p, float)
    m = len(p)
    o = np.argsort(p)
    adj = np.empty_like(p)
    run = 1.0
    for i in range(m - 1, -1, -1):
        j = o[i]
        run = min(run, p[j] * m / (i + 1))
        adj[j] = run
    return adj


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--boot", type=int, default=2000)
    ap.add_argument("--models", nargs="+", default=MODELS)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=False)
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 40)
    pd.set_option("display.max_rows", 500)

    q = pd.read_parquet(f"{AV}/data/queries.parquet", columns=["key", "PID", "DS_COR_RACA", "y1", "y2"] + gd.LM_COLS)
    q["race"] = q.DS_COR_RACA.map(gd.nfc_upper)
    lm = q[gd.LM_COLS].to_numpy(np.float64).reshape(-1, 5, 2)
    left, right, nose = lm[:, 0], lm[:, 1], lm[:, 2]
    axis = right - left
    q["yaw"] = np.abs(((nose - (left + right) / 2) * axis).sum(1) / np.maximum((axis * axis).sum(1), 1e-9))
    q["face_h"] = q.y2 - q.y1
    q = q[["key", "PID", "race", "yaw", "face_h"]].set_index("key")
    for e, f in ESQUEMAS.items():
        s = np.load(f"{OUT40}/{f}")
        q[e] = pd.Series(s["estrato"].astype(str), index=s["keys"].astype(str))
    log(f"frames {len(q)} | sem estrato: {q[list(ESQUEMAS)].isna().sum().to_dict()}")

    rows = []
    rng = np.random.default_rng(0)
    for m in a.models:
        pf = np.load(f"{OUT40}/cs/perframe_{m}.npz")
        q["hit"] = pd.Series(pf["hit"], index=pf["keys"].astype(str)).reindex(q.index)
        assert q.hit.notna().all(), m
        q["hit"] = q.hit.astype(bool)
        for esq in ESQUEMAS:
            for est in ("all", "easy", "medium", "hard"):
                if est == "all" and esq != "cs":
                    continue
                base = q if est == "all" else q[q[esq] == est]
                sub, n_cells = gd.add_cells(base.reset_index())
                for ga, gb in PAREs:
                    r = comparar(sub, ga, gb, n_cells, a.boot, 100, rng)
                    r.update(modelo=m, esquema=esq, estrato=est, contraste=f"{ga}-{gb}")
                    rows.append(r)
                    print(f"{m:<14} {esq:<12} {est:<6} {ga}-{gb:<6} | ident {r['d_ident']:+.4f} "
                          f"[{r['d_ident_lo']:+.4f},{r['d_ident_hi']:+.4f}] | std_ident {r['d_std_ident']:+.4f} "
                          f"[{r['d_std_ident_lo']:+.4f},{r['d_std_ident_hi']:+.4f}] | std_frame {r['d_std_frame']:+.4f} "
                          f"| razao erro {r['razao_erro_ident']:.3f} [{r['razao_erro_ident_lo']:.3f},"
                          f"{r['razao_erro_ident_hi']:.3f}]", flush=True)
        log(f"{m} ok")

    R = pd.DataFrame(rows)
    prim = R.contraste == "BRANCA-PARDA"
    R["p_std_ident_holm"] = np.nan
    for (esq, est), idx in R[prim].groupby(["esquema", "estrato"]).groups.items():
        R.loc[idx, "p_std_ident_holm"] = holm(R.loc[idx, "p_std_ident"])
    R["p_std_ident_bh"] = np.nan
    R.loc[~prim, "p_std_ident_bh"] = bh(R.loc[~prim, "p_std_ident"])
    R.to_csv(f"{a.out}/diferencas_identidade.csv", index=False)

    print("\n=== conferencia: d_std_frame deve repetir o 'pose+size' do group_diff do 040")
    for esq in ESQUEMAS:
        f = f"{OUT40}/{esq}/group_diff_analysis.csv"
        if os.path.exists(f):
            g = pd.read_csv(f)
            g = g[g.comparison == "BRANCA-PARDA"][["model", "stratum", "d_std"]].rename(columns={"model": "modelo",
                                                                                                 "stratum": "estrato"})
            c = R[(R.esquema == esq) & prim].merge(g, on=["modelo", "estrato"])
            print(f"{esq}: max |d_std_frame - d_std_040| = {np.abs(c.d_std_frame - c.d_std).max():.5f} ({len(c)} linhas)")

    print("\n=== Branca-Parda, padronizado por identidade (Holm entre os 7 modelos em cada estrato)")
    v = R[prim]
    print(v.pivot_table(index=["esquema", "estrato"], columns="modelo", values="d_std_ident", aggfunc="first")
          .round(4).to_string())
    print("\np Holm")
    print(v.pivot_table(index=["esquema", "estrato"], columns="modelo", values="p_std_ident_holm", aggfunc="first")
          .round(4).to_string())
    print("\nrazao de erros (Parda/Branca), por identidade, sem padronizar")
    print(v.pivot_table(index=["esquema", "estrato"], columns="modelo", values="razao_erro_ident", aggfunc="first")
          .round(3).to_string())
    print("\n=== Branca-Preta, padronizado por identidade (p BH)")
    w = R[~prim]
    print(w.pivot_table(index=["esquema", "estrato"], columns="modelo", values=["d_std_ident", "p_std_ident_bh"],
                        aggfunc="first").round(4).to_string())


if __name__ == "__main__":
    main()
