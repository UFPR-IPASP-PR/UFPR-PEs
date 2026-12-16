"""058: separa o efeito do estimador do efeito da padronizacao na metrica padronizada do 049/051.

Por grupo g, em cada estrato:
  A = rank-1 medio por identidade (bruto; o "All" das tabelas)
  B = sum_c w_g[c] * media_por_identidade_na_celula_g[c], com w_g = distribuicao de frames do PROPRIO grupo (muda so o estimador)
  C = sum_c w_par[c] * media_por_identidade_na_celula_g[c], com w_par = distribuicao conjunta dos dois grupos (o padronizado do 049/051)
  F = rank-1 por frame (referencia; = sum_c w_g[c] * taxa_frame_celula_g[c])
A-B = efeito do estimador; B-C = efeito da padronizacao. Diferencas e razoes de erro entre grupos para A, B, C.
Mesmas celulas do 049 (gd.add_cells por estrato, todos os grupos). So estimativas pontuais. So leitura.
"""
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, "/home/adsouza/pipelineV2/model-benchmark")
import group_diff as gd  # noqa: E402

AV = "/nobackup3/face_rec_pep/UFPR_PEs/aval_v2_completa"
OUT40 = f"{AV}/output"
MODELS = ["adaface", "lvface", "kprpe", "curricularface", "elasticface", "magface", "topofr"]
ESQUEMAS = {"cs": "estratos_cs.npz", "fiqaq_tercis": "estratos_fiqaq_tercis.npz", "fiqaq_2075": "estratos_fiqaq_2075.npz"}
PARES = [("BRANCA", "PARDA"), ("BRANCA", "PRETA")]
np.seterr(all="ignore")


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def grupo(s, n_cells):
    h, t = gd.per_identity(s, n_cells)
    r_id = np.where(t > 0, h / np.maximum(t, 1), np.nan)
    ident_cel = np.nanmean(r_id, axis=0)
    w_g = np.bincount(s.cell.to_numpy(), minlength=n_cells) / len(s)
    ok = ~np.isnan(ident_cel)
    A = float((h.sum(1) / t.sum(1)).mean())
    B = float((ident_cel[ok] * w_g[ok]).sum() / w_g[ok].sum())
    F = float(h.sum() / t.sum())
    return ident_cel, A, B, F


def main():
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 40)
    pd.set_option("display.max_rows", 500)
    q = pd.read_parquet(f"{AV}/data/queries.parquet", columns=["key", "PID", "DS_COR_RACA", "y1", "y2"] + gd.LM_COLS)
    q["race"] = q.DS_COR_RACA.map(gd.nfc_upper)
    lm = q[gd.LM_COLS].to_numpy(np.float64).reshape(-1, 5, 2)
    left, right, nose = lm[:, 0], lm[:, 1], lm[:, 2]
    axis = right - left
    mid = (left + right) / 2
    q["yaw"] = np.abs(((nose - mid) * axis).sum(1) / np.maximum((axis * axis).sum(1), 1e-9))
    q["face_h"] = q["y2"] - q["y1"]
    q = q[["key", "PID", "race", "yaw", "face_h"]].set_index("key")
    for e, f in ESQUEMAS.items():
        s = np.load(f"{OUT40}/{f}")
        q[e] = pd.Series(s["estrato"].astype(str), index=s["keys"].astype(str))
    log(f"frames {len(q)}")

    rows = []
    for m in MODELS:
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
                for ga, gb in PARES:
                    pair = sub[sub.race.isin([ga, gb])]
                    w = np.bincount(pair.cell.to_numpy(), minlength=n_cells) / len(pair)
                    v, ics = {}, {}
                    for g in (ga, gb):
                        ics[g], A, B, F = grupo(pair[pair.race == g], n_cells)
                        v[g] = dict(A=A, B=B, F=F)
                    ok = ~(np.isnan(ics[ga]) | np.isnan(ics[gb]))  # mesma mascara conjunta do gd.std_diff no 049
                    for g in (ga, gb):
                        v[g]["C"] = float((ics[g][ok] * w[ok]).sum() / w[ok].sum())
                    r = dict(modelo=m, esquema=esq, estrato=est, contraste=f"{ga}-{gb}")
                    for k in "ABCF":
                        r[f"{k}_a"], r[f"{k}_b"] = v[ga][k], v[gb][k]
                        r[f"d_{k}"] = 100 * (v[ga][k] - v[gb][k])
                        r[f"razao_{k}"] = (1 - v[gb][k]) / max(1 - v[ga][k], 1e-9)
                    rows.append(r)
        log(f"{m} ok")

    R = pd.DataFrame(rows)
    print("\n=== 1. diferenca em p.p. (grupo a - grupo b): A bruto, B so estimador, C estimador + padronizacao, F por frame")
    print(R[["modelo", "esquema", "estrato", "contraste", "d_A", "d_B", "d_C", "d_F"]].round(2).to_string(index=False))
    print("\n=== 2. razao de erros (b/a) para A, B, C")
    print(R[["modelo", "esquema", "estrato", "contraste", "razao_A", "razao_B", "razao_C"]].round(3).to_string(index=False))
    print("\n=== 3. erro (1 - rank-1) por grupo, Branca-Parda, cs all")
    x = R[(R.esquema == "cs") & (R.estrato == "all") & (R.contraste == "BRANCA-PARDA")].copy()
    for k in "ABCF":
        x[f"erro_{k}_a"], x[f"erro_{k}_b"] = 1 - x[f"{k}_a"], 1 - x[f"{k}_b"]
    print(x[["modelo"] + [f"erro_{k}_{g}" for k in "ABCF" for g in "ab"]].round(4).to_string(index=False))
    print("\n=== 4. resumo: parcela da reducao A->C atribuivel ao estimador (A->B) e a padronizacao (B->C), Branca-Parda")
    y = R[R.contraste == "BRANCA-PARDA"].copy()
    tot = y.d_A - y.d_C
    y["frac_estimador"] = np.where(tot.abs() > 1e-6, (y.d_A - y.d_B) / tot, np.nan)
    y["frac_padronizacao"] = np.where(tot.abs() > 1e-6, (y.d_B - y.d_C) / tot, np.nan)
    print(y[["modelo", "esquema", "estrato", "d_A", "d_B", "d_C", "frac_estimador", "frac_padronizacao"]].round(2).to_string(index=False))
    print("\ncontrole: C deve repetir o d_std_ident do 049 (ex.: AdaFace cs all Branca-Parda = 4.4 p.p.)")
    print("\n058_decomposicao_padronizacao done")


if __name__ == "__main__":
    main()
