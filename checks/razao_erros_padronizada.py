"""051: razao de erros padronizada por pose e tamanho do rosto (rank-1 medio por identidade), para o criterio dos
quatro quintos. Mesmas celulas (quartil de yaw x quartil de altura do rosto), mesmos pesos (distribuicao conjunta
dos frames dos dois grupos) e mesmo bootstrap por identidade (B=2000, separado por grupo, seed 0) do 049.

Taxa padronizada do grupo g: soma_c w_c * r_g[c] / soma_c w_c, so nas celulas com os dois grupos presentes
(as mesmas do std_diff do group_diff), r_g[c] = media das taxas das identidades de g na celula c.
Razao padronizada = (1 - taxa_pad_b) / (1 - taxa_pad_a). Confere: taxa_pad_a - taxa_pad_b = d_std_ident do 049.
Classe: relevante (IC inteiro > 1,25) | nao_relevante (IC dentro de [0,80; 1,25]) | inconclusivo |
base<1% (erro padronizado de algum grupo < 1%).

Le so; escreve na pasta --out (nova).
"""
import argparse
import importlib.util
import os
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, "/home/adsouza/pipelineV2/model-benchmark")
import group_diff as gd  # noqa: E402

spec = importlib.util.spec_from_file_location("p049", "/home/adsouza/pipelineV2/checks/diferenca_padronizada_identidade.py")
p049 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(p049)

AV, OUT40, MODELS, ESQUEMAS, PARES = p049.AV, p049.OUT40, p049.MODELS, p049.ESQUEMAS, p049.PAREs
R049 = f"{AV}/diferencas_049/t1/diferencas_identidade.csv"


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def taxa_pad(ra, rb, w):
    ok = ~(np.isnan(ra) | np.isnan(rb))
    ww = w * ok
    s = ww.sum(-1)
    return (np.where(ok, ra, 0.0) * ww).sum(-1) / s, (np.where(ok, rb, 0.0) * ww).sum(-1) / s


def classe(e_a, e_b, lo, hi):
    if min(e_a, e_b) < 0.01:
        return "base<1%"
    if lo > 1.25:
        return "relevante"
    if lo >= 0.8 and hi <= 1.25:
        return "nao_relevante"
    return "inconclusivo"


def comparar(sub, a, b, n_cells, B, batch, rng):
    pair = sub[sub.race.isin([a, b])]
    w = np.bincount(pair.cell.to_numpy(), minlength=n_cells) / len(pair)
    P, BT = {}, {}
    for g in (a, b):
        s = pair[pair.race == g]
        h, t = gd.per_identity(s, n_cells)
        P[g] = p049.taxas(h, t)
        BT[g] = p049.boot(h, t, B, batch, rng)
    ta, tb = taxa_pad(P[a][1], P[b][1], w)
    bta, btb = taxa_pad(BT[a][1], BT[b][1], w)
    rz = (1 - btb) / np.maximum(1 - bta, 1e-9)
    r = {"r1_pad_a": float(ta), "r1_pad_b": float(tb), "erro_pad_a": float(1 - ta), "erro_pad_b": float(1 - tb),
         "d_std_ident": float(ta - tb),
         "razao_pad": float((1 - tb) / max(1 - ta, 1e-9))}
    r["razao_pad_lo"], r["razao_pad_hi"] = np.percentile(rz, [2.5, 97.5])
    r["classe"] = classe(r["erro_pad_a"], r["erro_pad_b"], r["razao_pad_lo"], r["razao_pad_hi"])
    return r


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
    log(f"frames {len(q)}")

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
                for ga, gb in PARES:
                    r = comparar(sub, ga, gb, n_cells, a.boot, 100, rng)
                    r.update(modelo=m, esquema=esq, estrato=est, contraste=f"{ga}-{gb}")
                    rows.append(r)
                    print(f"{m:<14} {esq:<12} {est:<6} {ga}-{gb:<6} | erro pad {r['erro_pad_a']:.4f} x "
                          f"{r['erro_pad_b']:.4f} | razao pad {r['razao_pad']:.3f} [{r['razao_pad_lo']:.3f},"
                          f"{r['razao_pad_hi']:.3f}] | {r['classe']}", flush=True)
        log(f"{m} ok")

    R = pd.DataFrame(rows)
    if os.path.exists(R049):
        o = pd.read_csv(R049)[["modelo", "esquema", "estrato", "contraste", "d_std_ident", "razao_erro_ident"]]
        R = R.merge(o.rename(columns={"d_std_ident": "d_std_ident_049", "razao_erro_ident": "razao_sem_pad_049"}),
                    on=["modelo", "esquema", "estrato", "contraste"], how="left")
        print(f"\n=== conferencia: max |d_std_ident - 049| = {np.abs(R.d_std_ident - R.d_std_ident_049).max():.6f} "
              f"({R.d_std_ident_049.notna().sum()} linhas)")
    R.to_csv(f"{a.out}/razao_padronizada.csv", index=False)

    R["rz"] = R.apply(lambda r: f"{r.razao_pad:.2f} [{r.razao_pad_lo:.2f},{r.razao_pad_hi:.2f}]", axis=1)
    for c in ("BRANCA-PARDA", "BRANCA-PRETA"):
        v = R[R.contraste == c]
        print(f"\n=== {c}: razao de erros padronizada [IC95]")
        print(v.pivot_table(index=["esquema", "estrato"], columns="modelo", values="rz", aggfunc="first").to_string())
        print(f"\n{c}: classe (quatro quintos)")
        print(v.pivot_table(index=["esquema", "estrato"], columns="modelo", values="classe", aggfunc="first")
              .to_string())
        if "razao_sem_pad_049" in v:
            print(f"\n{c}: razao sem padronizar (049)")
            print(v.pivot_table(index=["esquema", "estrato"], columns="modelo", values="razao_sem_pad_049",
                                aggfunc="first").round(2).to_string())


if __name__ == "__main__":
    main()
