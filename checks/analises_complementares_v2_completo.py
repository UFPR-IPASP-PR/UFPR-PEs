"""045: analises complementares da avaliacao v2 COMPLETA (040: todos os 3,12 mi frames selected, antes da validacao manual).
Mesmo codigo do 032, trocando as entradas pelas do 039/040; o 2x2 ganha a linha "029" (frames do snapshot de 11/2026).

Uma passada por modelo sobre a galeria v3full inteira (embeddings do 040):
  A. tamanho da galeria: rank-1 com so os PIDs da amostra (~31,7 mil) + distratores
     aleatorios ate 50k, 70k e 104.772; e o 2x2 frames (024 | todos) x galeria
     (PIDs da output_v1val | v3full), que separa o efeito da galeria do efeito dos frames novos
  B. rank-1 por atributo: blur/oclusao/pose/expressao/iluminacao (CLIB-FIQA do 026),
     tamanho do rosto, rostos no frame, ano da eleicao, idade
  C. genero: MASCULINO-FEMININO com a mesma estatistica do group_diff (bootstrap por PID,
     padronizado por pose+tamanho), estratos ArcFace e CLIB-FIQA (tercis v2)
  D. verificacao 1:1 por grupo: limiar global em FMR 1e-3 e 1e-4 (20 impostores aleatorios
     por frame, seed 0); FNMR por grupo e FMR entre impostores do mesmo grupo
Le so; escreve na pasta --out (nova).
"""
import argparse
import gc
import json
import os
import sys
import time

import numpy as np
import pandas as pd

MB = "/home/adsouza/pipelineV2/model-benchmark"
sys.path.insert(0, MB)
from base import load_embeddings  # noqa: E402
import group_diff as gd  # noqa: E402

EV = "/nobackup1/adsouza/v2snap_eval2020"
AV = "/nobackup3/face_rec_pep/UFPR_PEs/aval_v2_completa"
OUT40 = f"{AV}/output"
ANOT = "/nobackup1/adsouza/v2_anotacoes"
DEMO = "/home/adsouza/pipelineV2/construction/politicos_PID_final_with2020.csv"
V1VAL = f"{MB}/output_v1val/adaface_gallery.npz"
MODELS = ["adaface", "lvface", "kprpe", "curricularface", "elasticface", "magface", "topofr"]
ATRIB = ["blur", "occlusion", "pose", "expression", "illumination"]
FMRS = [1e-3, 1e-4]
K_IMP, SEED, CHUNK = 20, 0, 2048
EXCLUIR = {"SEM ROTULO", "NÃO INFORMADO", "NÃO DIVULGÁVEL", ""}


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def estratos(path):
    d = np.load(path)
    return pd.Series(d["estrato"].astype(str), index=d["keys"].astype(str))


def chave(pid, vid, frame):
    return f"{pid}/{vid}/{os.path.splitext(frame)[0]}.png"


def carregar_frames():
    q = pd.read_parquet(f"{AV}/data/queries.parquet")
    q = q.set_index("key")
    q["cs"] = estratos(f"{OUT40}/estratos_cs.npz")
    q["fq"] = estratos(f"{OUT40}/estratos_fiqaq_tercis.npz")
    k024 = {l.strip() for l in open(f"{EV}/data/keys_024.txt") if l.strip()}
    q["de024"] = q.index.isin(k024)
    k029 = {l.strip() for l in open(f"{OUT40}/keys_029.txt") if l.strip()}
    q["de029"] = q.index.isin(k029)
    a = pd.read_parquet(f"{AV}/data/fiqa_atributos.parquet").set_index("key")[ATRIB]
    q = q.join(a)
    demo = pd.read_csv(DEMO, sep=";", dtype=str, usecols=["PID", "DS_GENERO", "DS_COR_RACA", "DT_NASCIMENTO",
                                                          "ANO_ELEICAO"]).drop_duplicates("PID")
    nasc = pd.to_datetime(demo.DT_NASCIMENTO, format="%d/%m/%Y", errors="coerce")
    demo["idade"] = demo.ANO_ELEICAO.astype(float) - nasc.dt.year
    q["idade"] = q.PID.map(demo.set_index("PID").idade)
    q["face_h"] = q.y2 - q.y1
    log(f"frames {len(q)} | com atributos {q[ATRIB[0]].notna().sum()} | de024 {q.de024.sum()} | de029 {q.de029.sum()} | "
        f"sem estrato cs {q.cs.isna().sum()} fq {q.fq.isna().sum()}")
    return q, demo.set_index("PID")


def passada(m, q, demo, v1val_pids):
    g_keys, g_emb, g_st = load_embeddings(f"{OUT40}/{m}_gallery.npz")
    f_keys, f_emb, f_st = load_embeddings(f"{OUT40}/{m}_frames.npz")
    assert g_st.get("model") == f_st.get("model") == m, (g_st.get("model"), f_st.get("model"))
    linha = {p: i for i, p in enumerate(g_keys)}
    assert len(linha) == len(g_keys)
    f_idx = {k: i for i, k in enumerate(f_keys)}
    keys = [k for k in q.index if k in f_idx]
    assert len(keys) == len(q), f"{m}: {len(q) - len(keys)} frames sem embedding"
    emb = f_emb[[f_idx[k] for k in keys]]
    pids = q.loc[keys, "PID"].to_numpy()
    own = np.array([linha[p] for p in pids])
    n_g = len(g_keys)

    # galerias aninhadas: PIDs da amostra + distratores em ordem aleatoria fixa
    isq = np.zeros(n_g, bool)
    isq[np.unique(own)] = True
    dist = np.flatnonzero(~isq)
    pos = np.full(n_g, -1)
    pos[np.random.default_rng(SEED).permutation(dist)] = np.arange(len(dist))
    nq = int(isq.sum())
    tamanhos = [nq] + [t for t in (50000, 70000) if t > nq] + [n_g]
    M = np.zeros((n_g, len(tamanhos) + 1), np.float32)
    for j, t in enumerate(tamanhos):
        M[:, j] = isq | ((pos >= 0) & (pos < t - nq))
    isv = np.array([p in v1val_pids for p in g_keys])
    M[:, -1] = isv

    rng = np.random.default_rng(SEED)
    imp_idx = rng.integers(0, n_g, size=(len(keys), K_IMP))
    col = imp_idx == own[:, None]
    while col.any():
        imp_idx[col] = rng.integers(0, n_g, size=int(col.sum()))
        col = imp_idx == own[:, None]

    s_own = np.empty(len(keys), np.float32)
    ranks = np.empty((len(keys), M.shape[1]), np.int32)
    imp = np.empty((len(keys), K_IMP), np.float32)
    for i in range(0, len(keys), CHUNK):
        sims = emb[i:i + CHUNK] @ g_emb.T
        lin = np.arange(len(sims))
        s = sims[lin, own[i:i + CHUNK]]
        s_own[i:i + CHUNK] = s
        maior = (sims > s[:, None]).astype(np.float32)
        ranks[i:i + CHUNK] = 1 + np.rint(maior @ M).astype(np.int32)
        imp[i:i + CHUNK] = np.take_along_axis(sims, imp_idx[i:i + CHUNK], 1)
    g_pid = np.array(g_keys)[imp_idx]
    return keys, s_own, ranks, tamanhos, imp, g_pid, isv[own]


def r1(x):
    return float(np.mean(x == 1)) if len(x) else np.nan


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--models", nargs="+", default=MODELS)
    ap.add_argument("--boot", type=int, default=2000)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=False)
    q, demo = carregar_frames()
    v1val_pids = set(load_embeddings(V1VAL)[0])
    log(f"PIDs da output_v1val: {len(v1val_pids)}")
    raca_g = demo.DS_COR_RACA.str.strip().str.upper()
    gen_g = demo.DS_GENERO.str.strip().str.upper()

    tab_a, tab_2x2, tab_b, tab_c, tab_d = [], [], [], [], []
    for m in a.models:
        log(f"=== {m}")
        keys, s_own, ranks, tamanhos, imp, g_pid, own_v1 = passada(m, q, demo, v1val_pids)
        d = q.loc[keys].copy()
        d["rank"] = ranks[:, -2]
        d["hit"] = d["rank"] == 1
        pf = np.load(f"{OUT40}/cs/perframe_{m}.npz")
        hp = pd.Series(pf["hit"], index=pf["keys"].astype(str)).reindex(d.index)
        dif = int((hp.to_numpy() != d.hit.to_numpy()).sum())
        log(f"conferencia com perframe do 040: {dif} frames divergentes de {len(d)}")

        # A. tamanho da galeria
        for j, t in enumerate(tamanhos):
            row = {"modelo": m, "galeria": t, "geral": r1(ranks[:, j])}
            for e in ("easy", "medium", "hard"):
                row[e] = r1(ranks[(d.cs == e).to_numpy(), j])
            tab_a.append(row)
        rv = ranks[:, -1]
        for fr_nome, sel in (("024", d.de024.to_numpy()), ("029", d.de029.to_numpy()),
                             ("todos", np.ones(len(d), bool))):
            for gal, rk in (("v1val", rv), ("v3full", ranks[:, -2])):
                ok = sel & own_v1 if gal == "v1val" else sel
                hard = ok & (d.cs == "hard").to_numpy()
                tab_2x2.append({"modelo": m, "frames": fr_nome, "galeria": gal, "n_hard": int(hard.sum()),
                                "hard_r1": r1(rk[hard]), "geral_r1": r1(rk[ok])})

        # B. atributos
        d["tam_rosto"] = pd.cut(d.face_h, [0, 40, 80, 120, 200, 1e9], labels=["<40", "40-80", "80-120", "120-200", ">=200"])
        d["rostos_no_frame"] = d.n_rostos.clip(upper=5).astype(int).astype(str).replace({"5": "5+"})
        d["faixa_idade"] = pd.cut(d.idade, [0, 30, 40, 50, 60, 70, 200], right=False,
                                  labels=["<30", "30-39", "40-49", "50-59", "60-69", "70+"])
        for fat in ATRIB + ["tam_rosto", "rostos_no_frame", "ANO_ELEICAO", "faixa_idade"]:
            for val, sub in d.groupby(fat, observed=True):
                row = {"modelo": m, "fator": fat, "valor": str(val), "n": len(sub), "pids": sub.PID.nunique(),
                       "r1_geral": float(sub.hit.mean())}
                for e in ("medium", "hard"):
                    s2 = sub[sub.cs == e]
                    row[f"r1_{e}"] = float(s2.hit.mean()) if len(s2) else np.nan
                tab_b.append(row)

        # C. genero (estatistica do group_diff)
        d["race"] = d.DS_GENERO.astype(str).str.strip().str.upper()
        lm = d[gd.LM_COLS].to_numpy(np.float64).reshape(-1, 5, 2)
        eixo = lm[:, 1] - lm[:, 0]
        meio = (lm[:, 0] + lm[:, 1]) / 2
        d["yaw"] = np.abs(((lm[:, 2] - meio) * eixo).sum(1) / np.maximum((eixo * eixo).sum(1), 1e-9))
        base = d.reset_index()[["key", "PID", "race", "yaw", "face_h", "cs", "fq", "hit"]]
        rng = np.random.default_rng(SEED)
        for eixo_nome in ("cs", "fq"):
            for e in ("all", "easy", "medium", "hard"):
                sub = base if e == "all" else base[base[eixo_nome] == e]
                if e == "all" and eixo_nome == "fq":
                    continue
                sub, n_cells = gd.add_cells(sub)
                row = gd.compare(sub, "MASCULINO", "FEMININO", n_cells, a.boot, 100, rng)
                row.update(model=m, stratum=("arcface " if eixo_nome == "cs" else "fiqa ") + e)
                gd.print_row(row)
                tab_c.append(row)

        # D. verificacao 1:1 por grupo
        todos = imp.ravel()
        q_raca = d.DS_COR_RACA.astype(str).str.strip().str.upper().to_numpy()
        q_gen = d.race.to_numpy()
        i_raca = raca_g.reindex(g_pid.ravel()).to_numpy().reshape(g_pid.shape)
        i_gen = gen_g.reindex(g_pid.ravel()).to_numpy().reshape(g_pid.shape)
        for fmr in FMRS:
            thr = float(np.quantile(todos, 1 - fmr))
            for eixo_nome, qg, ig in (("raca", q_raca, i_raca), ("genero", q_gen, i_gen)):
                for grp in sorted(set(qg) - EXCLUIR):
                    sel = qg == grp
                    mesmo = imp[sel][ig[sel] == grp]
                    tab_d.append({"modelo": m, "fmr_alvo": fmr, "limiar": thr, "eixo": eixo_nome, "grupo": grp,
                                  "frames": int(sel.sum()), "pids": int(d.PID[sel].nunique()),
                                  "fnmr": float(np.mean(s_own[sel] < thr)),
                                  "fnmr_hard": float(np.mean(s_own[sel & (d.cs == "hard").to_numpy()] < thr)),
                                  "fmr_mesmo_grupo": float(np.mean(mesmo > thr)) if len(mesmo) else np.nan,
                                  "n_imp_mesmo_grupo": int(len(mesmo)),
                                  "fmr_todos_impostores": float(np.mean(imp[sel].ravel() > thr))})
        del keys, s_own, ranks, imp, g_pid, own_v1, d, base, lm, eixo, meio, todos, q_raca, q_gen, i_raca, i_gen, pf, hp
        gc.collect()
        log(f"{m} ok")

    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 30)
    A = pd.DataFrame(tab_a)
    A.to_csv(f"{a.out}/A_tamanho_galeria.csv", index=False)
    print("\n=== A. rank-1 x tamanho da galeria (estratos ArcFace)")
    print(A.round(4).to_string(index=False))
    A2 = pd.DataFrame(tab_2x2)
    A2.to_csv(f"{a.out}/A_2x2_frames_galeria.csv", index=False)
    print("\n=== A. frames (024|029|todos) x galeria (hard ArcFace); 024 x v1val deve repetir o 024 (adaface 0,4020) e 029 x v3full o 029 (adaface 0,3402)")
    print(A2.round(4).to_string(index=False))
    B = pd.DataFrame(tab_b)
    B.to_csv(f"{a.out}/B_atributos.csv", index=False)
    print("\n=== B. rank-1 por atributo (r1_geral | r1_hard); kprpe e adaface")
    for fat, sub in B[B.modelo.isin(["kprpe", "adaface"])].groupby("fator", sort=False):
        print(f"\n{fat}")
        print(sub.pivot_table(index=["valor"], columns="modelo", values=["n", "r1_geral", "r1_hard"],
                              aggfunc="first").round(4).to_string())
    C = pd.DataFrame(tab_c)
    C.to_csv(f"{a.out}/C_genero.csv", index=False)
    D = pd.DataFrame(tab_d)
    D.to_csv(f"{a.out}/D_verificacao_grupos.csv", index=False)
    print("\n=== D. verificacao 1:1 por grupo (FMR alvo 1e-3)")
    print(D[D.fmr_alvo == 1e-3].drop(columns=["fmr_alvo"]).round(5).to_string(index=False))
    print("\n=== D. FMR alvo 1e-4")
    print(D[D.fmr_alvo == 1e-4].drop(columns=["fmr_alvo"]).round(5).to_string(index=False))


if __name__ == "__main__":
    main()
