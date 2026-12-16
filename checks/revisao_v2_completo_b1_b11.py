"""046: respostas as perguntas de revisao da avaliacao v2 completa (040), antes da validacao manual.

  B1  rank-1 por frame x media por PID, por grupo e estrato (ArcFace e CLIB-FIQA tercis)
  B2  open-set com LIMIAR GLOBAL: busca sem par = galeria sem o retrato do proprio PID (como no v1);
      FNIR e FPIR por grupo (e por estrato ArcFace) nos limiares de FPIR global 1e-1, 1e-2, 1e-3, com IC por PID
  B3  sensibilidade dos cortes 0,60/0,30: estratos por quantis da propria similaridade glintr100 (tercis e 20/75)
  B4  composicao da galeria: grupo do top-1 errado x grupo da consulta; rank-1 com galeria balanceada
      (mesmo numero de distratores Branca/Parda/Preta) e com galeria aleatoria do mesmo tamanho (controle)
  B5  funil por grupo: PIDs do catalogo -> com par no checkpoint -> com par ACEITO -> com frame selected;
      status dos pares; fracao selected/(selected+discarded); frames por PID
  B6  validacao manual por grupo: taxa de falso positivo entre os selected (por faixa de similaridade) e
      alvos recuperados dos discarded (falso negativo), recall aproximado
  B7  PIDs anotados x populacao avaliada (raca, genero, ano, cargo, frames por PID)
  B8  PIDs com raca/cor (ou genero) diferente entre eleicoes; rank-1 por grupo sem eles
  B9  candidatos a duplicata na galeria: pares (PID consulta, PID top-1) com muitos frames acima do limiar de
      FPIR 1e-3, marcados em varios modelos, com o cosseno retrato x retrato
  B11 CLIB-FIQA por grupo (geral e por tamanho do rosto) e proporcao de cada grupo nos tercis

Le so; escreve na pasta --out (nova).
"""
import argparse
import glob
import json
import os
import re
import sys
import time
from collections import Counter

import numpy as np
import pandas as pd

MB = "/home/adsouza/pipelineV2/model-benchmark"
sys.path.insert(0, MB)
from base import load_embeddings  # noqa: E402

AV = "/nobackup3/face_rec_pep/UFPR_PEs/aval_v2_completa"
OUT40 = f"{AV}/output"
DEMO = "/home/adsouza/pipelineV2/construction/politicos_PID_final_with2020.csv"
CK3 = "/home/adsouza/pipelineV2/checkpoints/checkpoint_fase3_verificacao.json"
ANN = "/home/adsouza/pipelineV2/construction/frame_validator/annotations"
MODELS = ["adaface", "lvface", "kprpe", "curricularface", "elasticface", "magface", "topofr"]
GRUPOS = ["BRANCA", "PARDA", "PRETA", "AMARELA", "INDÍGENA"]
FPIRS = [1e-1, 1e-2, 1e-3]
SEED, CHUNK, BOOT = 0, 2048, 1000
SIM_RE = re.compile(r"_sim(\d+\.\d+)")


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def norm(s):
    return s.astype(str).str.strip().str.upper()


def ic_pid(pid_idx, v, n_boot=BOOT, seed=SEED):
    """media por frame com IC95 por bootstrap de PIDs (clusters)."""
    if len(v) == 0:
        return np.nan, np.nan, np.nan
    u, inv = np.unique(pid_idx, return_inverse=True)
    s = np.bincount(inv, weights=v.astype(np.float64))
    n = np.bincount(inv).astype(np.float64)
    rng = np.random.default_rng(seed)
    e = rng.integers(0, len(u), size=(n_boot, len(u)))
    b = s[e].sum(1) / n[e].sum(1)
    return float(v.mean()), float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))


def media_pid(pid_idx, v):
    u, inv = np.unique(pid_idx, return_inverse=True)
    return float((np.bincount(inv, weights=v.astype(np.float64)) / np.bincount(inv)).mean()) if len(v) else np.nan


def estr(path):
    d = np.load(path)
    return pd.Series(d["estrato"].astype(str), index=d["keys"].astype(str))


def carregar():
    q = pd.read_parquet(f"{AV}/data/queries.parquet",
                        columns=["key", "PID", "VIDEO_ID", "sim_alvo", "y1", "y2", "DS_COR_RACA", "DS_GENERO",
                                 "ANO_ELEICAO"]).set_index("key")
    q["raca"] = norm(q.DS_COR_RACA)
    q["genero"] = norm(q.DS_GENERO)
    q["face_h"] = q.y2 - q.y1
    q["cs"] = estr(f"{OUT40}/estratos_cs.npz")
    q["fq"] = estr(f"{OUT40}/estratos_fiqaq_tercis.npz")
    fz = np.load(f"{AV}/fiqa_scores.npz")
    q["fiqa"] = pd.Series(fz["embeddings"][:, 0], index=fz["keys"].astype(str))
    demo_all = pd.read_csv(DEMO, sep=";", dtype=str)
    log(f"frames {len(q)} | PIDs {q.PID.nunique()} | sem cs {q.cs.isna().sum()} | sem fiqa {q.fiqa.isna().sum()}")
    return q, demo_all


def varrer(m, keys, pids, mask_cols):
    g_keys, g_emb, g_st = load_embeddings(f"{OUT40}/{m}_gallery.npz")
    f_keys, f_emb, f_st = load_embeddings(f"{OUT40}/{m}_frames.npz")
    assert g_st.get("model") == f_st.get("model") == m
    linha = {p: i for i, p in enumerate(g_keys)}
    assert len(linha) == len(g_keys)
    f_idx = {k: i for i, k in enumerate(f_keys)}
    ordem = np.array([f_idx[k] for k in keys])
    own = np.array([linha[p] for p in pids])
    M = np.stack([c(np.array(g_keys)) for c in mask_cols], 1).astype(np.float32) if mask_cols else None
    n = len(keys)
    s_own = np.empty(n, np.float32)
    rank = np.empty(n, np.int32)
    s_alh = np.empty(n, np.float32)
    top = np.empty(n, np.int32)
    rk_sub = np.empty((n, M.shape[1]), np.int32) if M is not None else None
    for i in range(0, n, CHUNK):
        sims = f_emb[ordem[i:i + CHUNK]] @ g_emb.T
        lin = np.arange(len(sims))
        o = own[i:i + CHUNK]
        s = sims[lin, o]
        s_own[i:i + CHUNK] = s
        maior = sims > s[:, None]
        rank[i:i + CHUNK] = 1 + maior.sum(1)
        if M is not None:
            rk_sub[i:i + CHUNK] = 1 + np.rint(maior.astype(np.float32) @ M).astype(np.int32)
        sims[lin, o] = -2.0
        t = sims.argmax(1)
        top[i:i + CHUNK] = t
        s_alh[i:i + CHUNK] = sims[lin, t]
    return np.array(g_keys), g_emb, own, s_own, rank, s_alh, top, rk_sub


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--models", nargs="+", default=MODELS)
    ap.add_argument("--amostra", type=int, default=0, help="teste: so N PIDs sorteados")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=False)
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 40)
    pd.set_option("display.max_rows", 400)
    q, demo_all = carregar()
    if a.amostra:
        u = q.PID.unique()
        q = q[q.PID.isin(np.random.default_rng(1).choice(u, a.amostra, replace=False))]
        log(f"TESTE: amostra de {a.amostra} PIDs, {len(q)} frames")
    keys = q.index.to_numpy()
    pids = q.PID.astype(str).to_numpy()
    pid_idx = pd.factorize(pids)[0]
    raca = q.raca.to_numpy()
    cs = q.cs.to_numpy()
    fq = q.fq.to_numpy()

    demo = demo_all.drop_duplicates("PID").set_index("PID")
    g_raca_map = norm(demo.DS_COR_RACA)

    # ---------- B8: mudancas de declaracao entre eleicoes
    d8 = demo_all.assign(r=norm(demo_all.DS_COR_RACA), g=norm(demo_all.DS_GENERO))
    d8 = d8[~d8.r.isin(["", "NAN", "NÃO INFORMADO", "NÃO DIVULGÁVEL"])]
    nr = d8.groupby("PID").r.nunique()
    ng = d8.groupby("PID").g.nunique()
    mud_r = set(nr[nr > 1].index)
    mud_g = set(ng[ng > 1].index)
    aval = set(pids)
    trans = Counter()
    for pid, sub in d8[d8.PID.isin(mud_r & aval)].sort_values("ANO_ELEICAO").groupby("PID"):
        trans[" -> ".join(dict.fromkeys(sub.r))] += 1
    print("\n=== B8. declaracao divergente entre eleicoes")
    print(f"PIDs com mais de uma eleicao no catalogo: {(d8.groupby('PID').ANO_ELEICAO.nunique() > 1).sum()}")
    print(f"raca/cor divergente: {len(mud_r)} no catalogo | {len(mud_r & aval)} entre os {len(aval)} avaliados "
          f"({pd.Index(pids).isin(mud_r).sum()} frames)")
    print(f"genero divergente: {len(mud_g)} no catalogo | {len(mud_g & aval)} avaliados")
    print("transicoes mais comuns (avaliados):", trans.most_common(10))
    print("raca usada na avaliacao (primeira linha do catalogo) dos que mudaram:",
          dict(Counter(g_raca_map.reindex(list(mud_r & aval)))))
    print("obs.: o catalogo tem 1 linha por PID; mudanca entre eleicoes exige os dados brutos do TSE por ano")
    # duplicatas no catalogo: mesmo titulo ou mesmo nome+nascimento em PIDs diferentes
    dup = []
    tit = demo_all[demo_all.NR_TITULO_ELEITORAL_CANDIDATO.notna()]
    for crit, grp in (("titulo", tit.groupby("NR_TITULO_ELEITORAL_CANDIDATO").PID),
                      ("nome+nasc", demo_all.assign(k=norm(demo_all.NM_CANDIDATO) + "|" + demo_all.DT_NASCIMENTO.fillna(""))
                       .groupby("k").PID)):
        for _, v in grp:
            v = sorted(set(v))
            for i in range(len(v)):
                for j in range(i + 1, len(v)):
                    dup.append((crit, v[i], v[j]))
    dup = pd.DataFrame(dup, columns=["criterio", "PID_a", "PID_b"]).drop_duplicates(["PID_a", "PID_b"])
    npid_all = pd.Series(pids).value_counts()
    dup["frames_a"] = npid_all.reindex(dup.PID_a).fillna(0).astype(int).values
    dup["frames_b"] = npid_all.reindex(dup.PID_b).fillna(0).astype(int).values
    for c in ("ANO_ELEICAO", "DS_CARGO", "SG_UF", "NM_URNA_CANDIDATO"):
        dup[f"{c}_a"] = demo[c].reindex(dup.PID_a).values
        dup[f"{c}_b"] = demo[c].reindex(dup.PID_b).values
    print(f"B9 catalogo: {len(dup)} pares de PIDs com mesmo titulo ou nome+nascimento | "
          f"{((dup.frames_a > 0) | (dup.frames_b > 0)).sum()} com frames avaliados")
    dup_set = {(x, y) for x, y in zip(dup.PID_a, dup.PID_b)} | {(y, x) for x, y in zip(dup.PID_a, dup.PID_b)}
    muda = pd.Index(pids).isin(mud_r)

    # ---------- B11: CLIB-FIQA por grupo
    print("\n=== B11. CLIB-FIQA por grupo")
    rows = []
    for g in GRUPOS:
        s = q[q.raca == g]
        r = {"grupo": g, "frames": len(s), "pids": s.PID.nunique(), "fiqa_media": s.fiqa.mean(),
             "fiqa_mediana": s.fiqa.median(), "media_por_pid": s.groupby("PID").fiqa.mean().mean()}
        for e in ("easy", "medium", "hard"):
            r[f"tercil_{e}"] = float((s.fq == e).mean())
        for nome, lo, hi in (("rosto<80", 0, 80), ("rosto80-120", 80, 120), ("rosto>=120", 120, 1e9)):
            t = s[(s.face_h >= lo) & (s.face_h < hi)]
            r[f"fiqa_{nome}"] = t.fiqa.mean()
            r[f"n_{nome}"] = len(t)
        rows.append(r)
    B11 = pd.DataFrame(rows)
    B11.to_csv(f"{a.out}/B11_fiqa_por_grupo.csv", index=False)
    print(B11.round(4).to_string(index=False))

    # ---------- B5: funil por grupo
    print("\n=== B5. funil e selecao por grupo")
    ck = json.load(open(CK3))
    st = pd.DataFrame([(k.split("|")[0], v.get("status")) for k, v in ck.items()], columns=["PID", "status"])
    del ck
    st["raca"] = st.PID.map(g_raca_map)
    pares = pd.read_csv(f"{AV}/data/pares.csv", dtype={"PID": str})
    pares["raca"] = pares.PID.map(g_raca_map)
    cat = g_raca_map[demo.ANO_ELEICAO.notna()]
    rows = []
    for g in GRUPOS:
        n_cat = int((cat == g).sum())
        s = st[st.raca == g]
        pr = pares[pares.raca == g]
        sel_pid = pr.groupby("PID").n_selected.sum()
        r = {"grupo": g, "pids_catalogo": n_cat, "pids_com_par": s.PID.nunique(),
             "pids_com_aceito": s[s.status == "ACEITO"].PID.nunique(),
             "pids_com_selected": int((sel_pid > 0).sum()),
             "pares": len(s), "frac_aceito": float((s.status == "ACEITO").mean()),
             "frac_selected_nos_aceitos": float(pr.n_selected.sum() / max(1, (pr.n_selected + pr.n_discarded).sum())),
             "selected_por_pid_mediana": float(sel_pid[sel_pid > 0].median())}
        r["frac_catalogo_com_selected"] = r["pids_com_selected"] / max(1, n_cat)
        for k, v in s.status.value_counts(normalize=True).items():
            r[f"st_{k}"] = float(v)
        rows.append(r)
    B5 = pd.DataFrame(rows).fillna(0)
    B5.to_csv(f"{a.out}/B5_funil_por_grupo.csv", index=False)
    print(B5.round(4).T.to_string())

    # ---------- B6/B7: validacao manual
    print("\n=== B6. validacao manual por grupo")
    fp, fn, anot, quem = set(), [], set(), Counter()
    for f in glob.glob(f"{ANN}/*.json"):
        try:
            r = json.load(open(f))
        except ValueError:
            continue
        pid = str(r.get("pid", os.path.basename(f)[:-5]))
        anot.add(pid)
        quem[r.get("annotator", "?")] += 1
        for e in r.get("errors", []):
            p = e["path"].split("/")
            k = f"{p[0]}/{p[1]}/{os.path.splitext(p[-1])[0]}.png"
            if e["type"] == "false_positive":
                fp.add(k)
            elif e["type"] == "false_negative":
                mm = SIM_RE.search(p[-1])
                fn.append((pid, float(mm.group(1)) if mm else np.nan))
    fn = pd.DataFrame(fn, columns=["PID", "sim"])
    n_fn_total = len(fn)
    fn = fn[fn.PID.isin(aval)]
    fn["raca"] = fn.PID.map(g_raca_map)
    print(f"FN de PIDs fora da avaliacao (descartados): {n_fn_total - len(fn)}")
    print(f"PIDs anotados: {len(anot)} ({len(anot & aval)} avaliados) | anotadores {dict(quem)} | "
          f"FP {len(fp)} | FN {len(fn)}")
    an = pd.Index(pids).isin(anot)
    eh_fp = pd.Index(keys).isin(fp)
    sim = q.sim_alvo.to_numpy()
    faixas = [("0,25-0,30", .25, .30), ("0,30-0,40", .30, .40), ("0,40-0,60", .40, .60), (">=0,60", .60, 9)]
    rows = []
    for g in GRUPOS:
        sel = an & (raca == g)
        n_fn = int((fn.raca == g).sum())
        r = {"grupo": g, "pids_anotados": len(set(pids[sel])), "selected": int(sel.sum()),
             "fp": int((sel & eh_fp).sum()), "taxa_fp": float(eh_fp[sel].mean()) if sel.any() else np.nan,
             "fn_recuperados": n_fn, "fn_por_1000_selected": 1000 * n_fn / max(1, sel.sum())}
        tp = r["selected"] - r["fp"]
        r["recall_aprox"] = tp / max(1, tp + n_fn)
        for nome, lo, hi in faixas:
            t = sel & (sim >= lo) & (sim < hi)
            r[f"taxa_fp_{nome}"] = float(eh_fp[t].mean()) if t.any() else np.nan
            r[f"n_{nome}"] = int(t.sum())
        for nome, lo, hi in (("<0,20", 0, .20), ("0,20-0,25", .20, .25), (">=0,25", .25, 9)):
            r[f"fn_{nome}"] = int(((fn.raca == g) & (fn.sim >= lo) & (fn.sim < hi)).sum())
        rows.append(r)
    B6 = pd.DataFrame(rows)
    B6.to_csv(f"{a.out}/B6_validacao_por_grupo.csv", index=False)
    print(B6.round(4).T.to_string())

    print("\n=== B7. PIDs anotados x populacao avaliada")
    pp = q.groupby("PID").agg(raca=("raca", "first"), genero=("genero", "first"), ano=("ANO_ELEICAO", "first"),
                              n=("raca", "size"))
    pp["cargo"] = demo.DS_CARGO.reindex(pp.index).values
    pp["anotado"] = pp.index.isin(anot)
    for col in ("raca", "genero", "ano", "cargo"):
        t = pd.crosstab(pp[col], pp.anotado, normalize="columns").rename(columns={False: "nao_anotados",
                                                                                 True: "anotados"})
        print(f"\n{col}\n{t.round(4).to_string()}")
    print(f"\nframes por PID (mediana): anotados {pp[pp.anotado].n.median()} | nao anotados {pp[~pp.anotado].n.median()}")
    pp.to_csv(f"{a.out}/B7_pids_anotacao.csv")

    # ---------- passadas por modelo (B1, B2, B3, B4, B8, B9)
    gk_ref = None
    rng = np.random.default_rng(SEED)
    b1, b2, b3, b4c, b4r, b8, b9 = [], [], [], [], [], [], []
    arc_own = None
    for m in ["arcface"] + a.models:
        log(f"=== {m}")
        if m == "arcface":
            g_keys, g_emb, _ = load_embeddings(f"{OUT40}/arcface_gallery.npz")
            f_keys, f_emb, _ = load_embeddings(f"{OUT40}/arcface_frames.npz")
            li = {p: i for i, p in enumerate(g_keys)}
            fi = {k: i for i, k in enumerate(f_keys)}
            arc_own = np.empty(len(keys), np.float32)
            idx_f = np.array([fi[k] for k in keys])
            idx_g = np.array([li[p] for p in pids])
            for i in range(0, len(keys), 200000):
                arc_own[i:i + 200000] = (f_emb[idx_f[i:i + 200000]] * g_emb[idx_g[i:i + 200000]]).sum(1)
            del f_emb
            chk = np.where(arc_own >= .6, "easy", np.where(arc_own <= .3, "hard", "medium"))
            log(f"conferencia: estrato pelo cosseno arcface recalculado x estratos_cs: {(chk != cs).sum()} divergentes")
            qs = np.quantile(arc_own, [.2, 1 / 3, 2 / 3, .75])
            print(f"B3. cosseno glintr100: quantis p20 {qs[0]:.4f} p33 {qs[1]:.4f} p67 {qs[2]:.4f} p75 {qs[3]:.4f} | "
                  f"0,30 esta no quantil {(arc_own <= .3).mean():.4f}, 0,60 no {(arc_own < .6).mean():.4f}")
            arcq = {"arcq_tercis": np.where(arc_own >= qs[2], "easy", np.where(arc_own <= qs[1], "hard", "medium")),
                    "arcq_2075": np.where(arc_own >= qs[3], "easy", np.where(arc_own <= qs[0], "hard", "medium"))}
            # galerias de controle para B4 (fixas para todos os modelos)
            gk = np.array(g_keys)
            gr = g_raca_map.reindex(gk).to_numpy()
            n_bal = min(int((gr == g).sum()) for g in ("BRANCA", "PARDA", "PRETA"))
            bal = np.zeros(len(gk), bool)
            for g in ("BRANCA", "PARDA", "PRETA"):
                bal[rng.choice(np.flatnonzero(gr == g), n_bal, replace=False)] = True
            alea = np.zeros(len(gk), bool)
            alea[rng.choice(len(gk), int(bal.sum()), replace=False)] = True
            comp = pd.Series(gr).value_counts(normalize=True)
            print(f"B4. galeria: {len(gk)} PIDs | composicao {comp.round(4).to_dict()} | balanceada: {n_bal} por grupo "
                  f"(Branca/Parda/Preta), {bal.sum()} no total; controle aleatorio do mesmo tamanho")
            gk_ref = gk
            continue

        gk, g_emb, own, s_own, rank, s_alh, top, rk_sub = varrer(
            m, keys, pids, [lambda k: bal, lambda k: alea])
        assert (gk == gk_ref).all()
        hit = rank == 1
        pf = np.load(f"{OUT40}/cs/perframe_{m}.npz")
        hp = pd.Series(pf["hit"], index=pf["keys"].astype(str)).reindex(keys).to_numpy()
        log(f"conferencia com perframe do 040: {(hp != hit).sum()} divergentes de {len(hit)}")
        np.savez(f"{a.out}/perframe_openset_{m}.npz", keys=keys, s_own=s_own, rank=rank, s_alheio=s_alh,
                 top1_alheio=gk[top])

        # B1 e B3
        for eixo, lab in [("cs", cs), ("fq", fq)] + list(arcq.items()):
            for e in ("all", "easy", "medium", "hard"):
                for g in ["todos"] + GRUPOS:
                    sel = np.ones(len(hit), bool) if e == "all" else lab == e
                    if g != "todos":
                        sel = sel & (raca == g)
                    if not sel.any():
                        continue
                    row = {"modelo": m, "eixo": eixo, "estrato": e, "grupo": g, "frames": int(sel.sum()),
                           "pids": int(len(np.unique(pid_idx[sel]))), "r1_frame": float(hit[sel].mean()),
                           "r1_media_pid": media_pid(pid_idx[sel], hit[sel])}
                    (b1 if eixo in ("cs", "fq") else b3).append(row)
                    if eixo == "cs" and g != "todos":
                        s2 = sel & ~muda
                        b8.append({"modelo": m, "estrato": e, "grupo": g, "r1_todos": float(hit[sel].mean()),
                                   "r1_sem_mudanca": float(hit[s2].mean()) if s2.any() else np.nan,
                                   "frames_removidos": int((sel & muda).sum())})

        # B2: limiar global
        for t in FPIRS:
            thr = float(np.quantile(s_alh, 1 - t))
            fnir_v = (~hit | (s_own < thr)).astype(np.float64)
            fpir_v = (s_alh > thr).astype(np.float64)
            for e in ("all", "easy", "medium", "hard"):
                for g in ["todos"] + GRUPOS:
                    sel = np.ones(len(hit), bool) if e == "all" else cs == e
                    if g != "todos":
                        sel = sel & (raca == g)
                    if not sel.any():
                        continue
                    f, flo, fhi = ic_pid(pid_idx[sel], fnir_v[sel])
                    p, plo, phi = ic_pid(pid_idx[sel], fpir_v[sel])
                    b2.append({"modelo": m, "fpir_global": t, "limiar": thr, "estrato_cs": e, "grupo": g,
                               "frames": int(sel.sum()), "fnir": f, "fnir_lo": flo, "fnir_hi": fhi,
                               "fpir": p, "fpir_lo": plo, "fpir_hi": phi})

        # B4: grupo do top-1 errado e galeria balanceada
        t_raca = g_raca_map.reindex(gk[top]).to_numpy()
        err = ~hit
        for g in GRUPOS:
            sel = raca == g
            row = {"modelo": m, "grupo_consulta": g, "erros": int((sel & err).sum())}
            for h in GRUPOS:
                row[f"top1_{h}"] = float((t_raca[sel & err] == h).mean()) if (sel & err).any() else np.nan
            row["top1_mesmo_grupo_todos_frames"] = float((t_raca[sel] == g).mean())
            row["r1_galeria_completa"] = float(hit[sel].mean())
            row["r1_galeria_balanceada"] = float((rk_sub[sel, 0] == 1).mean())
            row["r1_galeria_aleatoria_mesmo_tam"] = float((rk_sub[sel, 1] == 1).mean())
            hs = sel & (cs == "hard")
            row["r1_hard_completa"] = float(hit[hs].mean())
            row["r1_hard_balanceada"] = float((rk_sub[hs, 0] == 1).mean())
            row["r1_hard_aleatoria"] = float((rk_sub[hs, 1] == 1).mean())
            b4c.append(row)

        # B9: candidatos a duplicata
        thr3 = float(np.quantile(s_alh, 1 - 1e-3))
        alto = (s_alh > thr3) & (s_alh > s_own)
        d = pd.DataFrame({"PID": pids[alto], "PID_top1": gk[top[alto]], "s": s_alh[alto], "s_own": s_own[alto]})
        npid = pd.Series(pids).value_counts()
        agg = d.groupby(["PID", "PID_top1"]).agg(frames=("s", "size"), s_med=("s", "median"),
                                                 s_own_med=("s_own", "median")).reset_index()
        agg["frac_frames_pid"] = agg.frames / npid.reindex(agg.PID).to_numpy()
        agg = agg[agg.frames >= 3]
        li = {p: i for i, p in enumerate(gk)}
        agg["cos_retratos"] = [float(g_emb[li[x]] @ g_emb[li[y]]) for x, y in zip(agg.PID, agg.PID_top1)]
        agg["modelo"] = m
        agg["dup_catalogo"] = [(x, y) in dup_set for x, y in zip(agg.PID, agg.PID_top1)]
        ok = dup.PID_a.isin(li.keys()) & dup.PID_b.isin(li.keys())
        dup.loc[ok, f"cos_{m}"] = [float(g_emb[li[x]] @ g_emb[li[y]]) for x, y in zip(dup.PID_a[ok], dup.PID_b[ok])]
        b9.append(agg)
        log(f"{m}: B9 {len(agg)} pares candidatos (>=3 frames acima do limiar FPIR 1e-3 e acima do proprio)")
        del g_emb

    B1 = pd.DataFrame(b1)
    B1.to_csv(f"{a.out}/B1_rank1_frame_vs_pid.csv", index=False)
    print("\n=== B1. rank-1 por frame x media por PID (estratos ArcFace)")
    v = B1[(B1.eixo == "cs") & B1.grupo.isin(["todos", "BRANCA", "PARDA", "PRETA"])]
    print(v.pivot_table(index=["estrato", "grupo"], columns="modelo", values=["r1_frame", "r1_media_pid"],
                        aggfunc="first").round(4).to_string())
    B3 = pd.DataFrame(b3)
    B3.to_csv(f"{a.out}/B3_estratos_quantil_arcface.csv", index=False)
    print("\n=== B3. estratos por quantil do glintr100 (rank-1 por frame)")
    print(B3[B3.grupo == "todos"].pivot_table(index=["eixo", "estrato"], columns="modelo", values="r1_frame",
                                              aggfunc="first").round(4).to_string())
    print("\nhard por grupo (BRANCA, PARDA, PRETA)")
    print(B3[(B3.estrato == "hard") & B3.grupo.isin(["BRANCA", "PARDA", "PRETA"])].pivot_table(
        index=["eixo", "grupo"], columns="modelo", values="r1_frame", aggfunc="first").round(4).to_string())
    B2 = pd.DataFrame(b2)
    B2.to_csv(f"{a.out}/B2_openset_limiar_global.csv", index=False)
    print("\n=== B2. open-set, limiar global (FNIR / FPIR por grupo, todos os estratos)")
    v = B2[(B2.estrato_cs == "all") & B2.grupo.isin(["todos", "BRANCA", "PARDA", "PRETA"])]
    print(v.pivot_table(index=["fpir_global", "grupo"], columns="modelo", values=["fnir", "fpir"],
                        aggfunc="first").round(4).to_string())
    B4 = pd.DataFrame(b4c)
    B4.to_csv(f"{a.out}/B4_composicao_galeria.csv", index=False)
    print("\n=== B4. grupo do top-1 errado e galeria balanceada")
    print(B4.round(4).to_string(index=False))
    B8 = pd.DataFrame(b8)
    B8.to_csv(f"{a.out}/B8_sem_mudanca_declaracao.csv", index=False)
    print("\n=== B8. rank-1 com e sem PIDs de raca/cor divergente (estratos ArcFace)")
    print(B8[B8.grupo.isin(["BRANCA", "PARDA", "PRETA"])].round(4).to_string(index=False))
    B9 = pd.concat(b9) if b9 else pd.DataFrame()
    if len(B9):
        nm = B9.groupby(["PID", "PID_top1"]).agg(modelos=("modelo", "nunique"), frames_max=("frames", "max"),
                                                  frac_max=("frac_frames_pid", "max"),
                                                  cos_retratos_med=("cos_retratos", "median")).reset_index()
        nm = nm.sort_values(["modelos", "frac_max"], ascending=False)
        for c, col in (("PID", "a"), ("PID_top1", "b")):
            nm[f"nome_{col}"] = demo.NM_URNA_CANDIDATO.reindex(nm[c]).values
            nm[f"uf_{col}"] = demo.SG_UF.reindex(nm[c]).values
            nm[f"ano_{col}"] = demo.ANO_ELEICAO.reindex(nm[c]).values
        nm["dup_catalogo"] = [(x, y) in dup_set for x, y in zip(nm.PID, nm.PID_top1)]
        nm.to_csv(f"{a.out}/B9_candidatos_duplicata.csv", index=False)
        dup.to_csv(f"{a.out}/B9_duplicatas_catalogo.csv", index=False)
        print("\n=== B9. duplicatas do catalogo (mesmo titulo ou nome+nascimento)")
        print(dup.round(3).to_string(index=False))
        print(f"\ncandidatos por similaridade que tambem sao duplicata no catalogo: {nm.dup_catalogo.sum()}")
        B9.to_csv(f"{a.out}/B9_pares_por_modelo.csv", index=False)
        print("\n=== B9. candidatos a duplicata (pares marcados em >=4 modelos)")
        print(f"pares marcados em >=4 modelos: {(nm.modelos >= 4).sum()} | em todos: {(nm.modelos == len(a.models)).sum()}")
        print(nm[nm.modelos >= 4].head(40).round(4).to_string(index=False))


if __name__ == "__main__":
    main()
