"""073: tres analises que faltam no paper, todas sobre os mesmos frames do 071 (sessao plenaria da rodada 2 guardada
sem casamento de nome = "unmatched session videos").

  A. open-set com limiar global (como o 046 B2 / Tab. XI) sem esses frames: FPIR e FNIR por grupo com IC por
     bootstrap de identidades; limiar do conjunto inteiro (mesmo ponto de operacao) e limiar recalculado so nos
     frames restantes; tambem so nos frames de sessao. Mais: entre os falsos alarmes e os erros de rank-1, fracao
     em que o top-1 alheio e da MESMA unidade eleitoral (SG_UE) da consulta (indicio de frame de outro politico
     da mesma camara).
  B. contraste padronizado por pose e tamanho de face (celulas do group_diff, como 049/058) sem esses frames:
     diferenca padronizada e razao de erros padronizada com IC (B=2000), p bilateral, Holm (Branca-Parda, 7 modelos)
     e BH (Branca-Preta); criterio dos quatro quintos (1,25).
  C. confundidores: Branca-Parda dentro de cada cargo (vereador / prefeito ou vice / outros) e reponderado por
     faixa de idade e por cargo x idade (padronizacao direta sobre identidades, pesos = distribuicao conjunta das
     identidades dos dois grupos); todos os frames e sem sessoes.
So leitura.
"""
import json
import sys
import time
import warnings

import numpy as np
import pandas as pd

sys.path.insert(0, "/home/adsouza/pipelineV2/model-benchmark")
import group_diff as gd  # noqa: E402

AV = "/nobackup3/face_rec_pep/UFPR_PEs/aval_v2_completa"
OUT40 = f"{AV}/output"
REV = f"{AV}/revisao_046"
CK = "/home/adsouza/pipelineV2/checkpoints"
CAT = "/home/adsouza/pipelineV2/construction/politicos_PID_final_with2020.csv"
MODELS = ["adaface", "kprpe", "topofr", "lvface", "magface", "curricularface", "elasticface"]
ESQ = {"cs": "estratos_cs.npz", "fq": "estratos_fiqaq_tercis.npz", "fq2075": "estratos_fiqaq_2075.npz"}
GR = ["BRANCA", "PARDA", "PRETA"]
FPIRS = [1e-1, 1e-2, 1e-3]
B, BATCH = 2000, 40
np.seterr(all="ignore")
warnings.filterwarnings("ignore", category=RuntimeWarning)
pd.set_option("display.width", 260)
pd.set_option("display.max_rows", 1000)
pd.set_option("display.max_columns", 40)


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def holm(p):
    p = np.asarray(p, float)
    o = np.argsort(p)
    adj = np.empty_like(p)
    run = 0.0
    for i, k in enumerate(o):
        run = max(run, (len(p) - i) * p[k])
        adj[k] = min(1.0, run)
    return adj


def bh(p):
    p = np.asarray(p, float)
    n = len(p)
    o = np.argsort(p)[::-1]
    adj = np.empty_like(p)
    run = 1.0
    for i, k in enumerate(o):
        run = min(run, p[k] * n / (n - i))
        adj[k] = run
    return adj


def ic_pid(pid, v, rng):
    """media por frame com IC95 por bootstrap de identidades (igual ao 046)."""
    u, inv = np.unique(pid, return_inverse=True)
    s = np.bincount(inv, weights=v.astype(np.float64))
    n = np.bincount(inv).astype(np.float64)
    e = rng.integers(0, len(u), size=(B, len(u)))
    b = s[e].sum(1) / n[e].sum(1)
    return float(v.mean()), float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))



def load_hit(m, idx):
    """le o perframe do modelo; se alguma key nao casar (leitura corrompida, ja visto no peixoto), rele ate 3 vezes."""
    for tent in range(3):
        pf = np.load(f"{OUT40}/cs/perframe_{m}.npz")
        h = pd.Series(pf["hit"], index=pf["keys"].astype(str)).reindex(idx)
        nbad = int(h.isna().sum())
        if nbad == 0:
            return h.astype(bool)
        log(f"AVISO {m}: {nbad} keys sem casamento na tentativa {tent + 1}; exemplos {list(h.index[h.isna()][:3])}")
        time.sleep(30)
    raise RuntimeError(f"{m}: keys sem casamento apos 3 leituras")


# ---------------------------------------------------------------- dados
q = pd.read_parquet(f"{AV}/data/queries.parquet",
                    columns=["key", "PID", "VIDEO_ID", "DS_COR_RACA", "y1", "y2"] + gd.LM_COLS)
q["PID"] = q.PID.astype(str)
q["race"] = q.DS_COR_RACA.map(gd.nfc_upper)
lm = q[gd.LM_COLS].to_numpy(np.float64).reshape(-1, 5, 2)
left, right, nose = lm[:, 0], lm[:, 1], lm[:, 2]
axis = right - left
mid = (left + right) / 2
q["yaw"] = np.abs(((nose - mid) * axis).sum(1) / np.maximum((axis * axis).sum(1), 1e-9))
q["face_h"] = q.y2 - q.y1
q = q[["key", "PID", "VIDEO_ID", "race", "yaw", "face_h"]].set_index("key")
del lm, left, right, nose, axis, mid

sess, nome = set(), set()
for arq in ("checkpoint_fase1_busca.json", "checkpoint_fase1_busca_r2.json"):
    for pid, e in json.load(open(f"{CK}/{arq}")).items():
        if isinstance(e, dict):
            for t in e.get("top", []):
                (nome if t.get("name_matched", True) else sess).add((str(pid), t["video_id"]))
sess -= nome
q["sessao"] = [(p, v) in sess for p, v in zip(q.PID, q.VIDEO_ID)]
for e, f in ESQ.items():
    s = np.load(f"{OUT40}/{f}")
    q[e] = pd.Series(s["estrato"].astype(str), index=s["keys"].astype(str))

cat = pd.read_csv(CAT, sep=";", dtype=str).set_index("PID")
assert cat.index.is_unique
c = cat.reindex(q.PID.unique())
cargo = c.DS_CARGO.map(gd.nfc_upper)
cargo = cargo.map(lambda x: "VEREADOR" if x == "VEREADOR" else
                  ("PREFEITO_VICE" if isinstance(x, str) and "PREFEITO" in x else "OUTROS"))
nasc = pd.to_datetime(c.DT_NASCIMENTO, format="%d/%m/%Y", errors="coerce")
idade = c.ANO_ELEICAO.astype(float) - nasc.dt.year
faixa = pd.cut(idade, [0, 40, 50, 60, 200], right=False, labels=["<40", "40-49", "50-59", "60+"]).astype(str)
ue = c.SG_UF.fillna("") + "/" + c.SG_UE.fillna("")
ue_all = (cat.SG_UF.fillna("") + "/" + cat.SG_UE.fillna(""))
log(f"frames {len(q)} | frames de sessao sem nome {q.sessao.sum()} ({q.sessao.mean():.4f}) | "
    f"PIDs {q.PID.nunique()} | sem cargo {cargo.isna().sum()} | sem idade {idade.isna().sum()}")
print("controle: fracao de sessao deve ser 0.1831 (070/071)")
print("cargo x raca (identidades):")
pr = q.groupby("PID").race.first()
print(pd.crosstab(cargo.reindex(pr.index), pr).to_string())

# ---------------------------------------------------------------- A. open-set
log("=== A. open-set")
rowsA, rowsUE = [], []
for m in MODELS:
    z = np.load(f"{REV}/{m}_t1/perframe_openset_{m}.npz", allow_pickle=True)
    k = z["keys"].astype(str)
    if not (len(k) == len(q) and (k == q.index.to_numpy()).all()):
        raise RuntimeError(f"{m}: keys do open-set fora de ordem ou corrompidas")
    s_own, s_alh, hit = z["s_own"], z["s_alheio"], z["rank"] == 1
    top = pd.Series(z["top1_alheio"].astype(str))
    mesma_ue = (top.map(ue_all).to_numpy() == q.PID.map(ue).to_numpy())
    pid, race, ses = q.PID.to_numpy(), q.race.to_numpy(), q.sessao.to_numpy()
    rng = np.random.default_rng(0)
    for t in FPIRS:
        thr_all = float(np.quantile(s_alh, 1 - t))
        thr_sem = float(np.quantile(s_alh[~ses], 1 - t))
        for conj, mask, thr in (("todos", np.ones(len(q), bool), thr_all),
                                ("sem_sessoes", ~ses, thr_all),
                                ("sem_sessoes_limiar_proprio", ~ses, thr_sem),
                                ("so_sessoes", ses, thr_all)):
            fp = s_alh > thr
            fn = ~hit | (s_own < thr)
            out = {"modelo": m, "fpir_global": t, "conjunto": conj, "limiar": thr}
            for g in GR:
                sel = mask & (race == g)
                out[f"fpir_{g}"], out[f"fpir_{g}_lo"], out[f"fpir_{g}_hi"] = ic_pid(pid[sel], fp[sel], rng)
                out[f"fnir_{g}"], _, _ = ic_pid(pid[sel], fn[sel], rng)
            out["razao_fpir_P/B"] = out["fpir_PARDA"] / out["fpir_BRANCA"]
            out["razao_fpir_Pr/B"] = out["fpir_PRETA"] / out["fpir_BRANCA"]
            rowsA.append(out)
        if t == 1e-2:
            fp = s_alh > thr_all
            for tipo, mask in (("sessao", ses), ("demais", ~ses)):
                for g in GR:
                    sel = mask & (race == g)
                    rowsUE.append({"modelo": m, "tipo": tipo, "grupo": g,
                                   "falsos_alarmes_1e-2": int((sel & fp).sum()),
                                   "frac_mesma_UE_alarme": float(mesma_ue[sel & fp].mean()) if (sel & fp).any() else np.nan,
                                   "erros_rank1": int((sel & ~hit).sum()),
                                   "frac_mesma_UE_erro_r1": float(mesma_ue[sel & ~hit].mean()) if (sel & ~hit).any() else np.nan})
    log(f"A {m} ok")
A = pd.DataFrame(rowsA)
cA = ["modelo", "conjunto"] + [f"{x}_{g}" for x in ("fpir",) for g in GR] + ["razao_fpir_P/B", "razao_fpir_Pr/B"] + \
     [f"fnir_{g}" for g in GR]
for t in FPIRS:
    print(f"\n=== A1. FPIR/FNIR (%) por grupo, FPIR global {t:g} (conjunto 'todos' deve repetir a Tab. XI)")
    x = A[A.fpir_global == t].copy()
    for col in x.columns:
        if col.startswith(("fpir_", "fnir_")) and not col.startswith("fpir_global"):
            x[col] = 100 * x[col]
    print(x[cA].round(3).to_string(index=False))
print("\n=== A2. IC95 do FPIR (%) por grupo")
x = A.copy()
cols = [f"fpir_{g}{s}" for g in GR for s in ("", "_lo", "_hi")]
x[cols] = 100 * x[cols]
print(x[["modelo", "fpir_global", "conjunto"] + cols].round(3).to_string(index=False))
print("\n=== A3. top-1 alheio da mesma unidade eleitoral (UF/SG_UE) da consulta, limiar global 1e-2")
print(pd.DataFrame(rowsUE).round(4).to_string(index=False))

# ---------------------------------------------------------------- B. padronizado sem sessoes
log("=== B. padronizado")


def std_rates(h, t, w):
    """rank-1 padronizado: media das identidades na celula, celulas pesadas por w; devolve tambem a mascara."""
    rate = np.where(t.sum(-2) > 0, np.nanmean(np.where(t > 0, h / np.maximum(t, 1), np.nan), axis=-2), np.nan)
    return rate


def boot_rates(h, t, rng):
    out = []
    done = 0
    while done < B:
        b = min(BATCH, B - done)
        idx = rng.integers(0, len(h), size=(b, len(h)))
        hb, tb = h[idx], t[idx]
        out.append((std_rates(hb, tb, None), (hb.sum(-1) / tb.sum(-1)).mean(-1)))
        done += b
    return np.concatenate([o[0] for o in out]), np.concatenate([o[1] for o in out])


def comb(ra, rb, w):
    ok = ~(np.isnan(ra) | np.isnan(rb))
    ww = w * ok
    sa = (np.where(ok, ra, 0) * ww).sum(-1) / ww.sum(-1)
    sb = (np.where(ok, rb, 0) * ww).sum(-1) / ww.sum(-1)
    return sa, sb


rowsB = []
for m in MODELS:
    q["hit"] = load_hit(m, q.index)
    rng = np.random.default_rng(0)
    conjs = [("todos", pd.Series(True, index=q.index)), ("sem_sessoes", ~q.sessao)]
    for conj, cm in conjs:
        # Branca-Parda e Branca-Preta: so sem sessoes (+ controle AdaFace em todos); Preta-Parda: os dois conjuntos
        pares = [("PRETA", "PARDA")]
        if conj == "sem_sessoes" or m == "adaface":
            pares = [("BRANCA", "PARDA"), ("BRANCA", "PRETA")] + pares
        base0 = q[cm.to_numpy()]
        for esq in ESQ:
            for est in ("all", "easy", "medium", "hard"):
                if (est == "all" and esq != "cs") or (esq == "cs" and est == "easy"):
                    continue
                base = base0 if est == "all" else base0[base0[esq] == est]
                sub, n_cells = gd.add_cells(base.reset_index())
                for ga, gb in pares:
                    pair = sub[sub.race.isin([ga, gb])]
                    w = np.bincount(pair.cell.to_numpy(), minlength=n_cells) / len(pair)
                    pt, bt, n, raw, braw = {}, {}, {}, {}, {}
                    for g in (ga, gb):
                        h, t = gd.per_identity(pair[pair.race == g], n_cells)
                        pt[g] = std_rates(h, t, w)
                        raw[g] = float((h.sum(1) / t.sum(1)).mean())
                        bt[g], braw[g] = boot_rates(h, t, rng)
                        n[g] = len(h)
                    draw = 100 * (braw[ga] - braw[gb])
                    rraw = (1 - braw[gb]) / (1 - braw[ga])
                    sa, sb = comb(pt[ga], pt[gb], w)
                    ba, bb = comb(bt[ga], bt[gb], w)
                    d, r = 100 * (ba - bb), (1 - bb) / (1 - ba)
                    p1 = float(np.mean(d <= 0))
                    rowsB.append({"modelo": m, "conjunto": conj, "esquema": esq, "estrato": est,
                                  "contraste": f"{ga}-{gb}", "ids_a": n[ga], "ids_b": n[gb],
                                  "d_std": 100 * (sa - sb), "d_lo": np.percentile(d, 2.5),
                                  "d_hi": np.percentile(d, 97.5), "razao_std": (1 - sb) / (1 - sa),
                                  "razao_lo": np.percentile(r, 2.5), "razao_hi": np.percentile(r, 97.5),
                                  "erro_a": 1 - sa, "erro_b": 1 - sb, "p2": 2 * min(p1, 1 - p1),
                                  "d_bruto": 100 * (raw[ga] - raw[gb]), "d_bruto_lo": np.percentile(draw, 2.5),
                                  "d_bruto_hi": np.percentile(draw, 97.5),
                                  "razao_bruta": (1 - raw[gb]) / (1 - raw[ga]),
                                  "razao_bruta_lo": np.percentile(rraw, 2.5),
                                  "razao_bruta_hi": np.percentile(rraw, 97.5)})
    log(f"B {m} ok")
Bd = pd.DataFrame(rowsB)
Bd["p_adj"] = np.nan
for (conj, esq, est), g in Bd[Bd.contraste == "BRANCA-PARDA"].groupby(["conjunto", "esquema", "estrato"]):
    Bd.loc[g.index, "p_adj"] = holm(g.p2.to_numpy())
for (ctr, conj), g in Bd[Bd.contraste != "BRANCA-PARDA"].groupby(["contraste", "conjunto"]):
    Bd.loc[g.index, "p_adj"] = bh(g.p2.to_numpy())


def classe(r):
    if min(r.erro_a, r.erro_b) < 0.01:
        return "nao_interpretado"
    if r.razao_lo > 1.25:
        return "relevante"
    if r.razao_hi < 0.80:
        return "relevante_inverso"
    if r.razao_lo >= 0.80 and r.razao_hi <= 1.25:
        return "nao_relevante"
    return "inconclusivo"


Bd["classe"] = Bd.apply(classe, axis=1)
print("\n=== B. contraste padronizado (pose x tamanho de face), sem sessoes; 'todos' so AdaFace = controle")
print("controle: AdaFace todos cs all Branca-Parda deve dar d_std 4.4 [3.9, 4.9] e razao 1.37 [1.32, 1.41] (Tab. VII/VIII)")
print("nota: quartis de pose e tamanho recalculados nos frames restantes de cada estrato")
print("Preta-Parda: a = PRETA (referencia), b = PARDA; d > 0 = Parda abaixo da Preta; razao = erro Parda / erro Preta;")
print("BH separado por conjunto; analise secundaria (H2 e definida contra a Branca)")
for ctr in ("BRANCA-PARDA", "BRANCA-PRETA", "PRETA-PARDA"):
    print(f"\n--- {ctr}")
    print(Bd[Bd.contraste == ctr].drop(columns=["contraste"]).round(4).to_string(index=False))
print("\ncontagem de classes (quatro quintos), sem sessoes:")
print(Bd[Bd.conjunto == "sem_sessoes"].groupby(["contraste", "esquema", "estrato", "classe"]).size()
      .unstack(fill_value=0).to_string())

# ---------------------------------------------------------------- C. confundidores
log("=== C. confundidores")
idp = pd.DataFrame({"cargo": cargo, "faixa": faixa})
rowsC = []


def contraste_id(va, vb, ba, bb, rng, wbins=None):
    """va/vb: rank-1 medio por identidade; ba/bb: bin de cada identidade (ou None). Padronizacao direta sobre
    identidades, pesos = distribuicao conjunta das identidades dos dois grupos."""
    if ba is None:
        ia = rng.integers(0, len(va), size=(B, len(va)))
        ib = rng.integers(0, len(vb), size=(B, len(vb)))
        d = 100 * (va[ia].mean(1) - vb[ib].mean(1))
        r = (1 - vb[ib].mean(1)) / (1 - va[ia].mean(1))
        return 100 * (va.mean() - vb.mean()), (1 - vb.mean()) / (1 - va.mean()), d, r
    bins = np.union1d(np.unique(ba), np.unique(bb))
    ok = [k for k in bins if (ba == k).any() and (bb == k).any()]
    w = np.array([(ba == k).sum() + (bb == k).sum() for k in ok], float)
    w /= w.sum()

    def stdm(v, bn, idx=None):
        vv = v if idx is None else v[idx]
        bb_ = bn if idx is None else bn[idx]
        return sum(wk * np.nanmean(np.where(bb_ == k, vv, np.nan), axis=-1) for wk, k in zip(w, ok))
    sa, sb = stdm(va, ba), stdm(vb, bb)
    ia = rng.integers(0, len(va), size=(B, len(va)))
    ib = rng.integers(0, len(vb), size=(B, len(vb)))
    ta, tb = stdm(va, ba, ia), stdm(vb, bb, ib)
    return 100 * (sa - sb), (1 - sb) / (1 - sa), 100 * (ta - tb), (1 - tb) / (1 - ta)


for m in MODELS:
    q["hit"] = load_hit(m, q.index).astype(float)
    rng = np.random.default_rng(0)
    for conj, base0 in (("todos", q), ("sem_sessoes", q[~q.sessao.to_numpy()])):
        for est in ("all", "fq_easy", "fq_medium", "fq_hard"):
            base = base0 if est == "all" else base0[base0.fq == est[3:]]
            r = base.groupby(["race", "PID"]).hit.mean()
            va, vb = r.loc["BRANCA"], r.loc["PARDA"]
            ia, ib = idp.reindex(va.index), idp.reindex(vb.index)
            specs = [("bruto", None, None)]
            for cg in ("VEREADOR", "PREFEITO_VICE", "OUTROS"):
                specs.append((f"so_{cg}", cg, None))
            specs += [("pad_idade", None, "faixa"), ("pad_cargo", None, "cargo"), ("pad_cargo_x_idade", None, "cx")]
            for nome_s, so_cargo, por in specs:
                a, b_ = va.to_numpy(), vb.to_numpy()
                xa, xb = ia, ib
                if so_cargo is not None:
                    ma, mb = (ia.cargo == so_cargo).to_numpy(), (ib.cargo == so_cargo).to_numpy()
                    a, b_, xa, xb = a[ma], b_[mb], ia[ma], ib[mb]
                if len(a) < 200 or len(b_) < 200:
                    rowsC.append({"modelo": m, "conjunto": conj, "estrato": est, "analise": nome_s,
                                  "ids_B": len(a), "ids_P": len(b_)})
                    continue
                if por is None:
                    bA = bB = None
                elif por == "cx":
                    bA = (xa.cargo + "|" + xa.faixa).to_numpy()
                    bB = (xb.cargo + "|" + xb.faixa).to_numpy()
                else:
                    bA, bB = xa[por].to_numpy(), xb[por].to_numpy()
                d0, r0, d, rr = contraste_id(a, b_, bA, bB, rng)
                p1 = float(np.nanmean(d <= 0))
                rowsC.append({"modelo": m, "conjunto": conj, "estrato": est, "analise": nome_s,
                              "ids_B": len(a), "ids_P": len(b_), "d": d0, "d_lo": np.nanpercentile(d, 2.5),
                              "d_hi": np.nanpercentile(d, 97.5), "razao": r0, "razao_lo": np.nanpercentile(rr, 2.5),
                              "razao_hi": np.nanpercentile(rr, 97.5), "p2": 2 * min(p1, 1 - p1)})
    log(f"C {m} ok")
C = pd.DataFrame(rowsC)
print("\n=== C. Branca-Parda (rank-1 medio por identidade, p.p.): bruto, dentro de cada cargo, e padronizado por")
print("idade, cargo e cargo x idade (pesos = identidades dos dois grupos); celulas com < 200 identidades sem teste")
print("controle: todos/all/bruto deve repetir 071 (AdaFace 8.37 p.p., razao 1.357)")
for conj in ("todos", "sem_sessoes"):
    for est in ("all", "fq_easy", "fq_medium", "fq_hard"):
        print(f"\n--- {conj} | {est}")
        x = C[(C.conjunto == conj) & (C.estrato == est)].drop(columns=["conjunto", "estrato"])
        print(x.round(4).to_string(index=False))

print("\n073_sessoes_openset_padronizado_confund done")
