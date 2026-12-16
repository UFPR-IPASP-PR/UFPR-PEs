"""061: numeros para as tabelas que faltam no paper. So leitura.
  a. condicoes de captura por grupo (frames por estrato, altura do rosto, |yaw proxy|, CLIB-FIQA)
  b. demografia das identidades de consulta (raca/cor x genero e faixa de idade na eleicao)
  c. margem (score do retrato proprio - melhor score de outro retrato) por grupo, 7 modelos
"""
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, "/home/adsouza/pipelineV2/model-benchmark")
import group_diff as gd  # noqa: E402

AV = "/nobackup3/face_rec_pep/UFPR_PEs/aval_v2_completa"
OUT40 = f"{AV}/output"
CAT = "/home/adsouza/pipelineV2/construction/politicos_PID_final_with2020.csv"
MODELS = ["adaface", "kprpe", "topofr", "lvface", "magface", "curricularface", "elasticface"]
GR = ["BRANCA", "PARDA", "PRETA"]
B = 2000
pd.set_option("display.width", 250)
pd.set_option("display.max_columns", 40)

q = pd.read_parquet(f"{AV}/data/queries.parquet", columns=["key", "PID", "DS_COR_RACA", "y1", "y2"] + gd.LM_COLS)
q["race"] = q.DS_COR_RACA.map(gd.nfc_upper)
lm = q[gd.LM_COLS].to_numpy(np.float64).reshape(-1, 5, 2)
left, right, nose = lm[:, 0], lm[:, 1], lm[:, 2]
axis = right - left
q["yaw"] = np.abs(((nose - (left + right) / 2) * axis).sum(1) / np.maximum((axis * axis).sum(1), 1e-9))
q["face_h"] = q.y2 - q.y1
q = q[["key", "PID", "race", "yaw", "face_h"]].set_index("key")
for e, f in (("cs", "estratos_cs.npz"), ("fq", "estratos_fiqaq_tercis.npz")):
    s = np.load(f"{OUT40}/{f}")
    q[e] = pd.Series(s["estrato"].astype(str), index=s["keys"].astype(str))
fz = np.load(f"{AV}/fiqa_scores.npz")
q["fiqa"] = pd.Series(fz["embeddings"][:, 0], index=fz["keys"].astype(str))
print(f"frames {len(q)} | PIDs {q.PID.nunique()} | sem cs {q.cs.isna().sum()} | sem fq {q.fq.isna().sum()} "
      f"| sem fiqa {q.fiqa.isna().sum()}")

print("\n=== a. condicoes de captura por grupo (frames)")
rows = []
for g in GR + ["todos"]:
    s = q if g == "todos" else q[q.race == g]
    r = {"grupo": g, "frames": len(s), "pids": s.PID.nunique()}
    for e in ("easy", "medium", "hard"):
        r[f"cs_{e}"] = (s.cs == e).mean()
    for e in ("easy", "medium", "hard"):
        r[f"fq_{e}"] = (s.fq == e).mean()
    r["h_p25"], r["h_med"], r["h_p75"] = s.face_h.quantile([.25, .5, .75]).to_numpy()
    r["h_lt80"] = (s.face_h < 80).mean()
    r["yaw_p25"], r["yaw_med"], r["yaw_p75"] = s.yaw.quantile([.25, .5, .75]).to_numpy()
    r["fiqa_media"] = s.fiqa.mean()
    r["fiqa_p25"], r["fiqa_med"], r["fiqa_p75"] = s.fiqa.quantile([.25, .5, .75]).to_numpy()
    rows.append(r)
print(pd.DataFrame(rows).set_index("grupo").T.round(4).to_string())
print("controle: fq_hard deve repetir 31.9% / 35.3% / 36.3%; <80 px 14.1% / 17.0% / 14.3%; media FIQA 0.594/0.582/0.578")

print("\n=== b. demografia das identidades de consulta (catalogo, linha do PID)")
cat = pd.read_csv(CAT, sep=";", dtype=str).set_index("PID")
assert cat.index.is_unique
pq = q.groupby("PID").race.first()
c = cat.reindex(pq.index)
print(f"PIDs de consulta {len(pq)} | sem linha no catalogo {c.ANO_ELEICAO.isna().sum()} | "
      f"raca consulta != catalogo {(c.DS_COR_RACA.map(gd.nfc_upper) != pq).sum()}")
nasc = pd.to_datetime(c.DT_NASCIMENTO, format="%d/%m/%Y", errors="coerce")
idade = c.ANO_ELEICAO.astype(float) - nasc.dt.year
print(f"sem data de nascimento valida: {nasc.isna().sum()} | idade min/max {idade.min()}/{idade.max()}")
d = pd.DataFrame({"race": pq, "genero": c.DS_GENERO.fillna("NA").map(gd.nfc_upper),
                  "idade": pd.cut(idade, [0, 30, 40, 50, 60, 70, 200], right=False,
                                  labels=["<30", "30-39", "40-49", "50-59", "60-69", "70+"])})
print("\nraca/cor (n e fracao)")
vc = d.race.value_counts()
print(pd.DataFrame({"n": vc, "frac": (vc / len(d)).round(4)}).to_string())
print("\ngenero x raca (n)")
print(pd.crosstab(d.genero, d.race, margins=True).to_string())
print("\ngenero x raca (fracao da coluna)")
print(pd.crosstab(d.genero, d.race, normalize="columns").round(4).to_string())
print("\nfaixa de idade na eleicao x raca (fracao da coluna)")
print(pd.crosstab(d.idade, d.race, normalize="columns").round(4).to_string())
print("\nidade na eleicao por raca (mediana)")
print(pd.Series(idade.to_numpy(), index=d.race).groupby(level=0).median().to_string())
print("\ncargo x raca (fracao da coluna)")
print(pd.crosstab(c.DS_CARGO.reindex(d.index).map(gd.nfc_upper), d.race, normalize="columns").round(4).to_string())

print("\n=== c. margem = score do retrato proprio - melhor score de outro retrato (revisao_046)")
rng = np.random.default_rng(0)
rows = []
for m in MODELS:
    z = np.load(f"{AV}/revisao_046/{m}_t1/perframe_openset_{m}.npz", allow_pickle=True)
    mg = pd.Series(z["s_own"] - z["s_alheio"], index=z["keys"].astype(str)).reindex(q.index)
    assert mg.notna().all()
    for est, sel in (("all", np.ones(len(q), bool)), ("fq_easy", (q.fq == "easy").to_numpy()),
                     ("fq_medium", (q.fq == "medium").to_numpy()), ("fq_hard", (q.fq == "hard").to_numpy())):
        sub = q.loc[sel, ["PID", "race"]].assign(mg=mg.to_numpy()[sel])
        r = {"modelo": m, "estrato": est}
        bt = {}
        for g in GR:
            s = sub[sub.race == g]
            r[f"p25_{g}"], r[f"med_{g}"], r[f"p75_{g}"] = s.mg.quantile([.25, .5, .75]).to_numpy()
            r[f"neg_{g}"] = (s.mg <= 0).mean()
            v = s.groupby("PID").mg.mean().to_numpy()
            r[f"id_{g}"] = v.mean()
            bt[g] = v[rng.integers(0, len(v), size=(B, len(v)))].mean(1)
        for g in ("PARDA", "PRETA"):
            dd = bt["BRANCA"] - bt[g]
            r[f"d_{g}"] = r["id_BRANCA"] - r[f"id_{g}"]
            r[f"d_{g}_lo"], r[f"d_{g}_hi"] = np.percentile(dd, [2.5, 97.5])
        rows.append(r)
    print(f"{m} ok")
R = pd.DataFrame(rows)
print(R.round(4).to_string(index=False))
print("controle: neg_* (margem <= 0) ~ 1 - rank-1 por frame do grupo (AdaFace all: Branca ~0.059, Parda ~0.083)")
print("\n061_tabelas_grupo3 done")
