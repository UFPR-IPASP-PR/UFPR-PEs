"""071: robustez dos contrastes Branca-Parda e Branca-Preta a retirada dos videos de sessao plenaria da rodada 2
guardados sem casamento de nome (18,3% dos frames; job 070). Rank-1 medio por identidade, bruto, IC por bootstrap de
identidades (B=2000), razao de erros; 7 modelos; todos os frames, estratos de dificuldade e tercis CLIB-FIQA.
Tambem: rank-1 dentro dos frames de sessao, por grupo. So leitura.
"""
import json

import numpy as np
import pandas as pd

AV = "/nobackup3/face_rec_pep/UFPR_PEs/aval_v2_completa"
CK = "/home/adsouza/pipelineV2/checkpoints"
MODELS = ["adaface", "kprpe", "topofr", "lvface", "magface", "curricularface", "elasticface"]
B = 2000
pd.set_option("display.width", 250)
pd.set_option("display.max_rows", 500)

q = pd.read_parquet(f"{AV}/data/queries.parquet", columns=["key", "PID", "VIDEO_ID", "DS_COR_RACA"]).set_index("key")
q["PID"] = q.PID.astype(str)
sessao = set()
for arq in ("checkpoint_fase1_busca.json", "checkpoint_fase1_busca_r2.json"):
    for pid, e in json.load(open(f"{CK}/{arq}")).items():
        if isinstance(e, dict):
            for t in e.get("top", []):
                if not t.get("name_matched", True):
                    sessao.add((str(pid), t["video_id"]))
# um par so conta como sessao sem nome se nao tiver vindo tambem de uma busca com nome
com_nome = set()
for arq in ("checkpoint_fase1_busca.json", "checkpoint_fase1_busca_r2.json"):
    for pid, e in json.load(open(f"{CK}/{arq}")).items():
        if isinstance(e, dict):
            for t in e.get("top", []):
                if t.get("name_matched", True):
                    com_nome.add((str(pid), t["video_id"]))
sessao -= com_nome
q["sessao"] = [(p, v) in sessao for p, v in zip(q.PID, q.VIDEO_ID)]
for e, f in (("cs", "estratos_cs.npz"), ("fq", "estratos_fiqaq_tercis.npz")):
    s = np.load(f"{AV}/output/{f}")
    q[e] = pd.Series(s["estrato"].astype(str), index=s["keys"].astype(str))
print(f"frames {len(q)} | frames de sessao sem nome {q.sessao.sum()} ({q.sessao.mean():.4f}) "
      f"| PIDs que ficam sem nenhum frame ao retirar: "
      f"{q.groupby('PID').sessao.all().sum()}")
for g in ("BRANCA", "PARDA", "PRETA"):
    s = q[q.DS_COR_RACA == g]
    print(f"  {g}: frac frames sessao {s.sessao.mean():.4f} | PIDs {s.PID.nunique()} -> "
          f"{s[~s.sessao].PID.nunique()} sem sessoes")

rng = np.random.default_rng(0)
rows = []
for m in MODELS:
    pf = np.load(f"{AV}/output/cs/perframe_{m}.npz")
    q["hit"] = pd.Series(pf["hit"], index=pf["keys"].astype(str)).reindex(q.index).astype(float)
    assert q.hit.notna().all()
    for conj, base in (("todos", q), ("sem_sessoes", q[~q.sessao]), ("so_sessoes", q[q.sessao])):
        for est, sel in (("all", None), ("cs_medium", ("cs", "medium")), ("cs_hard", ("cs", "hard")),
                         ("fq_easy", ("fq", "easy")), ("fq_medium", ("fq", "medium")), ("fq_hard", ("fq", "hard"))):
            sub = base if sel is None else base[base[sel[0]] == sel[1]]
            r = sub.groupby(["DS_COR_RACA", "PID"]).hit.mean()
            out = {"modelo": m, "conjunto": conj, "estrato": est}
            bt = {}
            for g in ("BRANCA", "PARDA", "PRETA"):
                v = r.loc[g].to_numpy()
                out[f"r1_{g}"], out[f"n_{g}"] = v.mean(), len(v)
                bt[g] = v[rng.integers(0, len(v), size=(B, len(v)))].mean(1)
            for g in ("PARDA", "PRETA"):
                d = 100 * (bt["BRANCA"] - bt[g])
                ra = (1 - bt[g]) / (1 - bt["BRANCA"])
                out[f"d_{g}"] = 100 * (out["r1_BRANCA"] - out[f"r1_{g}"])
                out[f"d_{g}_lo"], out[f"d_{g}_hi"] = np.percentile(d, [2.5, 97.5])
                out[f"ra_{g}"] = (1 - out[f"r1_{g}"]) / (1 - out["r1_BRANCA"])
                out[f"ra_{g}_lo"], out[f"ra_{g}_hi"] = np.percentile(ra, [2.5, 97.5])
            rows.append(out)
    print(f"{m} ok", flush=True)
R = pd.DataFrame(rows)
cols = ["modelo", "conjunto", "estrato", "n_BRANCA", "n_PARDA", "n_PRETA", "r1_BRANCA", "r1_PARDA", "r1_PRETA",
        "d_PARDA", "d_PARDA_lo", "d_PARDA_hi", "ra_PARDA", "ra_PARDA_lo", "ra_PARDA_hi",
        "d_PRETA", "d_PRETA_lo", "d_PRETA_hi", "ra_PRETA", "ra_PRETA_lo", "ra_PRETA_hi"]
for est in R.estrato.unique():
    print(f"\n=== estrato {est}")
    print(R[R.estrato == est][cols].round(4).to_string(index=False))
print("\ncontrole: 'todos/all' deve repetir o bruto do 058/060 (AdaFace d_PARDA = 8.37 p.p., razao 1.357)")
print("\n071_sem_sessoes done")
