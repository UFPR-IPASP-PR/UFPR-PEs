"""060: (a) causa dos PIDs do catalogo fora da galeria que nao estao na lista sem-face; (b) contraste principal sem o estrato hard.
So leitura.
"""
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

H = Path.home() / "pipelineV2"
AV = Path("/nobackup3/face_rec_pep/UFPR_PEs/aval_v2_completa")
GALDIR = Path("/nobackup3/face_rec_pep/UFPR_PEs/dataset_v3/image_gallery")
MODELS = ["kprpe", "adaface", "topofr", "lvface", "magface", "curricularface", "elasticface"]
B = 2000

print("=== a. PIDs do catalogo fora da galeria")
cat = pd.read_csv(H / "construction/politicos_PID_final_with2020.csv", sep=";", dtype=str).set_index("PID")
gal = set(json.load(open(H / "embeddings/gallery_r100_v3full_index.json")))
sem = set(map(str, json.load(open(H / "embeddings/gallery_sem_face_v3full.json"))))
fora = [p for p in cat.index if p not in gal]
outros = [p for p in fora if p not in sem]
print(f"fora da galeria: {len(fora)} | na lista sem-face: {len([p for p in fora if p in sem])} | outros: {len(outros)}")
print(f"sem-face que estao na galeria (nao deveria haver): {len(sem & gal)}")
arquivos = {}
for f in os.listdir(GALDIR):
    arquivos.setdefault(f.split(".")[0].split("_")[0], []).append(f)
print(f"arquivos em image_gallery: {sum(len(v) for v in arquivos.values())} | PIDs distintos: {len(arquivos)}")
o = cat.loc[outros]
o = o.assign(tem_arquivo=[p in arquivos for p in outros],
             arquivo=[";".join(arquivos.get(p, [])) for p in outros],
             tem_url=o.URL_FOTO.fillna("").str.strip().ne("").to_numpy())
print(o.groupby(["tem_arquivo", "tem_url"]).size().to_string())
print(o[["ANO_ELEICAO", "SG_UF", "DS_CARGO", "tem_arquivo", "arquivo", "tem_url"]].to_string())
for p in outros:
    for f in arquivos.get(p, []):
        print(f"  {f}: {os.path.getsize(GALDIR / f)} bytes")

print("\n=== b. contraste principal sem o estrato hard (rank-1 medio por identidade, bruto)")
q = pd.read_parquet(AV / "data/queries.parquet", columns=["key", "PID", "DS_COR_RACA"]).set_index("key")
s = np.load(AV / "output/estratos_cs.npz")
q["estrato"] = pd.Series(s["estrato"].astype(str), index=s["keys"].astype(str))
assert q.estrato.notna().all()
rng = np.random.default_rng(0)
rows = []
for m in MODELS:
    pf = np.load(AV / f"output/cs/perframe_{m}.npz")
    q["hit"] = pd.Series(pf["hit"], index=pf["keys"].astype(str)).reindex(q.index).astype(float)
    for nome, sub in (("todos", q), ("sem_hard", q[q.estrato != "hard"])):
        r = sub.groupby(["DS_COR_RACA", "PID"]).hit.mean()
        out = {"modelo": m, "conjunto": nome}
        bt = {}
        for g in ("BRANCA", "PARDA"):
            v = r.loc[g].to_numpy()
            out[f"r1_{g}"] = v.mean()
            out[f"n_{g}"] = len(v)
            bt[g] = v[rng.integers(0, len(v), size=(B, len(v)))].mean(1)
        d = 100 * (bt["BRANCA"] - bt["PARDA"])
        ra = (1 - bt["PARDA"]) / (1 - bt["BRANCA"])
        out["d_pp"] = 100 * (out["r1_BRANCA"] - out["r1_PARDA"])
        out["d_lo"], out["d_hi"] = np.percentile(d, [2.5, 97.5])
        out["razao"] = (1 - out["r1_PARDA"]) / (1 - out["r1_BRANCA"])
        out["razao_lo"], out["razao_hi"] = np.percentile(ra, [2.5, 97.5])
        rows.append(out)
R = pd.DataFrame(rows)
pd.set_option("display.width", 250)
print(R.round(4).to_string(index=False))
print("\ncontrole: 'todos' deve repetir o bruto do 058 (AdaFace d = 8.37 p.p., razao 1.357)")
print("\n060_galeria64_sem_hard done")
