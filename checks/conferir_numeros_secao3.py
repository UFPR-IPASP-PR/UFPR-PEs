"""059: confere numeros das secoes III e IV.C do paper contra os dados. So leitura.
Catalogo/galeria (105.050 / 104.772 / 278), composicao racial da galeria, duplicatas (titulo e nome+nascimento),
pares identidade-video, percentis do glintr100 nos cortes 0,30 e 0,60, tercis e quantis 20/75.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

H = Path.home() / "pipelineV2"
AV = Path("/nobackup3/face_rec_pep/UFPR_PEs/aval_v2_completa")

print("=== 1. catalogo e galeria")
cat = pd.read_csv(H / "construction/politicos_PID_final_with2020.csv", sep=";", dtype=str)
print(f"linhas no catalogo: {len(cat):,} | PIDs unicos: {cat.PID.nunique():,}")
gal = json.load(open(H / "embeddings/gallery_r100_v3full_index.json"))
sem = json.load(open(H / "embeddings/gallery_sem_face_v3full.json"))
print(f"galeria (index): {len(gal):,} | sem face (json): {len(sem) if hasattr(sem, '__len__') else sem}")
c1 = cat.drop_duplicates("PID").set_index("PID")
gpids = pd.Index(list(gal.keys()))
print(f"PIDs da galeria fora do catalogo: {len(gpids.difference(c1.index))} | catalogo fora da galeria: {len(c1.index.difference(gpids))}")
r = c1.loc[c1.index.intersection(gpids), "DS_COR_RACA"].value_counts()
print("galeria por raca/cor (%):")
print((100 * r / r.sum()).round(2).to_string())
print(r.to_string())

print("\n=== 2. duplicatas no catalogo")
t = c1.NR_TITULO_ELEITORAL_CANDIDATO.dropna()
t = t[~t.isin(["", "#NULO#", "-1", "#NE", "0"])]
vc = t.value_counts()
print(f"titulos sob 2+ PIDs: {(vc > 1).sum()} (PIDs envolvidos: {vc[vc > 1].sum()})")
k = c1.NM_CANDIDATO.str.strip().str.upper() + "|" + c1.DT_NASCIMENTO.str.strip()
kv = k.value_counts()
pares = int(sum(n * (n - 1) // 2 for n in kv[kv > 1]))
print(f"grupos nome+nascimento com 2+ PIDs: {(kv > 1).sum()} | pares: {pares}")
mesmo_tit = 0
for chave in kv[kv > 1].index:
    tt = c1.loc[k == chave, "NR_TITULO_ELEITORAL_CANDIDATO"]
    mesmo_tit += int(tt.nunique() < len(tt))
print(f"desses grupos, com titulo repetido dentro (ja contados acima): {mesmo_tit}")

print("\n=== 3. consultas")
q = pd.read_parquet(AV / "data/queries.parquet", columns=["PID", "VIDEO_ID", "sim_alvo"])
print(f"frames {len(q):,} | PIDs {q.PID.nunique():,} | pares PID-video {len(q[['PID', 'VIDEO_ID']].drop_duplicates()):,} | videos {q.VIDEO_ID.nunique():,}")
s = q.sim_alvo.to_numpy(np.float64)
print(f"sim_alvo: min {s.min():.4f} max {s.max():.4f} nan {np.isnan(s).sum()}")
print(f"frac <= 0.30: {100 * np.mean(s <= 0.30):.2f}% | frac < 0.60: {100 * np.mean(s < 0.60):.2f}% | frac >= 0.60: {100 * np.mean(s >= 0.60):.2f}%")
print("quantis 1/3, 2/3:", np.round(np.quantile(s, [1 / 3, 2 / 3]), 4), "| 0.20, 0.75:", np.round(np.quantile(s, [0.20, 0.75]), 4))
e = np.load(AV / "output/estratos_cs.npz")
u, n = np.unique(e["estrato"].astype(str), return_counts=True)
print("estratos_cs (%):", {a: round(100 * b / n.sum(), 2) for a, b in zip(u, n)})

print("\n059_numeros_secao3 done")
