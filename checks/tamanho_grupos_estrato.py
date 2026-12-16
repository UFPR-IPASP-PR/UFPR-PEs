"""057: PIDs e frames de consulta por raca/cor x estrato, nos tres esquemas (ArcFace cs, CLIB-FIQA tercis e 20/75). So leitura."""
import os
from pathlib import Path

import numpy as np
import pandas as pd

AV = Path("/nobackup3/face_rec_pep/UFPR_PEs/aval_v2_completa")
ROOT = str(AV / "crops_root")
LIMIAR = 200

q = pd.read_parquet(AV / "data/queries.parquet", columns=["PID", "crop_path", "DS_COR_RACA"])
q["key"] = [os.path.relpath(p, ROOT) for p in q["crop_path"]]
print(f"queries: {len(q):,} frames, {q.PID.nunique():,} PIDs")

for esq in ("cs", "fiqaq_tercis", "fiqaq_2075"):
    s = np.load(AV / f"output/estratos_{esq}.npz")
    st = pd.DataFrame({"key": s["keys"].astype(str), "estrato": s["estrato"].astype(str)})
    df = q.merge(st, on="key", how="inner", validate="one_to_one")
    print(f"\n=== {esq}: {len(st):,} chaves no arquivo, {len(df):,} casadas com queries")
    pids = df.pivot_table(index="DS_COR_RACA", columns="estrato", values="PID", aggfunc="nunique", fill_value=0)
    frames = df.pivot_table(index="DS_COR_RACA", columns="estrato", values="PID", aggfunc="size", fill_value=0)
    ordem = [c for c in ("easy", "medium", "hard") if c in pids.columns] + [c for c in pids.columns if c not in ("easy", "medium", "hard")]
    pids, frames = pids[ordem], frames[ordem]
    pids["all"] = df.groupby("DS_COR_RACA").PID.nunique()
    frames["all"] = df.groupby("DS_COR_RACA").size()
    print("PIDs:")
    print(pids.sort_values("all", ascending=False).to_string())
    print("frames:")
    print(frames.sort_values("all", ascending=False).to_string())
    abaixo = [(g, e, int(pids.loc[g, e])) for g in ("BRANCA", "PARDA", "PRETA") if g in pids.index
              for e in pids.columns if pids.loc[g, e] < LIMIAR]
    print(f"celulas Branca/Parda/Preta com menos de {LIMIAR} PIDs: {abaixo if abaixo else 'nenhuma'}")
    print("soma PIDs por estrato (um PID pode estar em varios estratos):", pids.sum().to_dict())

print("\n057_n_grupo_estrato done")
