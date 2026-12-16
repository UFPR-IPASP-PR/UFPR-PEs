"""024 (passo 0): acrescenta a bbox do alvo (x1,y1,x2,y2) as queries do v2snap. So le o sdb.

O group_diff.py usa y2-y1 (altura do rosto) para os quartis de tamanho. A bbox vem do bboxes.json
da verificacao, a mesma que o 023 usou para casar o rosto. Escreve um parquet novo ao lado do original.
"""
import json
import os
import sys
from collections import Counter

import pandas as pd

V3 = "/nobackup3/face_rec_pep/UFPR_PEs/dataset_v3"
src, dst = sys.argv[1], sys.argv[2]
if os.path.exists(dst):
    raise SystemExit(f"ja existe, nao sobrescrevo: {dst}")
q = pd.read_parquet(src)
st = Counter()
box = {}
for (pid, vid), g in q[q["status"] == "ok"].groupby(["PID", "VIDEO_ID"], sort=True):
    try:
        with open(f"{V3}/frames/{pid}/{vid}/bboxes.json") as fh:
            bb = json.load(fh)
    except OSError as e:
        st["bboxes_ilegivel"] += len(g)
        print(f"  {pid}/{vid}: {e}")
        continue
    for fr in g["FRAME"]:
        alvo = next((x for x in bb.get(fr, {}).get("faces", []) if x.get("alvo")), None)
        if alvo is None:
            st["sem_alvo"] += 1
            continue
        box[(pid, vid, fr)] = alvo["bbox"]
        st["ok"] += 1
cols = ["x1", "y1", "x2", "y2"]
vals = [box.get((p, v, f), [None] * 4) for p, v, f in zip(q["PID"], q["VIDEO_ID"], q["FRAME"])]
q[cols] = pd.DataFrame(vals, index=q.index, columns=cols)
tmp = dst + ".tmp"
q.to_parquet(tmp, index=False)
os.replace(tmp, dst)
ok = q[q["status"] == "ok"]
print(f"bbox: {dict(st)} | queries ok sem bbox: {int(ok['y1'].isna().sum())}")
print(f"altura do rosto (px) nos ok: p10 {ok['y2'].sub(ok['y1']).quantile(0.1):.0f} | "
      f"mediana {ok['y2'].sub(ok['y1']).median():.0f} | p90 {ok['y2'].sub(ok['y1']).quantile(0.9):.0f}")
print(f"gravado {dst}")
