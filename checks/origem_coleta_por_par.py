"""070: de onde vem cada par identidade-video das consultas do v2: rodada (1 ou 2) e via da busca (search,
channel-first, legacy, merge_legacy_v2, rodada 2 direta, sessao plenaria sem casamento de nome).
So leitura; imprime contagens de pares, identidades e frames, e o numero de videos guardados por candidato.
"""
import json
from collections import Counter

import pandas as pd

AV = "/nobackup3/face_rec_pep/UFPR_PEs/aval_v2_completa"
CK = "/home/adsouza/pipelineV2/checkpoints"
pd.set_option("display.width", 250)

q = pd.read_parquet(f"{AV}/data/queries.parquet", columns=["PID", "VIDEO_ID", "DS_COR_RACA"])
q["PID"] = q.PID.astype(str)
pares = q.groupby(["PID", "VIDEO_ID"]).agg(frames=("PID", "size"), raca=("DS_COR_RACA", "first")).reset_index()
print(f"frames {len(q)} | pares {len(pares)} | PIDs {pares.PID.nunique()} | videos {pares.VIDEO_ID.nunique()}")

origem = {}
for rodada, arq in ((1, "checkpoint_fase1_busca.json"), (2, "checkpoint_fase1_busca_r2.json")):
    d = json.load(open(f"{CK}/{arq}"))
    vias, ntop, nnamed, nsess = Counter(), Counter(), Counter(), Counter()
    for pid, e in d.items():
        if not isinstance(e, dict):
            continue
        top = e.get("top", [])
        via = e.get("via")
        vias[via] += 1
        ntop[len(top)] += 1
        nm = [t for t in top if t.get("name_matched", True)]
        nnamed[len(nm)] += 1
        nsess[len(top) - len(nm)] += 1
        for t in top:
            sessao = not t.get("name_matched", True)
            origem.setdefault((str(pid), t["video_id"]), (rodada, via, "sessao" if sessao else "nome"))
    print(f"\n=== rodada {rodada}: {len(d)} entradas")
    print("via:", vias.most_common())
    print("videos guardados por candidato:", sorted(ntop.items()))
    print("  com casamento de nome:", sorted(nnamed.items()))
    print("  sessoes sem casamento de nome:", sorted(nsess.items()))

o = pares.apply(lambda r: origem.get((r.PID, r.VIDEO_ID), (0, "nao encontrado", "-")), axis=1)
pares["rodada"] = [x[0] for x in o]
pares["via"] = [x[1] for x in o]
pares["tipo"] = [x[2] for x in o]
t = pares.groupby(["rodada", "via", "tipo"]).agg(pares=("PID", "size"), pids=("PID", "nunique"),
                                                   frames=("frames", "sum"))
t["frac_frames"] = (t.frames / t.frames.sum()).round(4)
print("\n=== pares de consulta por origem")
print(t.to_string())
print("\n=== fracao dos frames por origem e grupo (coluna)")
g = pares[pares.raca.isin(["BRANCA", "PARDA", "PRETA"])]
print(pd.crosstab([g.rodada, g.tipo], g.raca, values=g.frames, aggfunc="sum", normalize="columns").round(4).to_string())
print("\n070_origem_coleta done")
