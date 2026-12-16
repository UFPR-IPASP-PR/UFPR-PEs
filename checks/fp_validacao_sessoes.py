"""072: taxa de falso positivo da validacao manual por grupo, separando os frames dos videos de sessao plenaria
guardados sem casamento de nome (rodada 2) dos demais; tambem por faixa de similaridade, e falsos negativos
recuperados por 1000 selected. Responde se a contaminacao por outra pessoa difere entre grupos nesses videos.
So leitura (mesma leitura das anotacoes do 046, B6).
"""
import glob
import json
import os
import re

import numpy as np
import pandas as pd

AV = "/nobackup3/face_rec_pep/UFPR_PEs/aval_v2_completa"
CK = "/home/adsouza/pipelineV2/checkpoints"
ANN = "/home/adsouza/pipelineV2/construction/frame_validator/annotations"
GR = ["BRANCA", "PARDA", "PRETA"]
pd.set_option("display.width", 250)

q = pd.read_parquet(f"{AV}/data/queries.parquet", columns=["key", "PID", "VIDEO_ID", "sim_alvo", "DS_COR_RACA"])
q["PID"] = q.PID.astype(str)
sess, nome = set(), set()
for arq in ("checkpoint_fase1_busca.json", "checkpoint_fase1_busca_r2.json"):
    for pid, e in json.load(open(f"{CK}/{arq}")).items():
        if isinstance(e, dict):
            for t in e.get("top", []):
                (nome if t.get("name_matched", True) else sess).add((str(pid), t["video_id"]))
sess -= nome
q["sessao"] = [(p, v) in sess for p, v in zip(q.PID, q.VIDEO_ID)]

fp, fn, anot = set(), [], set()
for f in glob.glob(f"{ANN}/*.json"):
    try:
        r = json.load(open(f))
    except ValueError:
        continue
    pid = str(r.get("pid", os.path.basename(f)[:-5]))
    anot.add(pid)
    for e in r.get("errors", []):
        p = e["path"].split("/")
        if e["type"] == "false_positive":
            fp.add(f"{p[0]}/{p[1]}/{os.path.splitext(p[-1])[0]}.png")
        elif e["type"] == "false_negative":
            fn.append((p[0], p[1]))
a = q[q.PID.isin(anot)].copy()
a["fp"] = a.key.isin(fp)
print(f"PIDs anotados {len(anot)} | frames selected anotados {len(a)} | FP casados {a.fp.sum()} de {len(fp)}")
print("controle: taxa FP geral por grupo deve repetir o 046 B6 (0.0073 / 0.0134 / 0.0077)")
print(a[a.DS_COR_RACA.isin(GR)].groupby("DS_COR_RACA").fp.mean().round(4).to_string())

fn = pd.DataFrame(fn, columns=["PID", "VIDEO_ID"])
fn["sessao"] = [(p, v) in sess for p, v in zip(fn.PID, fn.VIDEO_ID)]
fn["raca"] = fn.PID.map(q.groupby("PID").DS_COR_RACA.first())

rows = []
for tipo, sel in (("sessao_sem_nome", a.sessao), ("demais", ~a.sessao)):
    for g in GR:
        s = a[sel & (a.DS_COR_RACA == g)]
        nfn = int(((fn.raca == g) & (fn.sessao == (tipo == "sessao_sem_nome"))).sum())
        r = {"tipo": tipo, "grupo": g, "pids": s.PID.nunique(), "selected": len(s), "fp": int(s.fp.sum()),
             "taxa_fp": s.fp.mean(), "fn_recuperados": nfn, "fn_por_1000": 1000 * nfn / max(1, len(s))}
        for nome_f, lo, hi in (("0,25-0,30", .25, .30), ("0,30-0,40", .30, .40), ("0,40-0,60", .40, .60),
                               (">=0,60", .60, 9)):
            t = s[(s.sim_alvo >= lo) & (s.sim_alvo < hi)]
            r[f"fp_{nome_f}"] = t.fp.mean() if len(t) else np.nan
            r[f"n_{nome_f}"] = len(t)
        rows.append(r)
R = pd.DataFrame(rows)
print("\n=== FP e FN por tipo de video e grupo (PIDs anotados)")
print(R.round(4).to_string(index=False))
print(f"\nfracao dos frames anotados que sao de sessao sem nome: {a.sessao.mean():.4f} "
      f"(na base inteira: {q.sessao.mean():.4f})")
print("\n072_fp_sessoes done")
