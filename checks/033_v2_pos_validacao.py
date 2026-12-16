"""033: prepara a reavaliacao v2 com a validacao manual (frame_validator).

Variantes (cada uma numa subpasta de --out):
  sem_fp     amostra inteira do 029 menos os frames marcados false_positive
  validados  so PIDs ja anotados no frame_validator, menos os frames marcados false_positive
Para cada variante grava: keys.txt, estratos_cs.npz (mesmos cortes 0,60/0,30 do 029, so filtrados),
fiqa_scores.npz filtrado (os quantis sao recalculados no .sh sobre o subconjunto) e resumo.json.
Le so; escreve na pasta --out (nova).
"""
import argparse
import json
import os
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

EV = "/nobackup1/adsouza/v2snap_eval2020"
ANN = Path.home() / "pipelineV2/construction/frame_validator/annotations"


def gravar_npz(path, **arrays):
    with open(path + ".tmp", "wb") as fh:
        np.savez(fh, **arrays)
    os.replace(path + ".tmp", path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=False)

    pids_ann, fp, tipos, por_anot = set(), set(), Counter(), Counter()
    for f in ANN.glob("*.json"):
        r = json.loads(f.read_text())
        pid = str(r.get("pid", f.stem))
        pids_ann.add(pid)
        por_anot[r.get("annotator", "?")] += 1
        for e in r.get("errors", []):
            tipos[e["type"]] += 1
            if e["type"] == "false_positive":
                p = e["path"].split("/")
                fp.add(f"{p[0]}/{p[1]}/{os.path.splitext(p[-1])[0]}.png")
    print(f"anotacoes: {len(pids_ann)} PIDs | erros {dict(tipos)} | chaves FP {len(fp)}")

    q = pd.read_parquet(f"{EV}/data/queries.parquet", columns=["PID", "crop_path"])
    keys = np.array([os.path.relpath(p, f"{EV}/crops_root") for p in q.crop_path])
    pid = q.PID.astype(str).to_numpy()
    eh_fp = np.isin(keys, list(fp))
    anotado = np.isin(pid, list(pids_ann))
    print(f"amostra: {len(keys)} frames, {len(set(pid))} PIDs | PIDs anotados na amostra "
          f"{len(set(pid[anotado]))} ({anotado.sum()} frames) | frames marcados FP na amostra {eh_fp.sum()} "
          f"| FP marcados fora da amostra {len(fp) - eh_fp.sum()}")

    cs = np.load(f"{EV}/output/estratos_cs.npz")
    cs_map = dict(zip(cs["keys"].astype(str), range(len(cs["keys"]))))
    fz = np.load(f"{EV}/fiqa_scores.npz")
    fz_map = dict(zip(fz["keys"].astype(str), range(len(fz["keys"]))))
    est = cs["estrato"].astype(str)

    resumo = {}
    for nome, sel in (("sem_fp", ~eh_fp), ("validados", anotado & ~eh_fp)):
        d = f"{a.out}/{nome}"
        os.makedirs(d)
        k = keys[sel]
        with open(f"{d}/keys.txt", "w") as fh:
            fh.write("\n".join(k) + "\n")
        ic = np.array([cs_map[x] for x in k])
        gravar_npz(f"{d}/estratos_cs.npz", keys=cs["keys"][ic], estrato=cs["estrato"][ic], valor=cs["valor"][ic],
                   stamp=np.array(json.dumps({**json.loads(str(cs["stamp"])), "subconjunto": nome},
                                             ensure_ascii=False)))
        kf = [x for x in k if x in fz_map]
        iz = np.array([fz_map[x] for x in kf])
        gravar_npz(f"{d}/fiqa_scores.npz", keys=fz["keys"][iz], embeddings=fz["embeddings"][iz], stamp=fz["stamp"])
        with open(f"{d}/keys_com_fiqa.txt", "w") as fh:
            fh.write("\n".join(kf) + "\n")
        r = {"frames": int(sel.sum()), "pids": int(len(set(pid[sel]))), "com_fiqa": len(kf),
             "removidos_fp": int((eh_fp & (anotado if nome == "validados" else True)).sum()),
             "estratos_cs": dict(Counter(est[ic]))}
        resumo[nome] = r
        print(f"{nome}: {r}")
    resumo["por_anotador_pids"] = dict(por_anot)
    with open(f"{a.out}/resumo.json", "w") as fh:
        json.dump(resumo, fh, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()
