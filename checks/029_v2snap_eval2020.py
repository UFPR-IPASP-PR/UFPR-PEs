"""029: amostra do snapshot v2 (20261110) = amostra do 024 + PIDs que ficaram fora dela (sem galeria alinhada
112, quase todos eleitos de 2020), com a mesma regra. Le /home, /nobackup1 e bboxes.json do /nobackup3; escreve
so em OUT.

amostra   : regra do 023 (todos os frames 0,25-0,30 + ate 5 por par, seed 0) aplicada SO aos PIDs fora do 024,
            para os 417.920 do 024 continuarem um subconjunto intacto. Crops e landmarks vem do 026
            (deteccao.jsonl); bbox do alvo vem do bboxes.json da verificacao, como no 024. Monta a raiz unica de
            crops (symlink por PID), a lista, o arquivo de kps e o parquet de queries com demografia nova
fiqa      : scores CLIB-FIQA (clibfiqa.jsonl do 026) no formato de embeddings, uma chave por frame da lista
subgaleria: galeria nova restrita as chaves de outra (controle contra o 024)
"""
import argparse
import csv
import json
import os
import sys
from collections import Counter

import numpy as np
import pandas as pd

V3 = "/nobackup3/face_rec_pep/UFPR_PEs/dataset_v3"
MB = "/home/adsouza/pipelineV2/model-benchmark"
SNAP = f"{MB}/v2snap_20261110/frames.csv"
G112 = f"{MB}/data/gallery_aligned112_index.csv"
EV024 = "/nobackup1/adsouza/v2snap_20261110_eval"
Q024 = f"{EV024}/data/queries_v2snap_bbox.parquet"
ANOT = "/nobackup1/adsouza/v2_anotacoes"
DEMO = "/home/adsouza/pipelineV2/construction/politicos_PID_final_with2020.csv"
LM_COLS = [f"lm{k}_{a}" for k in range(5) for a in ("x", "y")]
KPS_COLS = [f"kps{k}_{a}" for k in range(5) for a in ("x", "y")]
HARD_BAND, K, SEED = 0.30, 5, 0


def atomic(df, path, **kw):
    tmp = path + ".tmp"
    if path.endswith(".parquet"):
        df.to_parquet(tmp, index=False)
    else:
        df.to_csv(tmp, index=False, **kw)
    os.replace(tmp, path)


def chave(pid, vid, frame):
    return f"{pid}/{vid}/{os.path.splitext(frame)[0]}.png"


def cmd_amostra(a):
    from insightface.utils import face_align
    data, root = f"{a.out}/data", f"{a.out}/crops_root"
    os.makedirs(data, exist_ok=False)
    os.makedirs(root, exist_ok=False)

    q024 = pd.read_parquet(Q024)
    q024 = q024[q024["status"] == "ok"].copy()
    pids024 = set(q024["PID"])
    print(f"024: {len(q024)} frames | {q024['PID'].nunique()} PIDs")

    f = pd.read_csv(SNAP, dtype={"PID": str, "VIDEO_ID": str, "janela": str})
    sel = f[f["pasta"] == "selected"].copy()
    g = pd.read_csv(G112, dtype={"PID": str}, usecols=["PID", "status"])
    g_ok = set(g.loc[g["status"] == "ok", "PID"])
    fora = sel[~sel["PID"].isin(g_ok)].copy()
    assert not (set(fora["PID"]) & pids024), "PID fora da galeria alinhada aparece no 024"
    print(f"selected fora do 024: {len(fora)} frames | pares {fora.groupby(['PID', 'VIDEO_ID']).ngroups} | "
          f"PIDs {fora['PID'].nunique()}")

    fora["banda"] = np.where(fora["sim_alvo"] < HARD_BAND, "0.25-0.30", ">=0.30")
    hard = fora[fora["banda"] == "0.25-0.30"]
    resto = fora[fora["banda"] != "0.25-0.30"].sample(frac=1.0, random_state=SEED)
    resto = resto.groupby(["PID", "VIDEO_ID"], sort=False).head(K)
    novo = pd.concat([hard, resto]).sort_values(["PID", "VIDEO_ID", "FRAME"]).reset_index(drop=True)
    novo["motivo"] = np.where(novo["banda"] == "0.25-0.30", "faixa_dificil", f"ate_{K}_por_par")
    print(f"amostra nova: {len(novo)} frames | PIDs {novo['PID'].nunique()} | por banda {novo['banda'].value_counts().to_dict()}")

    pares = set(zip(novo["PID"], novo["VIDEO_ID"]))
    det = {}
    with open(f"{ANOT}/deteccao.jsonl") as fh:
        for linha in fh:
            try:
                r = json.loads(linha)
            except ValueError:
                continue
            pid, vid = r["par"].split("/", 1)
            if (pid, vid) in pares:
                d = det.setdefault((pid, vid), {})
                d.update({x["FRAME"]: x for x in r["frames"]})
    regs, st = [], Counter()
    for pid, vid, fr in zip(novo["PID"], novo["VIDEO_ID"], novo["FRAME"]):
        x = det.get((pid, vid), {}).get(fr)
        if x is None:
            st["sem_deteccao"] += 1
            regs.append({"status": "sem_deteccao"})
            continue
        st[x["status"]] += 1
        r = {"status": x["status"], "iou": x.get("iou"), "det_score": x.get("det_score"), "crop_src": x.get("crop")}
        for k, (px, py) in enumerate(x.get("kps") or []):
            r[f"lm{k}_x"], r[f"lm{k}_y"] = px, py
        regs.append(r)
    novo = pd.concat([novo, pd.DataFrame(regs, index=novo.index)], axis=1)
    print(f"deteccao do 026 na amostra nova: {dict(st)}")
    if st["sem_deteccao"]:
        raise SystemExit(f"ABORTADO: {st['sem_deteccao']} frames da amostra nova sem deteccao; o 026 terminou?")
    novo = novo[novo["status"] == "ok"].copy()

    box, stb = {}, Counter()
    for (pid, vid), gg in novo.groupby(["PID", "VIDEO_ID"], sort=True):
        try:
            bb = json.load(open(f"{V3}/frames/{pid}/{vid}/bboxes.json"))
        except OSError:
            stb["bboxes_ilegivel"] += len(gg)
            continue
        for fr in gg["FRAME"]:
            alvo = next((x for x in bb.get(fr, {}).get("faces", []) if x.get("alvo")), None)
            stb["ok" if alvo else "sem_alvo"] += 1
            if alvo:
                box[(pid, vid, fr)] = alvo["bbox"]
    vals = [box.get(t, [None] * 4) for t in zip(novo["PID"], novo["VIDEO_ID"], novo["FRAME"])]
    novo[["x1", "y1", "x2", "y2"]] = pd.DataFrame(vals, index=novo.index)
    print(f"bbox da verificacao (amostra nova): {dict(stb)}")

    q024["origem"] = "024"
    q024["crop_src"] = q024["crop_path"]
    novo["origem"] = "fora_024"
    cols = ["PID", "VIDEO_ID", "FRAME", "janela", "sim_alvo", "n_rostos", "banda", "motivo", "status", "iou",
            "det_score", "crop_src", "x1", "y1", "x2", "y2", "origem"] + LM_COLS
    q = pd.concat([q024[cols], novo[cols]], ignore_index=True)
    q["key"] = [chave(p, v, fr) for p, v, fr in zip(q["PID"], q["VIDEO_ID"], q["FRAME"])]
    assert q["key"].is_unique, "chaves repetidas"
    q["crop_path"] = root + "/" + q["key"]

    demo = pd.read_csv(DEMO, sep=";", dtype=str, usecols=["PID", "DS_GENERO", "DS_COR_RACA", "ANO_ELEICAO"])
    dup = demo["PID"].duplicated().sum()
    demo = demo.drop_duplicates("PID")
    antigos = q024.drop_duplicates("PID").set_index("PID")["DS_COR_RACA"]
    novos_r = demo.set_index("PID")["DS_COR_RACA"].reindex(antigos.index)
    print(f"demografia: {DEMO} | PIDs repetidos no csv: {dup} | raca/cor diferente do 024 nos PIDs do 024: "
          f"{int((novos_r.fillna('?') != antigos.fillna('?')).sum())}")
    q = q.merge(demo, on="PID", how="left", validate="many_to_one")
    print(f"PIDs sem demografia: {q.loc[q['DS_COR_RACA'].isna(), 'PID'].nunique()}")

    # raiz unica: um symlink por PID para a pasta de crops de onde ele veio (023 ou 026)
    origem_pid = {}
    for pid, src in zip(q["PID"], q["crop_src"]):
        origem_pid.setdefault(pid, set()).add(os.path.dirname(os.path.dirname(os.path.dirname(src))))
    mistos = [p for p, s in origem_pid.items() if len(s) > 1]
    if mistos:
        raise SystemExit(f"ABORTADO: {len(mistos)} PIDs com crops em mais de uma pasta, ex.: {mistos[:3]}")
    for pid, s in origem_pid.items():
        os.symlink(f"{next(iter(s))}/{pid}", f"{root}/{pid}")
    faltando = [p for p in q["crop_path"].sample(min(2000, len(q)), random_state=0) if not os.path.isfile(p)]
    print(f"symlinks: {len(origem_pid)} PIDs | crops conferidos 2000, ausentes {len(faltando)}")
    if faltando:
        raise SystemExit(f"ABORTADO: crops ausentes, ex.: {faltando[:3]}")

    lms = q[LM_COLS].to_numpy(np.float32).reshape(-1, 5, 2)
    kps = []
    for x in lms:
        m = face_align.estimate_norm(x, image_size=112)
        kps.append(x @ m[:, :2].T + m[:, 2])
    out_k = pd.DataFrame(np.stack(kps).reshape(-1, 10), columns=KPS_COLS)
    out_k.insert(0, "path", q["crop_path"].to_numpy())
    atomic(out_k, f"{data}/kps_queries.csv")
    atomic(q[["key"]], f"{data}/queries_crops_rel.txt", header=False)
    atomic(q.drop(columns=["key"]), f"{data}/queries.parquet")
    q.loc[q["origem"] == "024", ["key"]].to_csv(f"{data}/keys_024.txt", index=False, header=False)

    print(f"\nTOTAL: {len(q)} frames | PIDs {q['PID'].nunique()} | pares {q.groupby(['PID', 'VIDEO_ID']).ngroups}")
    print("por origem:", q["origem"].value_counts().to_dict())
    print("por banda:", q["banda"].value_counts().to_dict())
    print("raca/cor (PIDs):", q.drop_duplicates("PID")["DS_COR_RACA"].value_counts(dropna=False).to_dict())
    print("ano da eleicao (PIDs):", q.drop_duplicates("PID")["ANO_ELEICAO"].value_counts(dropna=False).to_dict())


def cmd_fiqa(a):
    keys = [l.strip() for l in open(f"{a.out}/data/queries_crops_rel.txt") if l.strip()]
    alvo = set(keys)
    sc, st, meta = {}, Counter(), {}
    with open(f"{ANOT}/clibfiqa.jsonl") as fh:
        for linha in fh:
            try:
                r = json.loads(linha)
            except ValueError:
                continue
            pid, vid, fr = r["k"].split("/", 2)
            k = chave(pid, vid, fr)
            if k in alvo:
                if r.get("status") == "ok":
                    sc[k] = float(r["quality_score"])
                st[r.get("status")] += 1
    meta = json.load(open(f"{ANOT}/meta.json"))
    com = [k for k in keys if k in sc]
    print(f"FIQA: {len(com)}/{len(keys)} frames com score ({100 * len(com) / len(keys):.2f}%) | status {dict(st)}")
    v = np.array([sc[k] for k in com], np.float32)
    print(f"quality_score: p20 {np.quantile(v, 0.2):.4f} | p33 {np.quantile(v, 1/3):.4f} | mediana {np.median(v):.4f} | "
          f"p67 {np.quantile(v, 2/3):.4f} | p75 {np.quantile(v, 0.75):.4f}")
    stamp = {"model": "clibfiqa", "weights": meta.get("fiqa_weights"), "sha256": meta.get("fiqa_weights_sha256"),
             "input": meta.get("fiqa_input"), "n": len(com)}
    with open(f"{a.out}/fiqa_scores.npz.tmp", "wb") as fh:
        np.savez(fh, keys=np.array(com, dtype=np.str_), embeddings=v.reshape(-1, 1),
                 stamp=np.array(json.dumps(stamp), dtype=np.str_))
    os.replace(f"{a.out}/fiqa_scores.npz.tmp", f"{a.out}/fiqa_scores.npz")
    with open(f"{a.out}/data/keys_com_fiqa.txt", "w") as fh:
        fh.write("\n".join(com) + "\n")
    if len(com) < len(keys):
        print(f"AVISO: {len(keys) - len(com)} frames sem FIQA ficam fora dos relatorios por qualidade")


def cmd_subgaleria(a):
    with np.load(a.ref, allow_pickle=False) as d:
        ref = {str(k) for k in d["keys"]}
    with np.load(a.nova, allow_pickle=False) as d:
        k = np.array([str(x) for x in d["keys"]])
        e, s = d["embeddings"], str(d["stamp"])
    m = np.isin(k, list(ref))
    with open(a.dest + ".tmp", "wb") as fh:
        np.savez(fh, keys=k[m].astype(np.str_), embeddings=e[m], stamp=np.array(s, dtype=np.str_))
    os.replace(a.dest + ".tmp", a.dest)
    print(f"subgaleria {os.path.basename(a.dest)}: {int(m.sum())} de {len(k)} chaves (ref {len(ref)})")


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    for n in ("amostra", "fiqa"):
        sub.add_parser(n).add_argument("--out", required=True)
    s = sub.add_parser("subgaleria")
    s.add_argument("--nova", required=True)
    s.add_argument("--ref", required=True)
    s.add_argument("--dest", required=True)
    a = p.parse_args()
    {"amostra": cmd_amostra, "fiqa": cmd_fiqa, "subgaleria": cmd_subgaleria}[a.cmd](a)


if __name__ == "__main__":
    main()
