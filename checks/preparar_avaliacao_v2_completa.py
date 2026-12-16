"""039: preparo da avaliacao dos modelos com TODOS os frames selected do v2 (pre-validacao manual).

Escreve so em AV (pasta nova no /nobackup3). Le o checkpoint da fase 3, os bboxes.json dos pares aceitos,
os jpg do sdb SO dos frames que o 026 ainda nao detectou, e (so leitura) a base do 026 e a galeria v3full
em /nobackup1.

censo     : pares ACEITO do checkpoint -> data/frames.csv (so selected, com bbox do alvo) e data/pares.csv
novos     : frames da lista sem deteccao no 026: redetecta (antelopev2 SCRFD 640, igual ao 026), casa com a bbox
            do alvo por IoU >= 0,5, alinha 112 e grava os recortes em BLOCOS (crops_novos/bloco_NNNNN.npz,
            BLOCO recortes por arquivo, RGB uint8), mais CLIB-FIQA de cada bloco. Retomavel por par.
finalizar : data/queries.parquet (+demografia), data/fontes.tsv (chave, origem do recorte, kps no recorte),
            data/keys.txt, data/keys_com_fiqa.txt, fiqa_scores.npz, data/gate_list.txt
"""
import argparse
import csv
import json
import os
import sys
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd

V3 = "/nobackup3/face_rec_pep/UFPR_PEs/dataset_v3"
AV = "/nobackup3/face_rec_pep/UFPR_PEs/aval_v2_completa"
CK3 = "/home/adsouza/pipelineV2/checkpoints/checkpoint_fase3_verificacao.json"
ANOT = "/nobackup1/adsouza/v2_anotacoes"
GAL = "/nobackup1/adsouza/galeria_v3full_emb2"
FIQA_DIR = "/home/adsouza/pipelineV2/attributes/FIQA"
DEMO = "/home/adsouza/pipelineV2/construction/politicos_PID_final_with2020.csv"
MODELS = ("arcface", "adaface", "lvface", "kprpe", "curricularface", "elasticface", "magface", "topofr")
LM_COLS = [f"lm{k}_{a}" for k in range(5) for a in ("x", "y")]
KPS_COLS = [f"kps{k}_{a}" for k in range(5) for a in ("x", "y")]
DET_SIZE, MIN_IOU, CROP = 640, 0.5, 112
BLOCO = 5000
ABORT_AFTER = 300
HARD_BAND = 0.30


def chave(pid, vid, frame):
    return f"{pid}/{vid}/{os.path.splitext(frame)[0]}.png"


def iou(a, b):
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def atomic_df(df, path, **kw):
    tmp = path + ".tmp"
    if path.endswith(".parquet"):
        df.to_parquet(tmp, index=False)
    else:
        df.to_csv(tmp, index=False, **kw)
    os.replace(tmp, path)


def carregar_ckpt(path):
    d = json.load(open(path, encoding="utf-8"))
    jl = os.path.splitext(path)[0] + ".jsonl"
    if os.path.exists(jl):
        for linha in open(jl, encoding="utf-8"):
            linha = linha.strip()
            if linha:
                try:
                    r = json.loads(linha)
                    d[r["k"]] = r["v"]
                except (ValueError, KeyError):
                    pass
    return d


def ler_jsonl_det(path):
    """par -> {FRAME: registro}; a ultima linha vence"""
    d = {}
    if os.path.exists(path):
        for linha in open(path):
            try:
                r = json.loads(linha)
            except ValueError:
                continue
            d.setdefault(r["par"], {}).update({f["FRAME"]: f for f in r["frames"]})
    return d


# ---------------------------------------------------------------- censo
def cmd_censo(a):
    data = f"{AV}/data"
    os.makedirs(data, exist_ok=True)
    dest = f"{data}/frames.csv"
    if os.path.exists(dest):
        print(f"censo ja existe, mantendo: {dest}")
        return
    t0 = time.time()
    d = carregar_ckpt(CK3)
    aceitos = sorted(k for k, v in d.items() if v.get("status") == "ACEITO")
    print(f"pares ACEITO no checkpoint: {len(aceitos)} | PIDs {len({k.split('|')[0] for k in aceitos})} | "
          f"{time.time() - t0:.0f}s", flush=True)
    st, pastas = Counter(), Counter()
    seguidas = 0
    with open(dest + ".tmp", "w", newline="") as ff, open(f"{data}/pares.csv.tmp", "w", newline="") as fp:
        wf, wp = csv.writer(ff), csv.writer(fp)
        wf.writerow(["PID", "VIDEO_ID", "FRAME", "janela", "sim_alvo", "n_rostos", "x1", "y1", "x2", "y2"])
        wp.writerow(["PID", "VIDEO_ID", "n_selected", "n_discarded", "bboxes_json"])
        for i, k in enumerate(aceitos, 1):
            pid, vid = k.split("|", 1)
            n = Counter()
            try:
                bb = json.load(open(f"{V3}/frames/{pid}/{vid}/bboxes.json", encoding="utf-8"))
                seguidas = 0
                ok = 1
            except FileNotFoundError:
                bb, ok = {}, 0
                st["sem_bboxes_json"] += 1
            except OSError as e:
                seguidas += 1
                if seguidas >= ABORT_AFTER:
                    raise SystemExit(f"ABORTADO: {seguidas} falhas de leitura seguidas ({e}); disco fora?")
                bb, ok = {}, 0
                st["bboxes_ilegivel"] += 1
            for nome, info in bb.items():
                pasta = info.get("pasta", "?")
                n[pasta] += 1
                pastas[pasta] += 1
                if pasta != "selected":
                    continue
                alvo = next((r for r in info.get("faces", []) if r.get("alvo")), None)
                if alvo is None:
                    st["selected_sem_alvo"] += 1
                    continue
                x1, y1, x2, y2 = alvo["bbox"]
                wf.writerow([pid, vid, nome, info.get("janela"), alvo["sim_alvo"], len(info.get("faces", [])),
                             x1, y1, x2, y2])
            wp.writerow([pid, vid, n["selected"], n["discarded"], ok])
            if i % 5000 == 0:
                print(f"  {i}/{len(aceitos)} pares | {time.time() - t0:.0f}s", flush=True)
    os.replace(f"{data}/pares.csv.tmp", f"{data}/pares.csv")
    os.replace(dest + ".tmp", dest)
    print(f"frames por pasta: {dict(pastas)} | ocorrencias: {dict(st)} | {time.time() - t0:.0f}s")


def lista_selected():
    f = pd.read_csv(f"{AV}/data/frames.csv", dtype={"PID": str, "VIDEO_ID": str, "janela": str})
    with np.load(f"{GAL}/arcface_gallery.npz", allow_pickle=False) as g:
        gal = {str(x) for x in g["keys"]}
    for m in MODELS[1:]:
        with np.load(f"{GAL}/{m}_gallery.npz", allow_pickle=False) as g:
            gal &= {str(x) for x in g["keys"]}
    dentro = f["PID"].isin(gal)
    print(f"selected: {len(f)} frames | {f['PID'].nunique()} PIDs | fora da galeria (8 modelos): "
          f"{int((~dentro).sum())} frames, {f.loc[~dentro, 'PID'].nunique()} PIDs")
    return f[dentro].reset_index(drop=True)


# ---------------------------------------------------------------- novos
def cmd_novos(a):
    import cv2
    import torch
    from PIL import Image
    from insightface.utils import face_align
    sys.path.insert(0, FIQA_DIR)
    sys.path.insert(0, "/home/adsouza/pipelineV2/construction")
    from clib_fiqa import ClibFiqa, prepare_image
    from common import get_face_app

    blocos = f"{AV}/crops_novos"
    os.makedirs(blocos, exist_ok=True)
    det_path, fq_path = f"{AV}/deteccao_novos.jsonl", f"{AV}/clibfiqa_novos.jsonl"
    f = lista_selected()
    old = ler_jsonl_det(f"{ANOT}/deteccao.jsonl")
    novos_feitos = ler_jsonl_det(det_path)
    tem026 = np.array([fr in old.get(f"{p}/{v}", {}) for p, v, fr in zip(f["PID"], f["VIDEO_ID"], f["FRAME"])])
    print(f"com deteccao no 026: {int(tem026.sum())} | sem: {int((~tem026).sum())}", flush=True)
    fal = f[~tem026]
    grupos = [(k, g) for k, g in fal.groupby(["PID", "VIDEO_ID"], sort=True) if f"{k[0]}/{k[1]}" not in novos_feitos]
    print(f"pares a detectar: {len(grupos)} ({sum(len(g) for _, g in grupos)} frames) | ja feitos nesta base: "
          f"{len(novos_feitos)} pares", flush=True)
    if a.limit:
        grupos = grupos[:a.limit]
    if not grupos:
        return

    app = get_face_app(DET_SIZE, gpu_id=a.gpu, modules=("detection",), require_cuda=True)
    fiqa = ClibFiqa(device=f"cuda:{a.gpu}")
    n_bloco = len([x for x in os.listdir(blocos) if x.endswith(".npz")])
    buf_keys, buf_crops, buf_regs = [], [], []
    st = Counter()
    seguidas = 0
    n_fr = 0
    t0 = time.time()

    def gravar_bloco():
        nonlocal n_bloco, buf_keys, buf_crops, buf_regs
        if not buf_regs:
            return
        nome = f"bloco_{n_bloco:05d}.npz"
        if buf_keys:
            tmp = f"{blocos}/{nome}.tmp"
            with open(tmp, "wb") as fh:
                np.savez(fh, keys=np.array(buf_keys, dtype=np.str_), crops=np.stack(buf_crops))
            os.replace(tmp, f"{blocos}/{nome}")
            # CLIB-FIQA dos recortes do bloco (mesma entrada que o 026: recorte 112 RGB)
            with open(fq_path, "a") as fq:
                for i in range(0, len(buf_keys), 128):
                    lote = [prepare_image(Image.fromarray(c))[0] for c in buf_crops[i:i + 128]]
                    for k, r in zip(buf_keys[i:i + 128], fiqa.score_tensors(torch.stack(lote))):
                        fq.write(json.dumps({"k": k, "status": "ok", **r}) + "\n")
            n_bloco += 1
        with open(det_path, "a") as fh:
            for par, regs in buf_regs:
                for r in regs:
                    if r.get("status") == "ok":
                        r["crop"] = f"B:{nome}:{r.pop('_row')}"
                fh.write(json.dumps({"par": par, "frames": regs}) + "\n")
        buf_keys, buf_crops, buf_regs = [], [], []

    with ThreadPoolExecutor(max_workers=2) as pool:
        for i, ((pid, vid), g) in enumerate(grupos, 1):
            base = f"{V3}/frames/{pid}/{vid}/selected"
            frames = list(g["FRAME"])
            boxes = g[["x1", "y1", "x2", "y2"]].to_numpy(float)
            regs = []
            for fr, alvo, img in zip(frames, boxes, pool.map(cv2.imread, [f"{base}/{x}" for x in frames])):
                n_fr += 1
                rec = {"FRAME": fr, "origem": "job039"}
                if img is None:
                    rec["status"] = "frame_ilegivel"
                    seguidas += 1
                    if seguidas >= ABORT_AFTER:
                        gravar_bloco()
                        raise SystemExit(f"ABORTADO: {seguidas} frames ilegiveis seguidos; disco fora?")
                else:
                    seguidas = 0
                    faces = app.get(img)
                    rec["rostos"] = [{"bbox": [round(float(x), 2) for x in fc.bbox],
                                      "det": round(float(fc.det_score), 4)} for fc in faces]
                    bi = max(range(len(faces)), key=lambda j: iou(faces[j].bbox, alvo), default=None)
                    sc = iou(faces[bi].bbox, alvo) if bi is not None else 0.0
                    rec["iou"] = round(sc, 4)
                    if sc < MIN_IOU:
                        rec["status"] = "sem_rosto_casado"
                    else:
                        best = faces[bi]
                        kps = np.asarray(best.kps, np.float32)
                        crop = face_align.norm_crop(img, kps, image_size=CROP)
                        rec.update(status="ok", alvo_idx=bi, bbox=[round(float(x), 2) for x in best.bbox],
                                   kps=[[round(float(x), 2), round(float(y), 2)] for x, y in kps],
                                   det_score=round(float(best.det_score), 4), _row=len(buf_keys))
                        buf_keys.append(chave(pid, vid, fr))
                        buf_crops.append(np.ascontiguousarray(crop[:, :, ::-1]))
                st[rec["status"]] += 1
                regs.append(rec)
            buf_regs.append((f"{pid}/{vid}", regs))
            if len(buf_keys) >= BLOCO:
                gravar_bloco()
            if i % 500 == 0 or i == len(grupos):
                el = time.time() - t0
                print(f"  {i}/{len(grupos)} pares | {n_fr} frames | {n_fr / el:.1f} frames/s | blocos {n_bloco} | "
                      f"{dict(st)}", flush=True)
    gravar_bloco()
    print(f"novos: {n_fr} frames em {time.time() - t0:.0f}s | {dict(st)} | blocos {n_bloco}")


# ---------------------------------------------------------------- finalizar
def cmd_finalizar(a):
    from insightface.utils import face_align
    saida = a.saida or AV
    data = f"{saida}/data"
    os.makedirs(data, exist_ok=True)
    f = lista_selected()
    old = ler_jsonl_det(f"{ANOT}/deteccao.jsonl")
    new = ler_jsonl_det(f"{AV}/deteccao_novos.jsonl")
    regs, st = [], Counter()
    for pid, vid, fr in zip(f["PID"], f["VIDEO_ID"], f["FRAME"]):
        par = f"{pid}/{vid}"
        x, origem = old.get(par, {}).get(fr), "026"
        if x is None:
            x, origem = new.get(par, {}).get(fr), "039"
        if x is None:
            st["sem_deteccao"] += 1
            regs.append({"status": "sem_deteccao", "origem": None})
            continue
        st[f"{origem}:{x['status']}"] += 1
        r = {"status": x["status"], "origem": origem, "iou": x.get("iou"), "det_score": x.get("det_score"),
             "crop_src": x.get("crop"), "n_det": len(x["rostos"]) if "rostos" in x else np.nan}
        for k, (px, py) in enumerate(x.get("kps") or []):
            r[f"lm{k}_x"], r[f"lm{k}_y"] = px, py
        regs.append(r)
    print(f"deteccao: {dict(st)}")
    if st["sem_deteccao"]:
        raise SystemExit(f"ABORTADO: {st['sem_deteccao']} frames sem deteccao; o passo 'novos' terminou?")
    q = pd.concat([f, pd.DataFrame(regs, index=f.index)], axis=1)
    q = q[q["status"] == "ok"].copy()
    q["banda"] = np.where(q["sim_alvo"] < HARD_BAND, "0.25-0.30", ">=0.30")
    q["key"] = [chave(p, v, fr) for p, v, fr in zip(q["PID"], q["VIDEO_ID"], q["FRAME"])]
    assert q["key"].is_unique, "chaves repetidas"
    q["crop_path"] = f"{AV}/crops_root/" + q["key"]   # caminho virtual: so serve para key = relpath(crop_path, root)

    demo = pd.read_csv(DEMO, sep=";", dtype=str, usecols=["PID", "DS_GENERO", "DS_COR_RACA", "ANO_ELEICAO",
                                                           "DT_NASCIMENTO"]).drop_duplicates("PID")
    q = q.merge(demo, on="PID", how="left", validate="many_to_one")
    print(f"PIDs sem demografia: {q.loc[q['DS_COR_RACA'].isna(), 'PID'].nunique()}")

    lms = q[LM_COLS].to_numpy(np.float32).reshape(-1, 5, 2)
    kps = np.empty_like(lms)
    for i, x in enumerate(lms):
        m = face_align.estimate_norm(x, image_size=112)
        kps[i] = x @ m[:, :2].T + m[:, 2]
    kps = kps.reshape(-1, 10)
    # pngs antes dos blocos, e cada bloco contiguo (o embed carrega um bloco por vez)
    bloco = q["crop_src"].where(q["crop_src"].str.startswith("B:"), "").str.split(":").str[1].fillna("")
    ordem = np.lexsort((bloco.to_numpy(), (bloco != "").to_numpy()))
    with open(f"{data}/fontes.tsv.tmp", "w") as fh:
        for i in ordem:
            fh.write(q["key"].iat[i] + "\t" + q["crop_src"].iat[i] + "\t" +
                     "\t".join(f"{v:.6f}" for v in kps[i]) + "\n")
    os.replace(f"{data}/fontes.tsv.tmp", f"{data}/fontes.tsv")
    atomic_df(q[["key"]], f"{data}/keys.txt", header=False)
    atomic_df(q, f"{data}/queries.parquet")
    amostra = q[q["origem"] == "026"].sample(200, random_state=0)["crop_src"]
    atomic_df(amostra.to_frame(), f"{data}/gate_list.txt", header=False)

    # CLIB-FIQA: 026 para os antigos, 039 para os novos
    alvo, sc, at = set(q["key"]), {}, {}
    for path in (f"{ANOT}/clibfiqa.jsonl", f"{AV}/clibfiqa_novos.jsonl"):
        for linha in open(path):
            try:
                r = json.loads(linha)
            except ValueError:
                continue
            k = r["k"] if r["k"].endswith(".png") else chave(*r["k"].split("/", 2))
            if k in alvo and r.get("status") == "ok":
                sc[k] = float(r["quality_score"])
                at[k] = [r.get(c) for c in ("blur", "occlusion", "pose", "expression", "illumination")]
    com = [k for k in q["key"] if k in sc]
    v = np.array([sc[k] for k in com], np.float32)
    meta = json.load(open(f"{ANOT}/meta.json"))
    stamp = {"model": "clibfiqa", "weights": meta.get("fiqa_weights"), "sha256": meta.get("fiqa_weights_sha256"),
             "input": meta.get("fiqa_input"), "n": len(com)}
    with open(f"{saida}/fiqa_scores.npz.tmp", "wb") as fh:
        np.savez(fh, keys=np.array(com, dtype=np.str_), embeddings=v.reshape(-1, 1),
                 stamp=np.array(json.dumps(stamp), dtype=np.str_))
    os.replace(f"{saida}/fiqa_scores.npz.tmp", f"{saida}/fiqa_scores.npz")
    a_df = pd.DataFrame([[k] + at[k] for k in com], columns=["key", "blur", "occlusion", "pose", "expression",
                                                              "illumination"])
    atomic_df(a_df, f"{data}/fiqa_atributos.parquet")
    with open(f"{data}/keys_com_fiqa.txt", "w") as fh:
        fh.write("\n".join(com) + "\n")

    print(f"\nTOTAL: {len(q)} frames | PIDs {q['PID'].nunique()} | pares {q.groupby(['PID', 'VIDEO_ID']).ngroups}")
    print(f"FIQA: {len(com)}/{len(q)} ({100 * len(com) / len(q):.2f}%) | quantis p20 {np.quantile(v, .2):.4f} "
          f"p33 {np.quantile(v, 1/3):.4f} p67 {np.quantile(v, 2/3):.4f} p75 {np.quantile(v, .75):.4f}")
    print("por origem do recorte:", q["origem"].value_counts().to_dict())
    print("por banda:", q["banda"].value_counts().to_dict())
    print("raca/cor (PIDs):", q.drop_duplicates("PID")["DS_COR_RACA"].value_counts(dropna=False).to_dict())
    print("genero (PIDs):", q.drop_duplicates("PID")["DS_GENERO"].value_counts(dropna=False).to_dict())
    print("ano da eleicao (PIDs):", q.drop_duplicates("PID")["ANO_ELEICAO"].value_counts(dropna=False).to_dict())
    fp = q.groupby("PID").size()
    print(f"frames por PID: mediana {int(fp.median())} | p90 {int(fp.quantile(.9))} | max {int(fp.max())}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("etapa", choices=["censo", "novos", "finalizar"])
    p.add_argument("--gpu", type=int, default=0)
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--saida", default=None, help="finalizar: pasta alternativa para data/ e fiqa_scores.npz")
    a = p.parse_args()
    {"censo": cmd_censo, "novos": cmd_novos, "finalizar": cmd_finalizar}[a.etapa](a)


if __name__ == "__main__":
    main()
