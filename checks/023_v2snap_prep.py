"""023: preparacao da avaliacao dos modelos no snapshot v2 (20261110). Le /nobackup3, escreve so em OUT.

amostra   : frames.csv do snapshot (no /home) -> amostra estratificada (sem tocar no sdb)
            selected, PID com galeria alinhada 112; ate K frames por par + todos com sim_alvo < 0.30
crops     : para cada par da amostra le bboxes.json e os jpg do sdb, redetecta (antelopev2 SCRFD 640,
            o mesmo da verificacao), casa com a bbox do alvo por IoU, alinha 112 e grava png em OUT/crops.
            Retomavel por par (OUT/crops_log.jsonl). Aborta se o disco parar de responder.
finalizar : OUT/data/queries_v2snap.parquet (+demografia), queries_v2snap_crops_rel.txt,
            kps_queries_v2snap.csv (mesmos formatos do v1full)
"""
import argparse
import json
import os
import sys
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd

V3 = "/nobackup3/face_rec_pep/UFPR_PEs/dataset_v3"
MB = "/home/adsouza/pipelineV2/model-benchmark"
SNAP = f"{MB}/v2snap_20261110"
G112 = f"{MB}/data/gallery_aligned112_index.csv"
DEMO = "/nobackup3/face_rec_pep/UFPR_PEs/politicos_PID_completo.csv"
LM_COLS = [f"lm{k}_{a}" for k in range(5) for a in ("x", "y")]
KPS_COLS = [f"kps{k}_{a}" for k in range(5) for a in ("x", "y")]
HARD_BAND = 0.30
ABORT_AFTER = 300  # falhas de leitura seguidas


def iou(a, b):
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def atomic(df, path, **kw):
    tmp = path + ".tmp"
    if path.endswith(".parquet"):
        df.to_parquet(tmp, index=False)
    else:
        df.to_csv(tmp, index=False, **kw)
    os.replace(tmp, path)


def cmd_amostra(a):
    os.makedirs(f"{a.out}/data", exist_ok=True)
    dest = f"{a.out}/data/amostra.parquet"
    if os.path.exists(dest):
        print(f"amostra ja existe, mantendo: {dest}")
        return
    t0 = time.time()
    f = pd.read_csv(f"{SNAP}/frames.csv", dtype={"PID": str, "VIDEO_ID": str, "janela": str})
    print(f"frames.csv: {len(f)} linhas | {time.time() - t0:.0f}s", flush=True)
    sel = f[f["pasta"] == "selected"].copy()
    g = pd.read_csv(G112, dtype={"PID": str}, usecols=["PID", "status"])
    g_ok = set(g.loc[g["status"] == "ok", "PID"])
    print(f"selected: {len(sel)} | pares: {sel.groupby(['PID', 'VIDEO_ID']).ngroups} | PIDs: {sel['PID'].nunique()}")
    fora = sel[~sel["PID"].isin(g_ok)]
    sel = sel[sel["PID"].isin(g_ok)]
    print(f"fora (PID sem galeria alinhada, 2020): {len(fora)} frames, {fora['PID'].nunique()} PIDs")
    print(f"com galeria: {len(sel)} frames | pares: {sel.groupby(['PID', 'VIDEO_ID']).ngroups} | PIDs: {sel['PID'].nunique()}")

    sel["banda"] = np.where(sel["sim_alvo"] < HARD_BAND, "0.25-0.30", ">=0.30")
    hard = sel[sel["banda"] == "0.25-0.30"]
    resto = sel[sel["banda"] != "0.25-0.30"].sample(frac=1.0, random_state=a.seed)
    resto = resto.groupby(["PID", "VIDEO_ID"], sort=False).head(a.k)
    amo = pd.concat([hard, resto]).sort_values(["PID", "VIDEO_ID", "FRAME"]).reset_index(drop=True)
    amo["motivo"] = np.where(amo["banda"] == "0.25-0.30", "faixa_dificil", f"ate_{a.k}_por_par")

    print(f"\nAMOSTRA: {len(amo)} frames | pares: {amo.groupby(['PID', 'VIDEO_ID']).ngroups} | PIDs: {amo['PID'].nunique()}")
    print("por banda de sim_alvo:", amo["banda"].value_counts().to_dict())
    faixas = pd.cut(amo["sim_alvo"], [0.25, 0.30, 0.40, 0.50, 0.60, 0.70, 1.01], right=False)
    print("por faixa de sim_alvo (amostra):", faixas.value_counts().sort_index().to_dict())
    faixas_all = pd.cut(sel["sim_alvo"], [0.25, 0.30, 0.40, 0.50, 0.60, 0.70, 1.01], right=False)
    print("por faixa de sim_alvo (todos selected c/ galeria):", faixas_all.value_counts().sort_index().to_dict())
    print("frames por PID (amostra): mediana", int(amo.groupby("PID").size().median()),
          "| p90", int(amo.groupby("PID").size().quantile(0.9)), "| max", int(amo.groupby("PID").size().max()))
    print("frames com 2+ rostos:", int((amo["n_rostos"] >= 2).sum()))
    atomic(amo, dest)
    print(f"gravado {dest} | {time.time() - t0:.0f}s")


def cmd_crops(a):
    import cv2
    from insightface.utils import face_align
    sys.path.insert(0, "/home/adsouza/pipelineV2/construction")
    from common import get_face_app

    amo = pd.read_parquet(f"{a.out}/data/amostra.parquet")
    log_path = f"{a.out}/crops_log.jsonl"
    feitos = set()
    if os.path.exists(log_path):
        with open(log_path) as fh:
            for linha in fh:
                try:
                    feitos.add(json.loads(linha)["par"])
                except (ValueError, KeyError):
                    pass
    grupos = [(k, g) for k, g in amo.groupby(["PID", "VIDEO_ID"], sort=True)
              if f"{k[0]}/{k[1]}" not in feitos]
    print(f"pares na amostra: {amo.groupby(['PID', 'VIDEO_ID']).ngroups} | ja feitos: {len(feitos)} | "
          f"a fazer: {len(grupos)} ({sum(len(g) for _, g in grupos)} frames)", flush=True)
    if a.limit:
        grupos = grupos[:a.limit]

    app = get_face_app(640, gpu_id=a.gpu, modules=("detection",), require_cuda=True)
    stats = Counter()
    seguidas = 0
    t0 = time.time()
    n_fr = 0
    with ThreadPoolExecutor(max_workers=4) as pool, open(log_path, "a") as log:
        for i, ((pid, vid), g) in enumerate(grupos, 1):
            base = f"{V3}/frames/{pid}/{vid}"
            try:
                with open(f"{base}/bboxes.json") as fh:
                    bb = json.load(fh)
                seguidas = 0
            except FileNotFoundError:
                bb = None
            except OSError as e:
                seguidas += 1
                stats["bboxes_ilegivel"] += 1
                if seguidas >= ABORT_AFTER:
                    raise SystemExit(f"ABORTADO: {seguidas} falhas de leitura seguidas ({e}); "
                                     f"disco provavelmente desmontado. Retomar depois relancando o job.")
                continue
            out_dir = f"{a.out}/crops/{pid}/{vid}"
            os.makedirs(out_dir, exist_ok=True)
            frames = list(g["FRAME"])
            paths = [f"{base}/selected/{fr}" for fr in frames]
            regs = []
            for fr, img in zip(frames, pool.map(cv2.imread, paths)):
                n_fr += 1
                rec = {"FRAME": fr}
                info = (bb or {}).get(fr)
                alvo = next((x for x in (info or {}).get("faces", []) if x.get("alvo")), None)
                if bb is None:
                    rec["status"] = "sem_bboxes_json"
                elif alvo is None:
                    rec["status"] = "sem_alvo_no_json"
                elif img is None:
                    rec["status"] = "frame_ilegivel"
                    seguidas += 1
                    if seguidas >= ABORT_AFTER:
                        raise SystemExit(f"ABORTADO: {seguidas} frames ilegiveis seguidos; disco "
                                         f"provavelmente desmontado. Retomar depois relancando o job.")
                else:
                    seguidas = 0
                    faces = app.get(img)
                    best = max(faces, key=lambda f: iou(f.bbox, alvo["bbox"]), default=None)
                    sc = iou(best.bbox, alvo["bbox"]) if best is not None else 0.0
                    rec["iou"] = round(sc, 4)
                    if sc < a.min_iou:
                        rec["status"] = "sem_rosto_casado"
                    else:
                        lms = np.asarray(best.kps, dtype=np.float32)
                        crop = face_align.norm_crop(img, lms, image_size=112)
                        dst = f"{out_dir}/{os.path.splitext(fr)[0]}.png"
                        tmp = dst[:-4] + ".tmp.png"
                        if cv2.imwrite(tmp, crop):
                            os.replace(tmp, dst)
                            rec.update(status="ok", crop_path=dst, det_score=round(float(best.det_score), 4),
                                       lms=[[round(float(x), 2), round(float(y), 2)] for x, y in lms])
                        else:
                            rec["status"] = "falha_gravar"
                stats[rec["status"]] += 1
                regs.append(rec)
            log.write(json.dumps({"par": f"{pid}/{vid}", "frames": regs}) + "\n")
            log.flush()
            if i % 1000 == 0 or i == len(grupos):
                el = time.time() - t0
                print(f"{i}/{len(grupos)} pares | {n_fr} frames | {n_fr / el:.1f} frames/s | "
                      f"{dict(stats)}", flush=True)
    print(f"crops: {dict(stats)} | {time.time() - t0:.0f}s")


def cmd_finalizar(a):
    from insightface.utils import face_align
    amo = pd.read_parquet(f"{a.out}/data/amostra.parquet")
    rows = []
    with open(f"{a.out}/crops_log.jsonl") as fh:
        for linha in fh:
            r = json.loads(linha)
            pid, vid = r["par"].split("/", 1)
            for fr in r["frames"]:
                d = {"PID": pid, "VIDEO_ID": vid, "FRAME": fr["FRAME"], "status": fr["status"],
                     "iou": fr.get("iou"), "det_score": fr.get("det_score"), "crop_path": fr.get("crop_path")}
                for k, (x, y) in enumerate(fr.get("lms") or []):
                    d[f"lm{k}_x"], d[f"lm{k}_y"] = x, y
                rows.append(d)
    c = pd.DataFrame(rows).drop_duplicates(["PID", "VIDEO_ID", "FRAME"], keep="last")
    q = amo.merge(c, on=["PID", "VIDEO_ID", "FRAME"], how="left", validate="one_to_one")
    q["status"] = q["status"].fillna("nao_processado")
    demo = pd.read_csv(DEMO, sep=";", dtype=str)
    cols = [x for x in ["PID", "DS_GENERO", "DS_COR_RACA", "ANO_ELEICAO"] if x in demo.columns]
    print("colunas de demografia usadas:", cols)
    q = q.merge(demo[cols].drop_duplicates("PID"), on="PID", how="left", validate="many_to_one")
    atomic(q, f"{a.out}/data/queries_v2snap.parquet")
    print("status:", q["status"].value_counts().to_dict())
    ok = q[q["status"] == "ok"].copy()
    print(f"crops ok: {len(ok)} | PIDs: {ok['PID'].nunique()} | pares: {ok.groupby(['PID', 'VIDEO_ID']).ngroups}")
    print("ok por banda:", ok["banda"].value_counts().to_dict())
    print("iou dos ok: p1", round(float(ok["iou"].quantile(0.01)), 3), "| mediana", round(float(ok["iou"].median()), 3))
    print("raca/cor (PIDs ok):", ok.drop_duplicates("PID")["DS_COR_RACA"].value_counts(dropna=False).to_dict())
    print("sem demografia (PIDs ok):", int(ok.drop_duplicates("PID")["DS_COR_RACA"].isna().sum()))

    root = f"{a.out}/crops"
    rel = ok["crop_path"].map(lambda p: os.path.relpath(p, root)).to_frame()
    atomic(rel, f"{a.out}/data/queries_v2snap_crops_rel.txt", header=False)
    lms = ok[LM_COLS].to_numpy(np.float32).reshape(-1, 5, 2)
    kps = []
    for x in lms:
        m = face_align.estimate_norm(x, image_size=112)
        kps.append(x @ m[:, :2].T + m[:, 2])
    out_k = pd.DataFrame(np.stack(kps).reshape(-1, 10), columns=KPS_COLS)
    out_k.insert(0, "path", ok["crop_path"].to_numpy())
    atomic(out_k, f"{a.out}/data/kps_queries_v2snap.csv")
    print(f"gravados: queries_v2snap.parquet, queries_v2snap_crops_rel.txt ({len(rel)}), kps_queries_v2snap.csv")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("etapa", choices=["amostra", "crops", "finalizar"])
    p.add_argument("--out", required=True)
    p.add_argument("--k", type=int, default=5)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--gpu", type=int, default=1)
    p.add_argument("--min-iou", type=float, default=0.5)
    p.add_argument("--limit", type=int, default=0)
    a = p.parse_args()
    {"amostra": cmd_amostra, "crops": cmd_crops, "finalizar": cmd_finalizar}[a.etapa](a)


if __name__ == "__main__":
    main()
