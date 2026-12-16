"""026: base incremental de anotacoes do v2 (deteccao + landmarks + CLIB-FIQA). Le /nobackup3, escreve so em BASE.

Arquivos so de acrescimo, chave estavel PID/VIDEO_ID/FRAME:
  deteccao.jsonl  1 linha por par: por frame, status, rosto alvo (bbox, kps, det_score, iou com a bbox
                  da verificacao), todos os rostos detectados, caminho do crop alinhado 112
  clibfiqa.jsonl  1 linha por frame: quality_score + blur, occlusion, pose, expression, illumination
  crops/          crops alinhados 112 gerados aqui (os do job 023 sao referenciados, nao copiados)
  meta.json       versoes, pesos (sha256) e parametros; uma rodada com parametros diferentes aborta

Subcomandos:
  importar  traz o crops_log.jsonl do job 023 (mesmo detector) para deteccao.jsonl, uma vez
  rodar     dentro de --horas: 1) CLIB-FIQA nos crops que ja existem e ainda nao tem score;
            2) pares sem deteccao (le o sdb), detecta, recorta e pontua. Retomavel a qualquer momento.
  resumo    cobertura atual contra a lista de frames
"""
import argparse
import fcntl
import hashlib
import json
import os
import sys
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd

V3 = "/nobackup3/face_rec_pep/UFPR_PEs/dataset_v3"
FIQA_DIR = "/home/adsouza/pipelineV2/attributes/FIQA"
FRAMES_CSV = "/home/adsouza/pipelineV2/model-benchmark/v2snap_20261110/frames.csv"
LOG023 = "/nobackup1/adsouza/v2snap_20261110_eval/crops_log.jsonl"
DET_SIZE, MIN_IOU, CROP = 640, 0.5, 112
ABORT_AFTER = 300


def sha256(path, n=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(n), b""):
            h.update(b)
    return h.hexdigest()


def iou(a, b):
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def r2(v):
    return [round(float(x), 2) for x in v]


class Base:
    def __init__(self, raiz):
        self.raiz = raiz
        os.makedirs(f"{raiz}/crops", exist_ok=True)
        self.lock = open(f"{raiz}/.lock", "w")
        try:
            fcntl.flock(self.lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit("outra execucao ja esta usando esta base; abortando")
        self.det_path = f"{raiz}/deteccao.jsonl"
        self.fiqa_path = f"{raiz}/clibfiqa.jsonl"

    def meta(self):
        sys.path.insert(0, FIQA_DIR)
        import clib_fiqa
        m = {"detector": "insightface antelopev2 scrfd_10g_bnkps", "det_size": DET_SIZE,
             "min_iou": MIN_IOU, "crop": f"norm_crop {CROP}x{CROP} (insightface face_align)",
             "fiqa_input": "crop alinhado 112 (input_mode aligned, A/B de ago/2026: Spearman 0.987)",
             "fiqa_weights": os.path.basename(str(clib_fiqa.DEFAULT_FIQA_WEIGHTS)),
             "fiqa_weights_sha256": sha256(clib_fiqa.DEFAULT_FIQA_WEIGHTS),
             "clip": os.path.basename(str(clib_fiqa.DEFAULT_CLIP)),
             "clip_sha256": sha256(clib_fiqa.DEFAULT_CLIP)}
        p = f"{self.raiz}/meta.json"
        if os.path.exists(p):
            antigo = json.load(open(p))
            difere = {k: (antigo.get(k), v) for k, v in m.items() if antigo.get(k) != v}
            if difere:
                raise SystemExit(f"parametros diferentes da base existente, abortando: {difere}")
        else:
            m["criado_em"] = time.strftime("%Y-%m-%dT%H:%M:%S")
            json.dump(m, open(p, "w"), indent=1)
        return m

    def det_feitos(self):
        """par -> {FRAME: registro}; linhas do mesmo par se somam, e para o mesmo frame a ultima vence"""
        d = {}
        if os.path.exists(self.det_path):
            with open(self.det_path) as fh:
                for linha in fh:
                    try:
                        r = json.loads(linha)
                    except ValueError:
                        continue
                    d.setdefault(r["par"], {}).update({f["FRAME"]: f for f in r["frames"]})
        return d

    def fiqa_feitos(self):
        s = set()
        if os.path.exists(self.fiqa_path):
            with open(self.fiqa_path) as fh:
                for linha in fh:
                    try:
                        s.add(json.loads(linha)["k"])
                    except (ValueError, KeyError):
                        continue
        return s


def lista_frames(path, pasta):
    f = pd.read_csv(path, dtype={"PID": str, "VIDEO_ID": str}, usecols=["PID", "VIDEO_ID", "FRAME", "pasta"])
    f = f[f["pasta"] == pasta]
    pares = {}
    for (pid, vid), g in f.groupby(["PID", "VIDEO_ID"], sort=True):
        pares[f"{pid}/{vid}"] = list(g["FRAME"])
    return pares


def cmd_importar(a):
    b = Base(a.base)
    b.meta()
    if os.path.exists(b.det_path) and os.path.getsize(b.det_path) > 0:
        print("deteccao.jsonl ja tem conteudo; importacao ja feita, nada a fazer")
        return
    n_par = n_fr = 0
    with open(LOG023) as src, open(b.det_path, "a") as dst:
        for linha in src:
            r = json.loads(linha)
            frames = []
            for f in r["frames"]:
                g = {"FRAME": f["FRAME"], "status": f["status"], "origem": "job023"}
                if f["status"] == "ok":
                    g.update(crop=f["crop_path"], det_score=f["det_score"], kps=f["lms"], iou=f["iou"])
                frames.append(g)
                n_fr += 1
            dst.write(json.dumps({"par": r["par"], "frames": frames}) + "\n")
            n_par += 1
    print(f"importados do 023: {n_par} pares, {n_fr} frames (so o rosto alvo; sem a lista de todos os rostos)")


def cmd_resumo(a):
    b = Base(a.base)
    pares = lista_frames(a.frames_csv, a.pasta)
    det = b.det_feitos()
    fq = b.fiqa_feitos()
    tot = sum(len(v) for v in pares.values())
    det_fr = sum(len(det.get(p, {})) for p in pares)
    ok = sum(1 for p in pares for f in det.get(p, {}).values() if f["status"] == "ok")
    fq_fr = sum(1 for p, frs in pares.items() for fr in frs if f"{p}/{fr}" in fq)
    print(f"lista: {len(pares)} pares, {tot} frames ({a.pasta}) | {a.frames_csv}")
    print(f"deteccao: {sum(1 for p in pares if p in det)} pares, {det_fr} frames ({100 * det_fr / max(tot, 1):.1f}%), "
          f"crops ok {ok}")
    print(f"clibfiqa: {fq_fr} frames ({100 * fq_fr / max(tot, 1):.1f}%)")
    st = Counter(f["status"] for p in pares for f in det.get(p, {}).values())
    print(f"status da deteccao: {dict(st)}")
    return pares, det, fq


def cmd_rodar(a):
    import cv2
    from insightface.utils import face_align
    sys.path.insert(0, FIQA_DIR)
    sys.path.insert(0, "/home/adsouza/pipelineV2/construction")
    from clib_fiqa import ClibFiqa
    from common import get_face_app

    t_fim = time.time() + a.horas * 3600
    b = Base(a.base)
    b.meta()
    pares = lista_frames(a.frames_csv, a.pasta)
    det = b.det_feitos()
    fq = b.fiqa_feitos()
    tot = sum(len(v) for v in pares.values())
    print(f"lista: {len(pares)} pares, {tot} frames | detectados: {sum(len(det.get(p, {})) for p in pares)} | "
          f"com FIQA: {len(fq)} | orcamento: {a.horas} h", flush=True)

    fiqa = ClibFiqa(device=f"cuda:{a.gpu}", io_workers=8)
    fq_out = open(b.fiqa_path, "a")
    n_fq = 0
    t0 = time.time()

    def pontuar(itens):
        nonlocal n_fq
        for i in range(0, len(itens), a.batch):
            lote = itens[i:i + a.batch]
            res = dict(fiqa.score_paths([c for _, c in lote]))
            for k, c in lote:
                r = res.get(c, {"status": "error", "message": "sem resultado"})
                fq_out.write(json.dumps({"k": k, **r}) + "\n")
                fq.add(k)
                n_fq += 1
        fq_out.flush()

    # 1) FIQA nos crops ja existentes
    pend = [(f"{p}/{fr}", rec["crop"]) for p in pares if p in det
            for fr, rec in det[p].items() if rec["status"] == "ok" and f"{p}/{fr}" not in fq]
    print(f"\n[1] FIQA em crops existentes: {len(pend)} pendentes", flush=True)
    for i in range(0, len(pend), 2048):
        if time.time() > t_fim:
            print("orcamento de tempo esgotado na etapa 1"); break
        pontuar(pend[i:i + 2048])
        if (i // 2048) % 25 == 0:
            el = time.time() - t0
            print(f"  {n_fq}/{len(pend)} | {n_fq / max(el, 1e-6):.0f} img/s", flush=True)
    print(f"  etapa 1: {n_fq} scores em {time.time() - t0:.0f}s", flush=True)

    # 2) pares sem deteccao: le o sdb, detecta, recorta e pontua
    faltam_fr = {p: [fr for fr in frs if fr not in det.get(p, {})] for p, frs in pares.items()}
    falta = [p for p, frs in faltam_fr.items() if frs]
    print(f"\n[2] pares com frames sem deteccao: {len(falta)} ({sum(len(faltam_fr[p]) for p in falta)} frames)",
          flush=True)
    if not falta or time.time() > t_fim:
        print("nada a fazer na etapa 2" if not falta else "sem tempo para a etapa 2")
    else:
        app = get_face_app(DET_SIZE, gpu_id=a.gpu, modules=("detection",), require_cuda=True)
        st = Counter()
        seguidas = 0
        n_fr = 0
        t1 = time.time()
        with ThreadPoolExecutor(max_workers=4) as pool, open(b.det_path, "a") as det_out:
            for i, par in enumerate(falta, 1):
                if time.time() > t_fim:
                    print("orcamento de tempo esgotado; relancar continua daqui", flush=True)
                    break
                pid, vid = par.split("/", 1)
                base = f"{V3}/frames/{pid}/{vid}"
                try:
                    bb = json.load(open(f"{base}/bboxes.json"))
                    seguidas = 0
                except FileNotFoundError:
                    bb = None
                except OSError as e:
                    seguidas += 1
                    if seguidas >= ABORT_AFTER:
                        raise SystemExit(f"ABORTADO: {seguidas} falhas de leitura seguidas ({e}); disco fora?")
                    continue
                out_dir = f"{a.base}/crops/{pid}/{vid}"
                os.makedirs(out_dir, exist_ok=True)
                frames = faltam_fr[par]
                regs, novos = [], []
                for fr, img in zip(frames, pool.map(cv2.imread, [f"{base}/{a.pasta}/{x}" for x in frames])):
                    n_fr += 1
                    rec = {"FRAME": fr, "origem": "job026"}
                    alvo = next((x for x in ((bb or {}).get(fr) or {}).get("faces", []) if x.get("alvo")), None)
                    if bb is None:
                        rec["status"] = "sem_bboxes_json"
                    elif alvo is None:
                        rec["status"] = "sem_alvo_no_json"
                    elif img is None:
                        rec["status"] = "frame_ilegivel"
                        seguidas += 1
                        if seguidas >= ABORT_AFTER:
                            raise SystemExit(f"ABORTADO: {seguidas} frames ilegiveis seguidos; disco fora?")
                    else:
                        seguidas = 0
                        faces = app.get(img)
                        rec["rostos"] = [{"bbox": r2(f.bbox), "kps": [r2(p) for p in f.kps],
                                          "det": round(float(f.det_score), 4)} for f in faces]
                        best_i = max(range(len(faces)), key=lambda j: iou(faces[j].bbox, alvo["bbox"]), default=None)
                        sc = iou(faces[best_i].bbox, alvo["bbox"]) if best_i is not None else 0.0
                        rec["iou"] = round(sc, 4)
                        if sc < MIN_IOU:
                            rec["status"] = "sem_rosto_casado"
                        else:
                            best = faces[best_i]
                            crop = face_align.norm_crop(img, np.asarray(best.kps, np.float32), image_size=CROP)
                            dst = f"{out_dir}/{os.path.splitext(fr)[0]}.png"
                            if cv2.imwrite(dst[:-4] + ".tmp.png", crop):
                                os.replace(dst[:-4] + ".tmp.png", dst)
                                rec.update(status="ok", alvo_idx=best_i, crop=dst, bbox=r2(best.bbox),
                                           kps=[r2(p) for p in best.kps], det_score=round(float(best.det_score), 4))
                                novos.append((f"{par}/{fr}", dst))
                            else:
                                rec["status"] = "falha_gravar"
                    st[rec["status"]] += 1
                    regs.append(rec)
                det_out.write(json.dumps({"par": par, "frames": regs}) + "\n")
                det_out.flush()
                if novos:
                    pontuar(novos)
                if i % 500 == 0:
                    el = time.time() - t1
                    print(f"  {i}/{len(falta)} pares | {n_fr} frames | {n_fr / el:.1f} frames/s | {dict(st)}", flush=True)
        print(f"  etapa 2: {n_fr} frames em {time.time() - t1:.0f}s | {dict(st)}", flush=True)
    fq_out.close()
    print(f"\nFIQA nesta rodada: {n_fq} | tempo total {time.time() - t0:.0f}s")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("etapa", choices=["importar", "rodar", "resumo"])
    p.add_argument("--base", default="/nobackup1/adsouza/v2_anotacoes")
    p.add_argument("--frames-csv", default=FRAMES_CSV)
    p.add_argument("--pasta", default="selected")
    p.add_argument("--horas", type=float, default=6.0)
    p.add_argument("--gpu", type=int, default=0)
    p.add_argument("--batch", type=int, default=128)
    a = p.parse_args()
    {"importar": cmd_importar, "rodar": cmd_rodar, "resumo": cmd_resumo}[a.etapa](a)


if __name__ == "__main__":
    main()
