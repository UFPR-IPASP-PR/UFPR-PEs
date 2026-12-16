"""Censo do snapshot do v2 para a avaliacao periodica. So le.

Congela a lista de pares ACEITO do checkpoint da fase 3 neste momento e, para
cada par, le o bboxes.json da verificacao ($V3/frames/PID/VID/bboxes.json):
quantos frames em selected/discarded, a similaridade ArcFace (glintr100) do
rosto alvo e o numero de rostos no frame. Tambem confere a cobertura da
galeria (alinhada 112 e v3full) e a sobreposicao com o v1full.

Escreve em OUT (pasta nova):
  pares.csv   PID, VIDEO_ID, janelas aceitas, frames por pasta, bboxes_json
  frames.csv  PID, VIDEO_ID, FRAME, pasta, janela, sim_alvo, n_rostos
"""
import argparse
import csv
import json
import os
import sys
import time
from collections import Counter

V3 = "/nobackup3/face_rec_pep/UFPR_PEs/dataset_v3"
FAIXAS = [(-9, 0.20, "<0.20"), (0.20, 0.25, "0.20-0.25"), (0.25, 0.30, "0.25-0.30"),
          (0.30, 0.60, "0.30-0.60"), (0.60, 9, ">=0.60")]


def faixa(s):
    for lo, hi, nome in FAIXAS:
        if lo <= s < hi:
            return nome
    return "?"


def carregar_ckpt(json_path):
    with open(json_path, encoding="utf-8") as f:
        d = json.load(f)
    jl = os.path.splitext(json_path)[0] + ".jsonl"
    if os.path.exists(jl):
        with open(jl, encoding="utf-8") as f:
            for linha in f:
                linha = linha.strip()
                if not linha:
                    continue
                try:
                    r = json.loads(linha)
                except json.JSONDecodeError:
                    continue
                d[r["k"]] = r["v"]
    return d


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", required=True)
    p.add_argument("--frames-root", default=f"{V3}/frames")
    p.add_argument("--gallery-aligned", required=True)
    p.add_argument("--gallery-v3full", required=True)
    p.add_argument("--v1full-pids", required=True)
    p.add_argument("--out", required=True)
    args = p.parse_args()
    os.makedirs(args.out, exist_ok=False)

    t0 = time.time()
    d = carregar_ckpt(args.ckpt)
    status = Counter(v.get("status") for v in d.values())
    print("status no checkpoint:", dict(status.most_common()), flush=True)
    aceitos = sorted(k for k, v in d.items() if v.get("status") == "ACEITO")
    pids = {k.split("|")[0] for k in aceitos}
    print(f"pares ACEITO: {len(aceitos)} | PIDs: {len(pids)} | {time.time() - t0:.0f}s",
          flush=True)

    with open(args.gallery_aligned, encoding="utf-8") as f:
        g112 = {r["PID"] for r in csv.DictReader(f) if r["status"] == "ok"}
    with open(args.gallery_v3full, encoding="utf-8") as f:
        gfull = json.load(f)
    gfull = {str(x) for x in (gfull if isinstance(gfull, list) else gfull.keys())}
    import pandas as pd
    v1 = set(pd.read_parquet(args.v1full_pids, columns=["PID"])["PID"].astype(str))
    print(f"PIDs aceitos com galeria alinhada 112: {len(pids & g112)} | "
          f"com galeria v3full: {len(pids & gfull)} | so na v3full: "
          f"{len((pids & gfull) - g112)} | sem nenhuma: {len(pids - gfull - g112)}",
          flush=True)
    print(f"PIDs aceitos que ja estao no v1full: {len(pids & v1)} | novos: "
          f"{len(pids - v1)}", flush=True)

    por_pasta, por_faixa, faixa_sel, rostos = Counter(), Counter(), Counter(), Counter()
    sem_json = 0
    with open(os.path.join(args.out, "pares.csv"), "w", newline="") as fp, \
         open(os.path.join(args.out, "frames.csv"), "w", newline="") as ff:
        wp, wf = csv.writer(fp), csv.writer(ff)
        wp.writerow(["PID", "VIDEO_ID", "janelas_aceitas", "n_selected",
                     "n_discarded", "bboxes_json"])
        wf.writerow(["PID", "VIDEO_ID", "FRAME", "pasta", "janela", "sim_alvo",
                     "n_rostos"])
        for i, k in enumerate(aceitos, 1):
            pid, vid = k.split("|", 1)
            jan = [j for j, info in d[k].get("janelas", {}).items()
                   if info.get("aceita")]
            caminho = os.path.join(args.frames_root, pid, vid, "bboxes.json")
            n = Counter()
            if os.path.isfile(caminho):
                with open(caminho, encoding="utf-8") as f:
                    bb = json.load(f)
                for nome, info in bb.items():
                    alvo = [r for r in info.get("faces", []) if r.get("alvo")]
                    sim = alvo[0]["sim_alvo"] if alvo else float("nan")
                    pasta = info.get("pasta", "?")
                    n[pasta] += 1
                    por_pasta[pasta] += 1
                    if alvo:
                        por_faixa[faixa(sim)] += 1
                        if pasta == "selected":
                            faixa_sel[faixa(sim)] += 1
                    nr = len(info.get("faces", []))
                    rostos["1" if nr == 1 else "2+"] += int(pasta == "selected")
                    wf.writerow([pid, vid, nome, pasta, info.get("janela"),
                                 sim, nr])
            else:
                sem_json += 1
            wp.writerow([pid, vid, ";".join(jan), n["selected"], n["discarded"],
                         int(os.path.isfile(caminho))])
            if i % 5000 == 0:
                print(f"  {i}/{len(aceitos)} pares, {time.time() - t0:.0f}s",
                      flush=True)

    print(f"pares sem bboxes.json: {sem_json}", flush=True)
    print("frames por pasta:", dict(por_pasta), flush=True)
    print("sim_alvo (todas as pastas):", {nome: por_faixa[nome] for _, _, nome in FAIXAS},
          flush=True)
    print("sim_alvo (so selected):", {nome: faixa_sel[nome] for _, _, nome in FAIXAS},
          flush=True)
    print("frames selected com 1 rosto / 2+ rostos:", dict(rostos), flush=True)
    print(f"tempo total {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    sys.exit(main())
