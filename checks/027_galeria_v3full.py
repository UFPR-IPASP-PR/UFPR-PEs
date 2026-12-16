"""027: galeria v3full para os 8 modelos do benchmark. Le /nobackup3 e /home, escreve so em OUT.

censo    : retratos em image_gallery x indice v3full da verificacao; demografia dos PIDs; ACEITO no
           checkpoint atual x snapshot 20261110
compara  : cosseno por PID entre uma galeria nova e a output_v1val (mesmo modelo), nas chaves comuns.
           --min-cos: sai com erro se algum PID ficar abaixo (usado no gate da receita)
resumo   : por modelo, chaves, falhas, cobertura do indice v3full e dos PIDs do snapshot
"""
import argparse
import csv
import glob
import json
import os
import re
import sys
from collections import Counter

import numpy as np

V3 = "/nobackup3/face_rec_pep/UFPR_PEs/dataset_v3"
P = "/home/adsouza/pipelineV2"
MB = f"{P}/model-benchmark"
IDX_V3FULL = f"{P}/embeddings/gallery_r100_v3full_index.json"
DEMO = "/nobackup3/face_rec_pep/UFPR_PEs/politicos_PID_completo.csv"
CKPT = f"{P}/checkpoints/checkpoint_fase3_verificacao.json"
SNAP = f"{MB}/v2snap_20261110"
SEM_RACA = {"", "NÃO INFORMADO", "NÃO DIVULGÁVEL", "NAO INFORMADO", "NAO DIVULGAVEL"}


def carregar(path):
    with np.load(path, allow_pickle=False) as d:
        return [str(k) for k in d["keys"]], d["embeddings"], json.loads(str(d["stamp"]))


def pids_snapshot():
    with open(f"{SNAP}/pares.csv", newline="") as fh:
        return {r["PID"] for r in csv.DictReader(fh)}


def cmd_censo(a):
    rx = re.compile(r"^(\d+)")
    nomes = os.listdir(f"{V3}/image_gallery")
    pids = [m.group(1) for m in (rx.match(n) for n in nomes) if m]
    cont = Counter(pids)
    print(f"image_gallery: {len(nomes)} arquivos | com PID no nome: {len(pids)} | PIDs unicos: {len(cont)} | "
          f"PIDs com 2+ arquivos: {sum(1 for v in cont.values() if v > 1)}")
    exts = Counter(os.path.splitext(n)[1].lower() for n in nomes)
    print(f"extensoes: {dict(exts)}")
    idx = set(json.load(open(IDX_V3FULL)))
    gal = set(cont)
    print(f"indice v3full (verificacao): {len(idx)} PIDs | no indice e na pasta: {len(idx & gal)} | "
          f"so no indice: {len(idx - gal)} | so na pasta: {len(gal - idx)}")
    alinh = {os.path.splitext(n)[0] for n in os.listdir(f"{V3}/image_gallery_aligned112")}
    print(f"galeria alinhada 112 (v1val): {len(alinh)} | dentro da pasta atual: {len(alinh & gal)}")

    demo = {}
    with open(DEMO, newline="", encoding="utf-8", errors="replace") as fh:
        for r in csv.DictReader(fh, delimiter=";"):
            demo[(r.get("PID") or "").strip()] = (r.get("DS_COR_RACA") or "").strip()
    snap = pids_snapshot()
    novos = snap - alinh
    for nome, conj in (("galeria (pasta)", gal), ("snapshot", snap), ("snapshot so v3full", novos)):
        sem = sum(1 for p in conj if p not in demo)
        sem_r = sum(1 for p in conj if p in demo and demo[p].upper() in SEM_RACA)
        print(f"demografia {nome}: {len(conj)} PIDs | fora do csv: {sem} | sem raca/cor util: {sem_r}")
    print("raca/cor (snapshot so v3full):", dict(Counter(demo.get(p, "FORA DO CSV") for p in novos).most_common()))

    sys.path.insert(0, f"{P}/checks")
    from importlib import import_module
    censo020 = import_module("020_v2snap_censo")
    d = censo020.carregar_ckpt(CKPT)
    st = Counter(v.get("status") for v in d.values())
    aceitos = {k for k, v in d.items() if v.get("status") == "ACEITO"}
    print(f"checkpoint atual: {dict(st.most_common())}")
    print(f"ACEITO agora: {len(aceitos)} pares, {len({k.split('|')[0] for k in aceitos})} PIDs | "
          f"snapshot 20261110: {sum(1 for _ in open(f'{SNAP}/pares.csv')) - 1} pares, {len(snap)} PIDs")


def cmd_compara(a):
    kn, en, sn = carregar(a.nova)
    kv, ev, sv = carregar(a.ref)
    if sn.get("model") != sv.get("model"):
        raise SystemExit(f"modelos diferentes: {sn.get('model')} x {sv.get('model')}")
    pos = {k: i for i, k in enumerate(kv)}
    comuns = [(i, pos[k]) for i, k in enumerate(kn) if k in pos]
    if not comuns:
        raise SystemExit("nenhuma chave em comum")
    i_n, i_v = map(np.array, zip(*comuns))
    cos = np.einsum("ij,ij->i", en[i_n], ev[i_v])
    q = np.quantile(cos, [0, 0.001, 0.01, 0.5])
    print(f"{sn.get('model')}: {len(comuns)} chaves comuns (nova {len(kn)}, ref {len(kv)}) | cos min {q[0]:.5f} "
          f"p0.1 {q[1]:.5f} p1 {q[2]:.5f} mediana {q[3]:.5f} | < {a.min_cos}: {int((cos < a.min_cos).sum())}")
    if a.min_cos and q[0] < a.min_cos:
        piores = np.argsort(cos)[:5]
        print("  piores:", [(kn[i_n[j]], round(float(cos[j]), 4)) for j in piores])
        sys.exit(2)


def cmd_resumo(a):
    idx = set(json.load(open(IDX_V3FULL)))
    snap = pids_snapshot()
    for m in a.models:
        path = f"{a.out}/{m}_gallery.npz"
        if not os.path.exists(path):
            print(f"{m}: SEM {path}")
            continue
        k, e, s = carregar(path)
        ks = set(k)
        falhas = 0
        for f in glob.glob(f"{a.out}/{m}_gallery_s*_failures.jsonl"):
            falhas += sum(1 for _ in open(f))
        normas = np.linalg.norm(e, axis=1)
        print(f"{m}: {len(k)} chaves | falhas {falhas} | indice v3full coberto {len(idx & ks)}/{len(idx)} | "
              f"PIDs do snapshot sem galeria {len(snap - ks)} | norma min {normas.min():.3f} max {normas.max():.3f} | "
              f"pesos {s.get('weights')}")


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("censo")
    c = sub.add_parser("compara")
    c.add_argument("--nova", required=True)
    c.add_argument("--ref", required=True)
    c.add_argument("--min-cos", type=float, default=0.0)
    r = sub.add_parser("resumo")
    r.add_argument("--out", required=True)
    r.add_argument("--models", nargs="+", required=True)
    a = p.parse_args()
    {"censo": cmd_censo, "compara": cmd_compara, "resumo": cmd_resumo}[a.cmd](a)


if __name__ == "__main__":
    main()
