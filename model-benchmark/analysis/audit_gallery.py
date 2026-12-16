import argparse
import csv
import json
import random
import sys
import urllib.request
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from base import OUTPUT_DIR, build_encoder
from embed import (GALLERY_DIR, iter_gallery, iter_list_scored, resize_crop)
from faces import TEMPLATE_KPS, FaceAligner, read_rgb

CSV_PADRAO = "/nobackup3/face_rec_pep/UFPR_PEs/csv/candidatos_all.csv"
TIMEOUT = 20
USER_AGENT = "Mozilla/5.0 (auditoria UFPR-PEs)"


def ler_csv(path):
    with open(path, newline="", encoding="utf-8", errors="replace") as fh:
        for registro in csv.DictReader(fh, delimiter=";"):
            yield registro


def normalizar_url(url):
    return url.strip().rstrip("/")


def baixar(url, destino):
    if destino.exists() and destino.stat().st_size > 0:
        return destino
    erro = None
    for candidata in dict.fromkeys([normalizar_url(url), url.strip()]):
        pedido = urllib.request.Request(candidata,
                                        headers={"User-Agent": USER_AGENT})
        try:
            with urllib.request.urlopen(pedido, timeout=TIMEOUT) as resposta:
                dados = resposta.read()
        except Exception as e:
            erro = e
            continue
        if dados:
            destino.write_bytes(dados)
            return destino
        erro = ValueError("resposta vazia")
    raise erro or ValueError("download falhou")


def melhor_frame_por_pid(lista):
    melhor = {}
    for relativo, nota in iter_list_scored(lista):
        pid = relativo.split("/", 1)[0]
        atual = melhor.get(pid)
        if atual is None or nota > atual[1]:
            melhor[pid] = (relativo, nota)
    return melhor


def embutir(encoder, aligner, caminho, alinhar):
    rgb = read_rgb(caminho)
    if alinhar:
        crop, _ = aligner.align(rgb)
        if crop is None:
            return None
    else:
        crop = resize_crop(rgb)
    return encoder.embed([crop], [TEMPLATE_KPS.copy()])[0]


def cos(a, b):
    if a is None or b is None:
        return None
    return float(a @ b)


def main():
    parser = argparse.ArgumentParser(
        description="Auditoria de tres vias da galeria: foto oficial do CSV x "
                    "arquivo em disco x frame do dataset")
    parser.add_argument("--csv", default=CSV_PADRAO)
    parser.add_argument("--gallery-dir", default=GALLERY_DIR)
    parser.add_argument("--pid-regex", default=r"^(\d+)")
    parser.add_argument("--list", required=True)
    parser.add_argument("--root", required=True)
    parser.add_argument("--model", default="arcface")
    parser.add_argument("--weights", default=None)
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--det-size", type=int, default=640)
    parser.add_argument("--limit", type=int, default=50)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--cache", default=str(OUTPUT_DIR / "fotos_csv"))
    parser.add_argument("--output", default=str(OUTPUT_DIR /
                                                "auditoria_galeria.jsonl"))
    args = parser.parse_args()

    cache = Path(args.cache)
    cache.mkdir(parents=True, exist_ok=True)
    saida = Path(args.output)
    saida.parent.mkdir(parents=True, exist_ok=True)

    frames = melhor_frame_por_pid(args.list)
    disco = dict(iter_gallery(args.gallery_dir, args.pid_regex))
    urls = {}
    for registro in ler_csv(args.csv):
        pid = (registro.get("PID") or "").strip()
        url = (registro.get("URL_FOTO") or "").strip()
        if pid and url and pid not in urls:
            urls[pid] = url

    elegiveis = sorted(set(frames) & set(disco) & set(urls))
    print(f"PIDs com frame, arquivo em disco e URL no CSV: {len(elegiveis)}")
    if not elegiveis:
        raise SystemExit("nenhum PID com as tres fontes; conferir --csv, "
                         "--gallery-dir e --list")

    random.Random(args.seed).shuffle(elegiveis)
    elegiveis = elegiveis[:args.limit]

    encoder = build_encoder(args.model, weights=args.weights, gpu=args.gpu)
    aligner = FaceAligner(gpu=args.gpu, det_size=args.det_size)

    contagem = {"disco_bate_csv": 0, "frame_bate_csv": 0,
                "frame_bate_disco": 0, "erro": 0}
    with open(saida, "a") as fh:
        for pid in elegiveis:
            registro = {"pid": pid, "url": urls[pid],
                        "arquivo": str(disco[pid]),
                        "frame": str(Path(args.root) / frames[pid][0])}
            try:
                oficial = baixar(urls[pid], cache / f"{pid}.jpg")
                e_oficial = embutir(encoder, aligner, oficial, True)
                e_disco = embutir(encoder, aligner, disco[pid], True)
                e_frame = embutir(encoder, aligner,
                                  Path(args.root) / frames[pid][0], False)
            except Exception as e:
                registro.update({"status": "erro", "mensagem": str(e)})
                contagem["erro"] += 1
                fh.write(json.dumps(registro, ensure_ascii=False) + "\n")
                fh.flush()
                continue

            registro.update({
                "status": "ok",
                "disco_x_csv": cos(e_disco, e_oficial),
                "frame_x_csv": cos(e_frame, e_oficial),
                "frame_x_disco": cos(e_frame, e_disco),
            })
            for chave, campo in (("disco_bate_csv", "disco_x_csv"),
                                 ("frame_bate_csv", "frame_x_csv"),
                                 ("frame_bate_disco", "frame_x_disco")):
                valor = registro[campo]
                if valor is not None and valor >= 0.3:
                    contagem[chave] += 1
            fh.write(json.dumps(registro, ensure_ascii=False) + "\n")
            fh.flush()
            print(f"pid {pid:>8}  disco×csv {registro['disco_x_csv']:+.4f}  "
                  f"frame×csv {registro['frame_x_csv']:+.4f}  "
                  f"frame×disco {registro['frame_x_disco']:+.4f}")

    n = len(elegiveis) - contagem["erro"]
    print(f"\namostra {n} PIDs (cos >= 0,30 conta como 'mesma pessoa')")
    print(f"  arquivo em disco bate com a foto oficial: "
          f"{contagem['disco_bate_csv']}/{n}")
    print(f"  frame bate com a foto oficial:            "
          f"{contagem['frame_bate_csv']}/{n}")
    print(f"  frame bate com o arquivo em disco:        "
          f"{contagem['frame_bate_disco']}/{n}")
    print(f"  erros: {contagem['erro']}")
    print(f"\nledger: {saida}")
    return 0


if __name__ == "__main__":
    sys.exit(main())