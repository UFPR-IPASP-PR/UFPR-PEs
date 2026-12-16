"""KP-RPE nos .bin com keypoints detectados (em vez do TEMPLATE_KPS fixo
usado no 016). Duas etapas, porque o detector (insightface antelopev2)
vive no env ufpr_pes e o KP-RPE no fr-kprpe:

  detectar: roda o FaceAligner do pipeline em cada imagem 112x112 dos .bin
            (original e espelhada) e salva os 5 pontos em coordenadas do
            crop. Sem deteccao -> TEMPLATE_KPS, contado no log.
  avaliar:  embeddings KP-RPE com esses pontos + verificacao 10-fold com o
            mesmo protocolo do 016.

Uso (de dentro de ~/pipelineV2/model-benchmark, PYTHONPATH=.):
  python 017_kprpe_kps.py detectar --bins DIR --kps-dir DIR
  python 017_kprpe_kps.py avaliar  --bins DIR --kps-dir DIR --out JSON
"""
import argparse
import importlib.util
import json
import sys
import time
from pathlib import Path

import numpy as np

AQUI = Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location(
    "bench016", AQUI / "016_bench_verif.py")
bench = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(bench)


def detectar(args):
    from faces import FaceAligner, TEMPLATE_KPS
    aligner = FaceAligner(gpu=args.gpu)
    Path(args.kps_dir).mkdir(parents=True, exist_ok=False)
    for nome, esperados in bench.CONJUNTOS.items():
        t0 = time.time()
        bins, issame = bench.carregar_bin(Path(args.bins) / f"{nome}.bin")
        if len(issame) != esperados:
            print(f"  {nome:<9} CONTAGEM INESPERADA", flush=True)
            continue
        imagens = [bench.decodificar(b) for b in bins]
        saida = {}
        for lado in ("orig", "flip"):
            pts, ok = [], 0
            for img in imagens:
                if lado == "flip":
                    img = np.ascontiguousarray(img[:, ::-1])
                k, achou = aligner.keypoints_of_crop(img)
                pts.append(k)
                ok += int(achou)
            pts = np.stack(pts).astype(np.float32)
            dev = np.linalg.norm(pts - TEMPLATE_KPS[None], axis=2)
            print(f"  {nome:<9} {lado}: detectado {ok}/{len(imagens)} "
                  f"({100 * ok / len(imagens):.2f}%), distancia media ao "
                  f"template {dev.mean():.2f}px, p99 {np.percentile(dev.max(1), 99):.2f}px",
                  flush=True)
            saida[lado] = pts
        np.savez(Path(args.kps_dir) / f"{nome}.npz", **saida)
        print(f"  {nome:<9} {time.time() - t0:.0f}s", flush=True)


def avaliar(args):
    from base import build_encoder
    encoder = build_encoder("kprpe", weights=args.weights, gpu=args.gpu)
    print(f"config: kprpe, channel {encoder.channel_order}, norm "
          f"{encoder.norm_range}, flip True, kps detectados", flush=True)
    resultado = {"config": {"model": "kprpe", "kps": "antelopev2 detectado",
                            "flip": True}, "conjuntos": {}}
    for nome in bench.CONJUNTOS:
        caminho = Path(args.kps_dir) / f"{nome}.npz"
        if not caminho.exists():
            print(f"  {nome:<9} sem keypoints", flush=True)
            continue
        t0 = time.time()
        kps = np.load(caminho)
        bins, issame = bench.carregar_bin(Path(args.bins) / f"{nome}.bin")
        imagens = [bench.decodificar(b) for b in bins]
        saidas = []
        for i in range(0, len(imagens), args.batch):
            pedaco = imagens[i:i + args.batch]
            e = encoder.embed(pedaco, list(kps["orig"][i:i + args.batch]))
            espelho = [np.ascontiguousarray(c[:, ::-1]) for c in pedaco]
            e = e + encoder.embed(espelho, list(kps["flip"][i:i + args.batch]))
            saidas.append(e)
        e = np.concatenate(saidas).astype(np.float64)
        e = e / np.linalg.norm(e, axis=1, keepdims=True)
        media, desvio, lims = bench.acuracia_10fold(e, issame)
        resultado["conjuntos"][nome] = {"acuracia": media, "desvio": desvio,
                                        "limiares": lims}
        print(f"  {nome:<9} acc {100 * media:6.2f}% +- {100 * desvio:.2f}  "
              f"limiar medio {np.mean(lims):.2f}  {time.time() - t0:.0f}s",
              flush=True)
    with open(args.out, "w") as f:
        json.dump(resultado, f, indent=1)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("etapa", choices=["detectar", "avaliar"])
    p.add_argument("--bins", required=True)
    p.add_argument("--kps-dir", required=True)
    p.add_argument("--out", default=None)
    p.add_argument("--weights", default=None)
    p.add_argument("--gpu", type=int, default=0)
    p.add_argument("--batch", type=int, default=64)
    args = p.parse_args()
    if args.etapa == "detectar":
        detectar(args)
    else:
        avaliar(args)


if __name__ == "__main__":
    sys.exit(main())
