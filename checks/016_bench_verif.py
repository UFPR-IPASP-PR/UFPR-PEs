"""Verificacao 1:1 nos .bin do insightface (LFW, CFP-FP, AgeDB-30, CALFW,
CPLFW) com o mesmo protocolo do insightface/arcface_torch: 10 folds
sequenciais, limiar escolhido em 9 folds por distancia euclidiana ao
quadrado (0 a 4, passo 0,01), acuracia no fold restante, embedding =
imagem + espelhada somadas e renormalizadas.

Uso (de dentro de ~/pipelineV2/model-benchmark):
  python 016_bench_verif.py --model magface --bins DIR --out JSON
         [--weights W] [--channel-order RGB|BGR] [--norm-range '[0,1]'|'[-1,1]']
         [--no-flip]
"""
import argparse
import json
import pickle
import sys
import time
from pathlib import Path

import numpy as np

from base import build_encoder
from faces import TEMPLATE_KPS

CONJUNTOS = {
    "lfw": 6000,
    "cfp_fp": 7000,
    "agedb_30": 6000,
    "calfw": 6000,
    "cplfw": 6000,
}

PERMITIDOS = {
    ("_codecs", "encode"),
    ("numpy", "ndarray"),
    ("numpy", "dtype"),
    ("numpy", "bool_"),
    ("numpy.core.multiarray", "_reconstruct"),
    ("numpy.core.multiarray", "scalar"),
    ("numpy._core.multiarray", "_reconstruct"),
    ("numpy._core.multiarray", "scalar"),
}


class Restrito(pickle.Unpickler):
    """So aceita tipos basicos e reconstrucao de arrays numpy."""

    def find_class(self, module, name):
        if (module, name) in PERMITIDOS:
            return super().find_class(module, name)
        raise pickle.UnpicklingError(
            f"global proibido no .bin: {module}.{name}")


def carregar_bin(caminho):
    with open(caminho, "rb") as f:
        bins, issame = Restrito(f, encoding="bytes").load()
    issame = np.asarray([bool(x) for x in issame])
    return bins, issame


def decodificar(dado):
    import cv2
    if isinstance(dado, np.ndarray):
        dado = dado.tobytes()
    bgr = cv2.imdecode(np.frombuffer(dado, np.uint8), cv2.IMREAD_COLOR)
    if bgr is None:
        raise ValueError("imagem ilegivel no .bin")
    if bgr.shape[:2] != (112, 112):
        bgr = cv2.resize(bgr, (112, 112), interpolation=cv2.INTER_LINEAR)
    return bgr[:, :, ::-1].copy()


def embeddings(encoder, imagens, batch, flip):
    saidas = []
    for i in range(0, len(imagens), batch):
        pedaco = imagens[i:i + batch]
        kps = ([TEMPLATE_KPS.copy() for _ in pedaco]
               if encoder.needs_keypoints else None)
        e = encoder.embed(pedaco, kps)
        if flip:
            espelho = [np.ascontiguousarray(c[:, ::-1]) for c in pedaco]
            e = e + encoder.embed(espelho, kps)
        saidas.append(e)
    e = np.concatenate(saidas).astype(np.float64)
    return e / np.linalg.norm(e, axis=1, keepdims=True)


def acuracia_10fold(e, issame):
    e1, e2 = e[0::2], e[1::2]
    dist = ((e1 - e2) ** 2).sum(1)
    limiares = np.arange(0, 4, 0.01)
    n = len(issame)
    folds = np.array_split(np.arange(n), 10)
    accs, lims = [], []
    for k in range(10):
        teste = folds[k]
        treino = np.setdiff1d(np.arange(n), teste)
        acc_treino = [((dist[treino] < t) == issame[treino]).mean()
                      for t in limiares]
        melhor = limiares[int(np.argmax(acc_treino))]
        accs.append(((dist[teste] < melhor) == issame[teste]).mean())
        lims.append(float(melhor))
    return float(np.mean(accs)), float(np.std(accs)), lims


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--weights", default=None)
    p.add_argument("--gpu", type=int, default=0)
    p.add_argument("--bins", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--batch", type=int, default=64)
    p.add_argument("--channel-order", choices=["RGB", "BGR"], default=None)
    p.add_argument("--norm-range", choices=["[0,1]", "[-1,1]"], default=None)
    p.add_argument("--no-flip", action="store_true")
    args = p.parse_args()

    encoder = build_encoder(args.model, weights=args.weights, gpu=args.gpu)
    if args.channel_order:
        encoder.channel_order = args.channel_order
    if args.norm_range:
        encoder.norm_range = args.norm_range
    flip = not args.no_flip
    config = {"model": args.model, "channel_order": encoder.channel_order,
              "norm_range": encoder.norm_range, "flip": flip,
              "weights": args.weights}
    print(f"config: {config}", flush=True)

    resultado = {"config": config, "conjuntos": {}}
    for nome, pares_esperados in CONJUNTOS.items():
        caminho = Path(args.bins) / f"{nome}.bin"
        if not caminho.exists():
            print(f"  {nome:<9} ausente", flush=True)
            continue
        t0 = time.time()
        bins, issame = carregar_bin(caminho)
        if len(issame) != pares_esperados or len(bins) != 2 * len(issame):
            print(f"  {nome:<9} CONTAGEM INESPERADA: {len(bins)} imagens, "
                  f"{len(issame)} pares (esperado {pares_esperados})",
                  flush=True)
            continue
        imagens = [decodificar(b) for b in bins]
        e = embeddings(encoder, imagens, args.batch, flip)
        media, desvio, lims = acuracia_10fold(e, issame)
        resultado["conjuntos"][nome] = {
            "acuracia": media, "desvio": desvio, "pares": int(len(issame)),
            "positivos": int(issame.sum()), "limiares": lims}
        print(f"  {nome:<9} acc {100 * media:6.2f}% +- {100 * desvio:.2f}  "
              f"pares {len(issame)} (positivos {int(issame.sum())})  "
              f"limiar medio {np.mean(lims):.2f}  {time.time() - t0:.0f}s",
              flush=True)

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(resultado, f, indent=1)


if __name__ == "__main__":
    sys.exit(main())
