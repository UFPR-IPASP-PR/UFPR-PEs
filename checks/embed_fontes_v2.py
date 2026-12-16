"""040: embeddings dos frames a partir de data/fontes.tsv (recorte em png do 026 OU linha de um bloco .npz do 039).

Usa o encoder, o Runner e o formato de partes do model-benchmark (embed.py/base.py), sem modificar esse codigo:
as partes saem com o mesmo nome e o mesmo carimbo do `embed.py frames`, e o `embed.py merge` junta como sempre.

--seed-dir: pasta de saida do 029. Se o carimbo das partes do 029 for igual ao do encoder agora, as partes do
modelo sao ligadas por symlink na pasta de saida (sem copiar) e as chaves delas nao sao recalculadas. Se o
carimbo diferir, nada e ligado e tudo e recalculado.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

MB = "/home/adsouza/pipelineV2/model-benchmark"
sys.path.insert(0, MB)

from base import build_encoder, done_keys, existing_parts  # noqa: E402
from embed import FailureSink, Runner, resize_crop, run_stream  # noqa: E402
from faces import read_rgb  # noqa: E402


def sem_data(stamp):
    s = dict(stamp)
    s.pop("created_at", None)
    return json.dumps(s, sort_keys=True, ensure_ascii=False)


def ligar_seed(args, encoder):
    out = Path(args.out_dir)
    if existing_parts(out, args.model, "frames", 0):
        print("ja ha partes na saida; nao ligo o 029 de novo")
        return
    partes = sorted(Path(args.seed_dir).glob(f"{args.model}_frames_s0_[0-9][0-9][0-9][0-9].npz"))
    if not partes:
        print(f"029 sem partes de {args.model}; calculo tudo")
        return
    meu = dict(encoder.stamp())
    meu.update({"tag": "frames", "shards": 1, "shard": 0})
    with np.load(partes[0], allow_pickle=False) as d:
        dele = json.loads(str(d["stamp"]))
    if sem_data(meu) != sem_data(dele):
        print("carimbo do 029 difere do encoder atual; calculo tudo")
        print("  029  :", sem_data(dele))
        print("  agora:", sem_data(meu))
        return
    out.mkdir(parents=True, exist_ok=True)
    for p in partes:
        (out / p.name).symlink_to(p)
    print(f"ligadas {len(partes)} partes do 029 (carimbo igual)")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--weights", default=None)
    p.add_argument("--gpu", type=int, default=0)
    p.add_argument("--fontes", required=True)
    p.add_argument("--blocos", required=True)
    p.add_argument("--out-dir", required=True)
    p.add_argument("--seed-dir", default=None)
    p.add_argument("--batch", type=int, default=64)
    p.add_argument("--chunk", type=int, default=20000)
    p.add_argument("--limit", type=int, default=0)
    args = p.parse_args()

    encoder = build_encoder(args.model, weights=args.weights, gpu=args.gpu)
    if args.seed_dir:
        ligar_seed(args, encoder)
    feitos = done_keys(args.out_dir, args.model, "frames", 0)
    print(f"Frames: {len(feitos)} chaves ja gravadas", flush=True)
    usa_kps = encoder.needs_keypoints
    cache = {"nome": None, "crops": None, "idx": None}

    def pendentes():
        vistos = 0
        with open(args.fontes) as fh:
            for linha in fh:
                c = linha.rstrip("\n").split("\t")
                if c[0] in feitos:
                    continue
                vistos += 1
                if args.limit and vistos > args.limit:
                    return
                yield c[0], (c[0], c[1], c[2:])

    def prepare(item):
        key, src, kps = item
        if src.startswith("B:"):
            _, nome, row = src.split(":")
            if cache["nome"] != nome:
                with np.load(f"{args.blocos}/{nome}", allow_pickle=False) as d:
                    cache.update(nome=nome, crops=d["crops"], idx=[str(k) for k in d["keys"]])
            row = int(row)
            if cache["idx"][row] != key:
                raise ValueError(f"bloco {nome} linha {row} tem {cache['idx'][row]}, esperado {key}")
            crop = cache["crops"][row]
        else:
            crop = resize_crop(read_rgb(src))
        if not usa_kps:
            return crop, None
        return crop, np.array([float(v) for v in kps], np.float32).reshape(5, 2)

    runner = Runner(encoder, args.out_dir, "frames", 0, 1, args.batch, args.chunk)
    falhas = FailureSink(args.out_dir, args.model, "frames", 0)
    run_stream(runner, pendentes(), prepare, falhas, args.batch)
    print(f"Concluido: {runner.n} embeddings novos, {falhas.total} falhas")


if __name__ == "__main__":
    main()
