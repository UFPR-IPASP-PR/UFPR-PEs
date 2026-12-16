import argparse
import sys
from pathlib import Path

import numpy as np

from base import MODELS_DIR, OUTPUT_DIR, FaceEncoder, done_keys
from embed import (FailureSink, Runner, conferir_caminhos, in_shard,
                   iter_list_file, resize_crop, run_stream)
from faces import FaceAligner, read_rgb

DEFAULT_REPO = MODELS_DIR / "CLIB-FIQA"


class ClibFiqa(FaceEncoder):
    name = "clibfiqa"
    dim = 1
    channel_order = "RGB"
    norm_range = "[-1,1]"
    needs_keypoints = False
    kind = "quality"
    requires_weights = True

    def __init__(self, weights=None, repo=None, gpu=0, verbose=True):
        import torch
        self.torch = torch
        self.repo = Path(repo or DEFAULT_REPO)
        if weights is None:
            raise ValueError(
                "CLIB-FIQA exige --weights apontando para o checkpoint")
        self.weights = Path(weights)
        if not self.weights.exists():
            raise FileNotFoundError(
                f"pesos CLIB-FIQA nao encontrados em {self.weights}")
        if not self.repo.is_dir():
            raise FileNotFoundError(
                f"clone do CLIB-FIQA nao encontrado em {self.repo}")
        raiz = str(self.repo)
        if raiz not in sys.path:
            sys.path.insert(0, raiz)
        self.device = torch.device("cpu" if gpu < 0 else f"cuda:{gpu}")
        self.model = self._load()
        if verbose:
            print(f"[clibfiqa] {self.weights.name}, device {self.device}",
                  flush=True)

    def _load(self):
        raise NotImplementedError(
            "preencher conforme a API do clone do CLIB-FIQA: construir a rede, "
            "carregar o state_dict de self.weights, mover para self.device e "
            "colocar em eval(). Ver inference.py do repositorio oficial.")

    def _score(self, tensor):
        saida = self.model(tensor)
        if isinstance(saida, (tuple, list)):
            saida = saida[0]
        if isinstance(saida, dict):
            for chave in ("quality", "score", "logits"):
                if chave in saida:
                    saida = saida[chave]
                    break
        return saida

    def stamp(self):
        return {
            "model": self.name,
            "weights": self.weights.name,
            "dim": self.dim,
            "channel_order": self.channel_order,
            "preprocess": "((x / 255) - 0.5) / 0.5, NCHW, 112x112",
            "medido_em": "frame de query alinhado, o mesmo crop que alimenta "
                         "os reconhecedores",
        }

    def embed(self, crops, keypoints=None):
        torch = self.torch
        tensor = torch.from_numpy(self._batch(crops)).to(self.device)
        with torch.no_grad():
            saida = self._score(tensor)
        score = np.asarray(saida.float().cpu().numpy(), dtype=np.float32)
        score = score.reshape(len(crops), -1)
        if score.shape[1] != 1:
            raise RuntimeError(
                f"o modelo devolveu {score.shape[1]} valores por imagem; "
                f"_score precisa reduzir isso a um escalar de qualidade")
        return score


def cmd_score(args):
    conferir_caminhos(args, com_galeria=False)
    encoder = ClibFiqa(weights=args.weights, repo=args.repo, gpu=args.gpu)
    aligner = (FaceAligner(gpu=args.gpu, det_size=args.det_size)
               if args.align == "detect" else None)
    raiz = Path(args.root)

    feitos = done_keys(args.out_dir, encoder.name, "frames", args.shard)
    print(f"FIQA: {len(feitos)} chaves ja gravadas neste shard")

    def pendentes():
        vistos = 0
        for i, relativo in enumerate(iter_list_file(args.list)):
            if not in_shard(i, args.shard, args.shards) or relativo in feitos:
                continue
            vistos += 1
            if args.limit and vistos > args.limit:
                return
            yield relativo, raiz / relativo

    def prepare(arquivo):
        rgb = read_rgb(arquivo)
        if args.align == "detect":
            crop, _ = aligner.align(rgb)
            return crop, None
        return resize_crop(rgb), None

    runner = Runner(encoder, args.out_dir, "frames", args.shard, args.shards,
                    args.batch, args.chunk)
    falhas = FailureSink(args.out_dir, encoder.name, "frames", args.shard)
    run_stream(runner, pendentes(), prepare, falhas, args.batch)
    print(f"Concluido: {runner.n} scores novos, {falhas.total} falhas")
    return 0


def build_parser():
    parser = argparse.ArgumentParser(
        description="Score de qualidade CLIB-FIQA por frame de query")
    sub = parser.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("score", help="calcula o score de cada frame da lista")
    s.add_argument("--weights", required=True)
    s.add_argument("--repo", default=str(DEFAULT_REPO),
                   help="clone do CLIB-FIQA")
    s.add_argument("--list", required=True)
    s.add_argument("--root", required=True,
                   help="raiz a que os caminhos da lista sao relativos")
    s.add_argument("--align", choices=["none", "detect"], default="none",
                   help="none assume recorte alinhado 112x112")
    s.add_argument("--gpu", type=int, default=0)
    s.add_argument("--det-size", type=int, default=640)
    s.add_argument("--out-dir", default=str(OUTPUT_DIR))
    s.add_argument("--batch", type=int, default=64)
    s.add_argument("--chunk", type=int, default=20000)
    s.add_argument("--shard", type=int, default=0)
    s.add_argument("--shards", type=int, default=1)
    s.add_argument("--limit", type=int, default=0)
    s.set_defaults(func=cmd_score)

    return parser


def main():
    args = build_parser().parse_args()
    return args.func(args) or 0


if __name__ == "__main__":
    sys.exit(main())