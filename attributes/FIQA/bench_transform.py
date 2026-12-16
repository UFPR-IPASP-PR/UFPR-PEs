import argparse
import io
import os
import time
from pathlib import Path

from clib_fiqa import EXTENSIONS


def iter_frames(root, n):
    achados = []
    for pasta, subpastas, arquivos in os.walk(root):
        subpastas.sort()
        base = Path(pasta)
        for nome in sorted(arquivos):
            if Path(nome).suffix.lower() in EXTENSIONS:
                achados.append(base / nome)
                if len(achados) == n:
                    return achados
    return achados


def cronometrar(rotulo, fn):
    inicio = time.perf_counter()
    saida = fn()
    gasto = time.perf_counter() - inicio
    print(f"{rotulo:<34} {gasto:8.3f}s", flush=True)
    return saida, gasto


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", required=True)
    p.add_argument("--n", type=int, default=64)
    args = p.parse_args()

    print(f"OMP_NUM_THREADS={os.environ.get('OMP_NUM_THREADS', 'nao definido')}",
          flush=True)

    import torch
    import torchvision.transforms as T
    from PIL import Image

    print(f"torch.get_num_threads()={torch.get_num_threads()}", flush=True)

    caminhos = iter_frames(Path(args.root).resolve(), args.n)
    print(f"{len(caminhos)} arquivos", flush=True)

    brutos, _ = cronometrar("1) leitura pura (bytes)",
                            lambda: [c.read_bytes() for c in caminhos])
    tamanhos = sorted(len(b) for b in brutos)
    print(f"   tamanho: min {tamanhos[0]/1024:.1f} KB "
          f"mediana {tamanhos[len(tamanhos)//2]/1024:.1f} KB "
          f"max {tamanhos[-1]/1024:.1f} KB", flush=True)

    def decodificar():
        return [Image.open(io.BytesIO(b)).convert("RGB") for b in brutos]

    imagens, _ = cronometrar("2) decode a partir da memoria", decodificar)
    print(f"   dimensoes: {set(i.size for i in imagens)}", flush=True)

    resize = T.Resize([224, 224])
    to_tensor = T.ToTensor()
    normalize = T.Normalize(
        mean=[0.48145466, 0.4578275, 0.40821073],
        std=[0.26862954, 0.26130258, 0.27577711],
    )

    grandes, t_resize = cronometrar("3a) T.Resize 112->224 (PIL)",
                                    lambda: [resize(i) for i in imagens])
    tensores, t_totensor = cronometrar("3b) T.ToTensor",
                                       lambda: [to_tensor(i) for i in grandes])
    _, t_norm = cronometrar("3c) T.Normalize",
                            lambda: [normalize(t) for t in tensores])

    total = t_resize + t_totensor + t_norm
    print(f"\nTRANSFORM total {total:.3f}s "
          f"({total/max(len(caminhos), 1)*1000:.1f} ms/img)", flush=True)
    print(f"  resize    {t_resize/total*100:5.1f}%  (PIL, single-thread)")
    print(f"  totensor  {t_totensor/total*100:5.1f}%  (torch)")
    print(f"  normalize {t_norm/total*100:5.1f}%  (torch)")

    pilha = torch.stack(tensores)
    _, t_gpu = cronometrar("4) mesmo transform na GPU (ref)",
                           lambda: pilha.to("cuda:0", non_blocking=True))
    torch.cuda.synchronize()
    print(f"   stack+H2D de {tuple(pilha.shape)} em {t_gpu:.3f}s")


if __name__ == "__main__":
    main()
