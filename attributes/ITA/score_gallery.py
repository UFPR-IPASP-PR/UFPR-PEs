import argparse
import csv
import json
import os
import stat
import re
import sys
import time
from collections import Counter
from pathlib import Path

from PIL import Image

import ita as ita_mod

HERE = Path(__file__).resolve().parent
ALIGNER_PATH = HERE.parent / "FIQA" / "align_faces.py"

# DEFAULT_GALLERY = "/nobackup3/face_rec_pep/UFPR_PEs/image_gallery_completed"
DEFAULT_GALLERY = "/experiments/adsouza/image_gallery_DETECTED_FACES_RETINAFACE_scales=[0.5]_thresh=0.5_nms=0.4/imgs_112x112/"
DEFAULT_OUTPUT = HERE / "output" / "ita_gallery_v1.jsonl"
DEFAULT_BANDS = HERE / "output" / "ita_bands_v1.csv"
DEFAULT_DET_SIZE = 640
DEFAULT_DET_THRESH = 0.5
EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp"}
PID_REGEX = r"^(\d+)"


def fsync_seguro(fh):
    if stat.S_ISREG(os.fstat(fh.fileno()).st_mode):
        os.fsync(fh.fileno())


def build_aligner(args):
    if "align_faces" in sys.modules:
        FaceAligner = sys.modules["align_faces"].FaceAligner
    else:
        import importlib.util
        if not ALIGNER_PATH.exists():
            raise FileNotFoundError(
                f"alinhador nao encontrado em {ALIGNER_PATH}: o ITA reusa o "
                f"FaceAligner do FIQA"
            )
        spec = importlib.util.spec_from_file_location("align_faces",
                                                      ALIGNER_PATH)
        modulo = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(modulo)
        FaceAligner = modulo.FaceAligner
    return FaceAligner(gpu_id=args.gpu_id, det_size=args.det_size,
                       det_thresh=args.det_thresh,
                       ort_threads=getattr(args, "ort_threads", 4),
                       arena_enxuta=getattr(args, "arena_enxuta", False))


def collect_images(gallery_dir):
    pasta = Path(gallery_dir)
    if not pasta.is_dir():
        raise NotADirectoryError(f"galeria nao encontrada em {pasta}")
    return sorted(p for p in pasta.iterdir()
                  if p.is_file() and p.suffix.lower() in EXTENSIONS)


def extract_pid(name, rx):
    m = rx.match(name)
    return m.group(1) if m else ""


def parse_pids(texto):
    return list(dict.fromkeys(p.strip() for p in texto.split(",") if p.strip()))


def filter_by_pids(imagens, pids, rx):
    por_pid = {}
    for caminho in imagens:
        por_pid.setdefault(extract_pid(caminho.name, rx), []).append(caminho)
    selecionados = []
    faltando = []
    for pid in pids:
        if pid in por_pid:
            selecionados.extend(por_pid[pid])
        else:
            faltando.append(pid)
    return selecionados, faltando


def selecionar_pids(imagens, args, rx):
    escolhidas, faltando = filter_by_pids(imagens, parse_pids(args.pids), rx)
    if faltando:
        print(f"sem imagem na galeria para os PIDs: {', '.join(faltando)}")
    if not escolhidas:
        print("nenhum dos PIDs pedidos existe na galeria")
    return escolhidas


def read_jsonl(path):
    done = {}
    if not path.exists():
        return done
    with open(path, "r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                continue
            done[record["file"]] = record
    return done


def write_atomic(path, writer):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8", newline="") as fh:
        writer(fh)
        fh.flush()
        fsync_seguro(fh)
    os.replace(tmp, path)


def cmd_score(args):
    gallery = Path(args.gallery_dir)
    output = Path(args.output)
    rx = re.compile(args.pid_regex)
    imagens = collect_images(gallery)
    if not imagens:
        print(f"nenhuma imagem em {gallery}")
        return

    if args.pids:
        imagens = selecionar_pids(imagens, args, rx)
        if not imagens:
            return
    elif args.shard:
        indice, total = (int(x) for x in args.shard.split("/"))
        imagens = [p for i, p in enumerate(imagens) if i % total == indice]

    feitos = read_jsonl(output)
    pendentes = [p for p in imagens
                 if feitos.get(p.name, {}).get("status") != "ok"]
    if args.limit and not args.pids:
        pendentes = pendentes[:args.limit]

    print(f"{len(imagens)} imagens no escopo, {len(feitos)} ja no jsonl, "
          f"{len(pendentes)} pendentes", flush=True)
    if not pendentes:
        return

    aligner = None if args.pre_aligned else build_aligner(args)

    output.parent.mkdir(parents=True, exist_ok=True)
    inicio = time.time()
    contagem = Counter()

    with open(output, "a", encoding="utf-8") as fh:
        for i, caminho in enumerate(pendentes, 1):
            registro = {"file": caminho.name,
                        "pid": extract_pid(caminho.name, rx),
                        "normalized": args.normalize,
                        "det_size": args.det_size,
                        "det_thresh": args.det_thresh}
            try:
                imagem = Image.open(caminho).convert("RGB")
                if aligner is None:
                    crop = imagem if imagem.size == (ita_mod.CROP_SIZE, ita_mod.CROP_SIZE) \
                        else imagem.resize((ita_mod.CROP_SIZE, ita_mod.CROP_SIZE), Image.BICUBIC)
                    registro.update(ita_mod.measure(crop, normalize=args.normalize))
                else:
                    crop, info = aligner(imagem)
                    if not info.get("aligned"):
                        registro["status"] = "sem_face"
                    else:
                        registro.update(ita_mod.measure(crop, normalize=args.normalize))
            except Exception as e:
                registro["status"] = "erro"
                registro["message"] = str(e)

            contagem[registro["status"]] += 1
            fh.write(json.dumps(registro, ensure_ascii=False) + "\n")

            if i % args.flush_every == 0 or i == len(pendentes):
                fh.flush()
                fsync_seguro(fh)
                taxa = i / max(time.time() - inicio, 1e-6)
                print(f"[{i}/{len(pendentes)}] {taxa:.1f} img/s "
                      f"{dict(contagem)}", flush=True)

    print(f"gravado em {output}")


def cmd_bands(args):
    registros = [r for r in read_jsonl(Path(args.input)).values()
                 if r.get("status") == "ok"]
    if not registros:
        print("nenhum registro ok")
        return

    valores = sorted(r["ita"] for r in registros)
    n = len(valores)
    q = lambda p: valores[min(n - 1, int(p * n))]
    contagem = Counter(r["band"] for r in registros)

    campos = ["file", "pid", "ita", "band", "ita_spread", "ita_iqr",
              "kept_fraction", "L", "b", "skin_pixels"]

    def escritor(fh):
        w = csv.DictWriter(fh, fieldnames=campos, extrasaction="ignore")
        w.writeheader()
        for r in sorted(registros, key=lambda x: x["file"]):
            w.writerow(r)

    write_atomic(Path(args.output), escritor)

    print(f"n={n}  min={valores[0]:.2f}  p25={q(.25):.2f}  "
          f"mediana={q(.5):.2f}  p75={q(.75):.2f}  max={valores[-1]:.2f}")
    for _, nome in ita_mod.BANDS:
        print(f"{nome}: {contagem.get(nome, 0)}")
    print(f"{ita_mod.DARKEST_BAND}: {contagem.get(ita_mod.DARKEST_BAND, 0)}")

    margem = args.border_margin
    perto = [r for r in registros
             if any(abs(r["ita"] - limite) <= margem
                    for limite, _ in ita_mod.BANDS)]
    print(f"{len(perto)} de {n} ({100 * len(perto) / n:.1f}%) a menos de "
          f"{margem}° de uma fronteira de faixa: ruido dessa ordem troca "
          f"a faixa")

    instaveis = [r for r in registros
                 if r.get("ita_spread", 0) > args.max_spread]
    print(f"{len(instaveis)} de {n} ({100 * len(instaveis) / n:.1f}%) com "
          f"desacordo entre patches acima de {args.max_spread}°: iluminacao "
          f"direcional, medida pouco confiavel")
    print(f"gravado em {args.output}")


def painel_original(imagem, lado):
    fundo = Image.new("RGB", (lado, lado), (24, 24, 24))
    copia = imagem.copy()
    copia.thumbnail((lado, lado))
    fundo.paste(copia, ((lado - copia.width) // 2, (lado - copia.height) // 2))
    return fundo


def painel_patches(crop):
    from PIL import ImageDraw
    copia = crop.copy()
    desenho = ImageDraw.Draw(copia)
    for y0, y1, x0, x1 in ita_mod.PATCHES.values():
        desenho.rectangle([x0, y0, x1 - 1, y1 - 1], outline=(255, 0, 255))
    return copia


def painel_mascara(crop):
    import numpy as np
    arr = np.asarray(crop, dtype=np.uint8)
    mask = ita_mod.selection_mask(crop)
    saida = (arr * 0.18).astype(np.uint8)
    saida[mask] = arr[mask]
    return Image.fromarray(saida)


def cmd_sample(args):
    import random

    galeria = Path(args.gallery_dir)
    imagens = collect_images(galeria)
    if not imagens:
        print(f"nenhuma imagem em {galeria}")
        return

    if args.pids:
        amostra = selecionar_pids(imagens, args, re.compile(args.pid_regex))
        if not amostra:
            return
    else:
        random.seed(args.seed)
        amostra = random.sample(imagens, min(args.n, len(imagens)))

    aligner = None if args.pre_aligned else build_aligner(args)

    destino = Path(args.out_dir)
    destino.mkdir(parents=True, exist_ok=True)
    lado = ita_mod.CROP_SIZE
    escrito = 0

    for caminho in amostra:
        imagem = Image.open(caminho).convert("RGB")
        if aligner is None:
            crop = imagem if imagem.size == (lado, lado) \
                else imagem.resize((lado, lado), Image.BICUBIC)
        else:
            crop, info = aligner(imagem)
            if not info.get("aligned"):
                print(f"{caminho.name}: sem face detectada")
                continue

        if args.normalize:
            crop = ita_mod.normalize_illumination(crop)
        medida = ita_mod.measure(crop)
        paineis = [painel_original(imagem, lado), crop,
                   painel_patches(crop), painel_mascara(crop)]
        folha = Image.new("RGB", (lado * len(paineis), lado))
        for i, painel in enumerate(paineis):
            folha.paste(painel, (i * lado, 0))
        if args.scale > 1:
            folha = folha.resize((folha.width * args.scale,
                                  folha.height * args.scale), Image.NEAREST)

        if medida["status"] == "ok":
            rotulo = (f"ita{medida['ita']:.1f}_{medida['band']}"
                      f"_spread{medida['ita_spread']:.0f}"
                      f"_frac{medida['kept_fraction']:.2f}")
        else:
            rotulo = medida["status"]
        folha.save(destino / f"{caminho.stem}_{rotulo}.png")
        escrito += 1
        print(f"{caminho.name}: {rotulo}", flush=True)

    print(f"{escrito} folhas gravadas em {destino}")
    print("paineis, da esquerda para a direita: original, crop alinhado, "
          "patches amostrados, pixels que sobreviveram ao filtro YCbCr")


def main():
    parser = argparse.ArgumentParser(
        description="ITA (Individual Typology Angle) da galeria do UFPR-PEs"
    )
    sub = parser.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("score", help="mede ITA por imagem de galeria")
    p.add_argument("--gallery-dir", default=DEFAULT_GALLERY)
    p.add_argument("--output", default=str(DEFAULT_OUTPUT))
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--shard", default="")
    p.add_argument("--normalize", action="store_true", help="achata a rampa de iluminacao no canal L antes de medir")
    p.add_argument("--pre-aligned", action="store_true", help="imagens ja sao crops alinhados; pula o detector")
    p.add_argument("--pids", default="", help="lista de PIDs separados por virgula; ignora --limit e --shard fora dessa selecao")
    p.add_argument("--pid-regex", default=PID_REGEX)
    p.add_argument("--gpu-id", type=int, default=0)
    p.add_argument("--det-size", type=int, default=DEFAULT_DET_SIZE)
    p.add_argument("--det-thresh", type=float, default=DEFAULT_DET_THRESH)
    p.add_argument("--flush-every", type=int, default=50)
    p.set_defaults(func=cmd_score)

    p = sub.add_parser("sample", help="folhas de contato para inspecao visual")
    p.add_argument("--gallery-dir", default=DEFAULT_GALLERY)
    p.add_argument("--out-dir", default=str(HERE / "output" / "samples"))
    p.add_argument("--n", type=int, default=12)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--normalize", action="store_true", help="achata a rampa de iluminacao no canal L antes de medir")
    p.add_argument("--pids", default="", help="lista de PIDs separados por virgula; substitui o sorteio por --n/--seed")
    p.add_argument("--pid-regex", default=PID_REGEX)
    p.add_argument("--pre-aligned", action="store_true", help="imagens ja sao crops alinhados; pula o detector")
    p.add_argument("--scale", type=int, default=3)
    p.add_argument("--gpu-id", type=int, default=0)
    p.add_argument("--det-size", type=int, default=DEFAULT_DET_SIZE)
    p.add_argument("--det-thresh", type=float, default=DEFAULT_DET_THRESH)
    p.set_defaults(func=cmd_sample)

    p = sub.add_parser("bands", help="distribuicao por faixa de ITA")
    p.add_argument("--input", default=str(DEFAULT_OUTPUT))
    p.add_argument("--output", default=str(DEFAULT_BANDS))
    p.add_argument("--border-margin", type=float, default=2.0)
    p.add_argument("--max-spread", type=float, default=20.0)
    p.set_defaults(func=cmd_bands)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
