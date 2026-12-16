import argparse
import csv
import json
import os
import stat
import random
import sys
import time
from array import array
from pathlib import Path

from clib_fiqa import (ATTRIBUTES, CLIB_ROOT, DEFAULT_CLIP,
                       DEFAULT_FIQA_WEIGHTS, EXTENSIONS, ClibFiqa)

DEFAULT_DET_SIZE = 320
DEFAULT_DET_THRESH = 0.5
DEFAULT_IO_WORKERS = 16
DEFAULT_TORCH_THREADS = 2

HERE = Path(__file__).resolve().parent
DEFAULT_OUTPUT = HERE / "output" / "fiqa_clib.jsonl"
DEFAULT_STRATA = HERE / "output" / "fiqa_strata.csv"
SIDECAR_NAME = "frames.json"

STRATA = ["hard", "medium", "easy"]
BUCKETS = ["selected", "discarded"]
INPUT_MODES = ["aligned", "bbox", "full"]
META_FIELDS = ["model", "input_mode", "align", "aligned"]
ALIGN_MODES = ["none", "insightface"]


def fsync_seguro(fh):
    if stat.S_ISREG(os.fstat(fh.fileno()).st_mode):
        os.fsync(fh.fileno())


def iter_frames(root, skip_dirs=()):
    skip_dirs = set(skip_dirs)
    for pasta, subpastas, arquivos in os.walk(root):
        subpastas.sort()
        if skip_dirs:
            subpastas[:] = [d for d in subpastas if d not in skip_dirs]
        base = Path(pasta)
        for nome in sorted(arquivos):
            if Path(nome).suffix.lower() in EXTENSIONS:
                yield base / nome


def collect_frames(root):
    return list(iter_frames(root))


def path_parts(relative):
    parts = relative.parts
    pid = parts[0] if len(parts) >= 2 else ""
    video_id = parts[1] if len(parts) >= 3 else ""
    bucket = parts[2] if len(parts) >= 4 else ""
    return pid, video_id, bucket


def iter_jsonl(path):
    if not path.exists():
        return
    with open(path, "r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                yield json.loads(line)
            except json.JSONDecodeError:
                continue


def read_jsonl(path):
    return {r["path"]: r for r in iter_jsonl(path)}


def caminhos_ok(path):
    feitos = set()
    for record in iter_jsonl(path):
        if record.get("status") == "ok":
            feitos.add(record["path"])
        else:
            feitos.discard(record["path"])
    return feitos


def write_atomic(path, writer):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8", newline="") as fh:
        writer(fh)
        fh.flush()
        fsync_seguro(fh)
    os.replace(tmp, path)


def build_model(args):
    if args.torch_threads:
        import torch
        torch.set_num_threads(args.torch_threads)
    preprocess = None
    if getattr(args, "align", "none") != "none":
        from align_faces import FaceAligner
        gpu_align = args.gpu_id if args.align_device == "cuda" else -1
        preprocess = FaceAligner(gpu_id=gpu_align, det_size=args.det_size,
                                 det_thresh=args.det_thresh,
                                 ort_threads=args.ort_threads,
                                 arena_enxuta=args.arena_enxuta)
    return ClibFiqa(
        clip_model=args.clip_model,
        fiqa_weights=args.fiqa_weights,
        clib_root=args.clib_root,
        device=args.device if args.device == "cpu" else f"cuda:{args.gpu_id}",
        preprocess=preprocess,
        io_workers=args.io_workers,
    )


def pendentes_em_lotes(root, args, feitos):
    shard_index, shard_total = 0, 1
    if args.shard:
        shard_index, shard_total = (int(x) for x in args.shard.split("/"))

    skip_dirs = set(BUCKETS) - {args.bucket} if args.bucket else set()

    lote = []
    vistos = 0
    for caminho in iter_frames(root, skip_dirs):
        relative = str(caminho.relative_to(root))
        if args.bucket and path_parts(Path(relative))[2] != args.bucket:
            continue
        if shard_total > 1 and vistos % shard_total != shard_index:
            vistos += 1
            continue
        vistos += 1
        if relative in feitos:
            continue

        lote.append((caminho, relative))
        if len(lote) == args.batch:
            yield lote
            lote = []
    if lote:
        yield lote


def cmd_score(args):
    root = Path(args.root).resolve()
    output = Path(args.output)

    feitos = caminhos_ok(output)
    print(f"{len(feitos)} frames ja pontuados no ledger; varrendo {root} "
          f"em streaming", flush=True)

    model = None
    meta = None
    output.parent.mkdir(parents=True, exist_ok=True)
    start = time.time()
    processed = 0
    sem_face = 0
    fh = None

    try:
        for lote in pendentes_em_lotes(root, args, feitos):
            if model is None:
                model = build_model(args)
                meta = {"model": Path(args.fiqa_weights).stem,
                        "input_mode": args.input_mode,
                        "align": args.align}
                fh = open(output, "a", encoding="utf-8")

            if args.limit:
                lote = lote[:args.limit - processed]

            paths = [str(p) for p, _ in lote]
            by_path = dict(model.score_paths(paths))

            for path, relative in lote:
                score = by_path[str(path)]
                pid, video_id, bucket = path_parts(Path(relative))
                record = {
                    "path": relative,
                    "pid": pid,
                    "video_id": video_id,
                    "bucket": bucket,
                    **meta,
                    **score,
                }
                fh.write(json.dumps(record, ensure_ascii=False) + "\n")
            fh.flush()
            fsync_seguro(fh)

            processed += len(lote)
            sem_face += sum(1 for s in by_path.values()
                            if s.get("aligned") is False)
            rate = processed / max(time.time() - start, 1e-6)
            t = getattr(model, "timings", {})
            print(f"[{processed}] {rate:.1f} img/s  "
                  f"io {t.get('io', 0):.2f}s  gpu {t.get('infer', 0):.2f}s  "
                  f"lote {len(lote)}", flush=True)

            if args.limit and processed >= args.limit:
                break
    finally:
        if fh is not None:
            fh.close()

    if not processed:
        print("nada pendente")
        return
    if args.align != "none" and sem_face:
        print(f"{sem_face} imagens sem face detectada foram pontuadas como "
              f"estavam (campo aligned=false)")
    print(f"{processed} frames pontuados, gravado em {output}")


def cmd_tertiles(args):
    low_q, high_q = args.quantiles
    if not 0.0 < low_q < high_q < 1.0:
        raise SystemExit("--quantiles exige 0 < baixo < alto < 1")

    entradas = [Path(p) for p in args.input]
    scores = array("d")
    for entrada in entradas:
        for record in iter_jsonl(entrada):
            if record.get("status") == "ok":
                scores.append(record["quality_score"])
    if not scores:
        print("nenhum registro ok")
        return

    ordenados = sorted(scores)
    n = len(ordenados)
    low_cut = ordenados[min(n - 1, int(n * low_q))]
    high_cut = ordenados[min(n - 1, int(n * high_q))]
    del ordenados, scores

    def stratum_of(score):
        if score < low_cut:
            return "hard"
        if score < high_cut:
            return "medium"
        return "easy"

    output = Path(args.output)
    fields = ["path", "pid", "video_id", "bucket", "quality_score",
              "stratum"] + ATTRIBUTES
    counts = {name: 0 for name in STRATA}
    vistos = set()

    def writer(fh):
        w = csv.DictWriter(fh, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        for entrada in entradas:
            for record in iter_jsonl(entrada):
                if record.get("status") != "ok":
                    continue
                if record["path"] in vistos:
                    continue
                vistos.add(record["path"])
                record["stratum"] = stratum_of(record["quality_score"])
                counts[record["stratum"]] += 1
                w.writerow(record)

    write_atomic(output, writer)
    n = sum(counts.values())

    print(f"n={n}  quantis {low_q:.4f}/{high_q:.4f}  "
          f"corte hard/medium={low_cut:.6f}  "
          f"corte medium/easy={high_cut:.6f}")
    print(f"hard={counts['hard']}  medium={counts['medium']}  "
          f"easy={counts['easy']}")
    print(f"gravado em {output}")


def cmd_sidecar(args):
    root = Path(args.root).resolve()
    por_diretorio = {}
    ignorados = 0
    incompletos = []
    for ledger in args.ledger:
        for record in iter_jsonl(Path(ledger)):
            relative = record["path"]
            if record.get("status") != "ok":
                ignorados += 1
                continue
            if any(k not in record for k in ["quality_score"] + ATTRIBUTES):
                incompletos.append(relative)
                continue
            rel = Path(relative)
            bloco = {
                **{k: sys.intern(str(record[k])) for k in META_FIELDS
                   if k in record and not isinstance(record[k], bool)},
                **{k: record[k] for k in META_FIELDS
                   if k in record and isinstance(record[k], bool)},
                "quality_score": record["quality_score"],
                **{a: sys.intern(record[a]) for a in ATTRIBUTES},
            }
            por_diretorio.setdefault(rel.parent, {})[rel.name] = bloco

    if not por_diretorio and not ignorados and not incompletos:
        print(f"nenhum registro em {' '.join(args.ledger)}")
        return

    escritos = 0
    frames = 0
    faltando = []
    for diretorio, do_diretorio in sorted(por_diretorio.items()):
        destino_dir = root / diretorio
        if not destino_dir.is_dir():
            faltando.append(str(diretorio))
            continue

        destino = destino_dir / args.name
        atual = {}
        if destino.exists():
            with open(destino, "r", encoding="utf-8") as fh:
                atual = json.load(fh)

        for nome, bloco in do_diretorio.items():
            entrada = atual.get(nome, {})
            entrada["fiqa"] = bloco
            atual[nome] = entrada

        if args.dry_run:
            print(f"[dry-run] {destino}: {len(do_diretorio)} frames")
        else:
            def escritor(fh, dados=atual):
                json.dump(dados, fh, ensure_ascii=False, indent=1)
                fh.write("\n")

            write_atomic(destino, escritor)
        escritos += 1
        frames += len(do_diretorio)

    verbo = "seriam gravados" if args.dry_run else "gravados"
    print(f"{verbo} {escritos} arquivos {args.name} cobrindo {frames} frames "
          f"em {root}")
    if ignorados:
        print(f"{ignorados} registros sem status ok ficaram de fora")
    if incompletos:
        print(f"{len(incompletos)} registros sem score ou atributo completo "
              f"ficaram de fora (primeiros: {incompletos[:3]})")
    if faltando:
        print(f"{len(faltando)} diretorios do ledger nao existem sob a raiz "
              f"(primeiros: {faltando[:3]})")


def cmd_check(args):
    root = Path(args.root).resolve()
    with open(args.annotations, "r", encoding="utf-8") as fh:
        previous = json.load(fh)

    index = {}
    for path in collect_frames(root):
        relative = path.relative_to(root)
        pid, video_id, _ = path_parts(relative)
        index.setdefault((pid, video_id, path.name), path)

    expected = []
    declared = 0
    for pid, videos in previous.items():
        for video_id, frames in videos.items():
            for name, annotation in frames.items():
                if annotation.get("status") != "ok":
                    continue
                declared += 1
                path = index.get((pid, video_id, name))
                if path is not None:
                    expected.append((path, annotation))

    print(f"{declared} frames ok no {args.annotations}, "
          f"{len(expected)} localizados em {root}")
    if not expected:
        print("nenhum frame localizado: raiz errada ou layout diferente")
        sys.exit(1)
    if len(expected) < declared / 2:
        print("menos da metade dos frames foi localizada: a amostra seria "
              "enviesada, confira a raiz antes de confiar no resultado")
        sys.exit(1)

    random.seed(args.seed)
    sample = random.sample(expected, min(args.n, len(expected)))
    paths = [str(p) for p, _ in sample]

    model = build_model(args)

    batched = dict(model.score_paths(paths))
    one_by_one = {}
    for path in paths:
        one_by_one.update(dict(model.score_paths([path])))

    worst_batched = 0.0
    worst_single = 0.0
    worst_internal = 0.0
    diverging = 0

    for path, reference in sample:
        key = str(path)
        new = batched[key]
        solo = one_by_one[key]
        if new.get("status") != "ok" or solo.get("status") != "ok":
            print(f"ERRO {path}: {new.get('message') or solo.get('message')}")
            diverging += 1
            continue

        d_batched = abs(new["quality_score"] - reference["quality_score"])
        d_single = abs(solo["quality_score"] - reference["quality_score"])
        d_internal = abs(new["quality_score"] - solo["quality_score"])
        worst_batched = max(worst_batched, d_batched)
        worst_single = max(worst_single, d_single)
        worst_internal = max(worst_internal, d_internal)

        changed = [a for a in ATTRIBUTES if new[a] != reference[a]]
        if d_batched > args.tolerance or changed:
            diverging += 1
            print(f"{path.name}: lote={d_batched:.2e} unitario={d_single:.2e} "
                  f"lote_vs_unitario={d_internal:.2e} atributos_mudados={changed}")

    print(f"amostra={len(sample)}  batch={len(paths)}  "
          f"tolerancia={args.tolerance:.0e}")
    print(f"antigo_vs_lote={worst_batched:.2e}  "
          f"antigo_vs_unitario={worst_single:.2e}  "
          f"lote_vs_unitario={worst_internal:.2e}  divergentes={diverging}")

    if diverging:
        if worst_single <= args.tolerance and worst_internal > args.tolerance:
            print("LEITURA: unitario bate com o annotations.json e a diferenca "
                  "esta no batching (fp16 + ordem de reducao). Nao e bug de "
                  "porte; afrouxe a tolerancia so depois de olhar a magnitude.")
        else:
            print("LEITURA: o caminho unitario tambem diverge do "
                  "annotations.json, o que aponta erro de porte (suspeito "
                  "principal: cache das features de texto), nao batching.")
        sys.exit(1)


def add_model_args(parser):
    parser.add_argument("--clib-root", default=str(CLIB_ROOT))
    parser.add_argument("--clip-model", default=str(DEFAULT_CLIP))
    parser.add_argument("--fiqa-weights", default=str(DEFAULT_FIQA_WEIGHTS))
    parser.add_argument("--device", default="cuda", choices=["cuda", "cpu"])
    parser.add_argument("--gpu-id", type=int, default=0)
    parser.add_argument("--align", default="none", choices=ALIGN_MODES,
                        help="alinhamento em memoria antes de pontuar; nada e "
                             "gravado em disco")
    parser.add_argument("--det-size", type=int, default=DEFAULT_DET_SIZE)
    parser.add_argument("--det-thresh", type=float, default=DEFAULT_DET_THRESH)
    parser.add_argument("--align-device", default="cuda",
                        choices=["cuda", "cpu"],
                        help="detector do alinhador; cpu evita um segundo "
                             "contexto CUDA no mesmo processo")
    parser.add_argument("--ort-threads", type=int, default=4,
                        help="threads intra-op do onnxruntime no alinhador")
    parser.add_argument("--arena-enxuta", action="store_true",
                        help="arena do CUDA provider em kSameAsRequested")
    parser.add_argument("--torch-threads", type=int,
                        default=DEFAULT_TORCH_THREADS,
                        help="threads de CPU do torch; nesta maquina o excesso "
                             "custa mais barreira de sincronizacao do que rende")
    parser.add_argument("--io-workers", type=int, default=DEFAULT_IO_WORKERS,
                        help="threads de leitura de imagem; a arvore dos "
                             "frames responde por latencia, nao por banda")


def main():
    parser = argparse.ArgumentParser(
        description="pontuacao FIQA (CLIB-FIQA) de frames do UFPR-PEs"
    )
    sub = parser.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("score", help="pontua frames e acumula em JSONL")
    p.add_argument("--root", required=True)
    p.add_argument("--output", default=str(DEFAULT_OUTPUT))
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--limit", type=int, default=0,
                   help="aplicado DEPOIS do shard e do resume")
    p.add_argument("--bucket", default="", choices=[""] + BUCKETS)
    p.add_argument("--shard", default="")
    p.add_argument("--input-mode", required=True, choices=INPUT_MODES,
                   help="dominio da imagem pontuada: crop alinhado, recorte "
                        "de bbox ou frame inteiro")
    add_model_args(p)
    p.set_defaults(func=cmd_score)

    p = sub.add_parser("sidecar",
                       help="deriva um JSON de anotacao por pasta de frames")
    p.add_argument("--root", required=True)
    p.add_argument("--ledger", nargs="+", default=[str(DEFAULT_OUTPUT)],
                   help="um ou mais JSONL; util quando a pontuacao foi "
                        "sharded em arquivos separados")
    p.add_argument("--name", default=SIDECAR_NAME)
    p.add_argument("--dry-run", action="store_true")
    p.set_defaults(func=cmd_sidecar)

    p = sub.add_parser("tertiles", help="corta o JSONL em easy/medium/hard")
    p.add_argument("--input", nargs="+", default=[str(DEFAULT_OUTPUT)],
                   help="um ou mais ledgers; nomeie os shards um a um")
    p.add_argument("--output", default=str(DEFAULT_STRATA))
    p.add_argument("--quantiles", nargs=2, type=float, metavar=("BAIXO", "ALTO"),
                   default=[1 / 3, 2 / 3],
                   help="fracoes da propria distribuicao que separam "
                        "hard/medium e medium/easy (padrao: tercis exatos)")
    p.set_defaults(func=cmd_tertiles)

    p = sub.add_parser("check", help="equivalencia contra annotations.json")
    p.add_argument("--root", required=True)
    p.add_argument("--annotations", required=True)
    p.add_argument("--n", type=int, default=10)
    p.add_argument("--tolerance", type=float, default=1e-4)
    p.add_argument("--seed", type=int, default=0)
    add_model_args(p)
    p.set_defaults(func=cmd_check)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
