import argparse
import csv
import json
import re
import sys
import time
from pathlib import Path

import numpy as np

from base import (OUTPUT_DIR, append_failures, available_models, build_encoder,
                  done_keys, existing_parts, load_embeddings, merge_parts,
                  save_part)
from faces import CROP_SIZE, TEMPLATE_KPS, FaceAligner, read_rgb

GALLERY_DIR = "/nobackup3/face_rec_pep/UFPR_PEs/dataset_v3/image_gallery"


def iter_list_file(path):
    caminho = Path(path)
    if caminho.suffix == ".jsonl":
        with open(caminho) as fh:
            for linha in fh:
                linha = linha.strip()
                if not linha:
                    continue
                registro = json.loads(linha)
                if registro.get("status", "ok") != "ok":
                    continue
                yield registro["path"]
    elif caminho.suffix == ".csv":
        with open(caminho, newline="") as fh:
            for registro in csv.DictReader(fh):
                yield registro["path"]
    else:
        with open(caminho) as fh:
            for linha in fh:
                linha = linha.strip()
                if linha:
                    yield linha

KPS_FIELDS = [f"kps{k}_{a}" for k in range(5) for a in ("x", "y")]


def load_kps_file(path):
    if not path:
        raise SystemExit("--kps file exige --kps-file")
    mapa = {}
    with open(path, newline="") as fh:
        for r in csv.DictReader(fh):
            pontos = [float(r[c]) for c in KPS_FIELDS]
            mapa[str(Path(r["path"]))] = np.array(pontos, dtype=np.float32).reshape(5, 2)
    return mapa

def iter_gallery(gallery_dir, pid_regex):
    rx = re.compile(pid_regex)
    for arquivo in sorted(Path(gallery_dir).iterdir()):
        m = rx.search(arquivo.name)
        if m:
            yield m.group(1), arquivo


def conferir_caminhos(args, com_galeria=True):
    raiz = Path(args.root)
    if not raiz.is_dir():
        raise SystemExit(
            f"--root nao e um diretorio: {raiz}\n"
            f"se o caminho tem '=' ou '[', exporte entre aspas simples e sem "
            f"barra invertida — escape virou parte do nome")
    if not Path(args.list).is_file():
        raise SystemExit(f"--list nao encontrado: {args.list}")
    if com_galeria and not Path(args.gallery_dir).is_dir():
        raise SystemExit(f"--gallery-dir nao e um diretorio: "
                         f"{args.gallery_dir}")


def in_shard(indice, shard, shards):
    return shards <= 1 or indice % shards == shard


def resize_crop(rgb):
    if rgb.shape[0] == CROP_SIZE and rgb.shape[1] == CROP_SIZE:
        return rgb
    import cv2
    return cv2.resize(rgb, (CROP_SIZE, CROP_SIZE),
                      interpolation=cv2.INTER_LINEAR)


class Runner:

    def __init__(self, encoder, out_dir, tag, shard, shards, batch, chunk,
                 verbose=True):
        self.encoder = encoder
        self.out_dir = Path(out_dir)
        self.tag = tag
        self.shard = shard
        self.shards = shards
        self.batch = batch
        self.chunk = chunk
        self.verbose = verbose
        self.stamp = dict(encoder.stamp())
        self.stamp.update({"tag": tag, "shards": shards, "shard": shard,
                           "created_at": time.strftime("%Y-%m-%dT%H:%M:%S")})
        self.part = len(existing_parts(self.out_dir, encoder.name, tag, shard))
        self.buffer_keys = []
        self.buffer_emb = []
        self.n = 0
        self.inicio = time.perf_counter()

    def add(self, keys, crops, keypoints):
        emb = self.encoder.embed(crops, keypoints if
                                 self.encoder.needs_keypoints else None)
        self.buffer_keys.extend(keys)
        self.buffer_emb.append(emb)
        self.n += len(keys)
        if len(self.buffer_keys) >= self.chunk:
            self.flush()

    def flush(self):
        if not self.buffer_keys:
            return
        destino = save_part(self.out_dir, self.encoder.name, self.tag,
                            self.shard, self.part, self.buffer_keys,
                            np.concatenate(self.buffer_emb), self.stamp)
        self.part += 1
        self.buffer_keys = []
        self.buffer_emb = []
        if self.verbose:
            taxa = self.n / max(time.perf_counter() - self.inicio, 1e-6)
            print(f"  [{self.n}] {destino.name} ({taxa:.1f} img/s)", flush=True)


class FailureSink:

    def __init__(self, out_dir, model, tag, shard):
        self.destino = (out_dir, model, tag, shard)
        self.total = 0

    def __call__(self, chave, mensagem):
        self.total += 1
        append_failures(*self.destino, [(chave, mensagem)])


def failure_sink(args, tag):
    return FailureSink(args.out_dir, args.model, tag, args.shard)


def run_stream(runner, itens, prepare, on_failure, batch):
    keys, crops, kps = [], [], []
    for chave, origem in itens:
        try:
            crop, ponto = prepare(origem)
        except Exception as e:
            on_failure(chave, str(e))
            continue
        if crop is None:
            on_failure(chave, "sem face detectada")
            continue
        keys.append(chave)
        crops.append(crop)
        kps.append(ponto)
        if len(keys) >= batch:
            runner.add(keys, crops, kps)
            keys, crops, kps = [], [], []
    if keys:
        runner.add(keys, crops, kps)
    runner.flush()


def cmd_gallery(args):
    encoder = build_encoder(args.model, weights=args.weights, gpu=args.gpu)
    aligner = FaceAligner(gpu=args.gpu, det_size=args.det_size)
    feitos = done_keys(args.out_dir, args.model, "gallery", args.shard)
    print(f"Galeria: {len(feitos)} chaves ja gravadas neste shard")

    def pendentes():
        vistos = 0
        for i, (pid, arquivo) in enumerate(iter_gallery(args.gallery_dir,
                                                        args.pid_regex)):
            if not in_shard(i, args.shard, args.shards) or pid in feitos:
                continue
            vistos += 1
            if args.limit and vistos > args.limit:
                return
            yield pid, arquivo

    kps_mapa = load_kps_file(args.kps_file) if args.kps == "file" else None

    def prepare(arquivo):
        rgb = read_rgb(arquivo)
        if args.align == "detect":
            return aligner.align(rgb)
        crop = resize_crop(rgb)
        if not encoder.needs_keypoints:
            return crop, None
        if args.kps == "file":
            return crop, kps_mapa[str(Path(arquivo))].copy()
        if args.kps == "template":
            return crop, TEMPLATE_KPS.copy()
        kps, _ = aligner.keypoints_of_crop(crop)
        return crop, kps

    runner = Runner(encoder, args.out_dir, "gallery", args.shard, args.shards,
                    args.batch, args.chunk)
    falhas = failure_sink(args, "gallery")
    run_stream(runner, pendentes(), prepare, falhas, args.batch)
    print(f"Concluido: {runner.n} embeddings novos, {falhas.total} falhas")


def cmd_frames(args):
    conferir_caminhos(args, com_galeria=False)
    encoder = build_encoder(args.model, weights=args.weights, gpu=args.gpu)
    precisa_detectar = (args.align == "detect"
                        or (encoder.needs_keypoints and args.kps == "detect"))
    aligner = (FaceAligner(gpu=args.gpu, det_size=args.det_size)
               if precisa_detectar else None)
    raiz = Path(args.root)
    feitos = done_keys(args.out_dir, args.model, "frames", args.shard)
    print(f"Frames: {len(feitos)} chaves ja gravadas neste shard")

    def pendentes():
        vistos = 0
        for i, relativo in enumerate(iter_list_file(args.list)):
            if not in_shard(i, args.shard, args.shards) or relativo in feitos:
                continue
            vistos += 1
            if args.limit and vistos > args.limit:
                return
            yield relativo, raiz / relativo

    kps_mapa = load_kps_file(args.kps_file) if args.kps == "file" else None

    def prepare(arquivo):
        rgb = read_rgb(arquivo)
        if args.align == "detect":
            return aligner.align(rgb)
        crop = resize_crop(rgb)
        if not encoder.needs_keypoints:
            return crop, None
        if args.kps == "file":
            return crop, kps_mapa[str(Path(arquivo))].copy()
        if args.kps == "template":
            return crop, TEMPLATE_KPS.copy()
        kps, _ = aligner.keypoints_of_crop(crop)
        return crop, kps

    runner = Runner(encoder, args.out_dir, "frames", args.shard, args.shards,
                    args.batch, args.chunk)
    falhas = failure_sink(args, "frames")
    run_stream(runner, pendentes(), prepare, falhas, args.batch)
    print(f"Concluido: {runner.n} embeddings novos, {falhas.total} falhas")


def cmd_merge(args):
    destino = Path(args.out or (Path(args.out_dir) /
                                f"{args.model}_{args.tag}.npz"))
    destino, n, partes = merge_parts(args.out_dir, args.model, args.tag,
                                     destino)
    print(f"{destino}: {n} chaves de {partes} partes")
    chaves, matriz, stamp = load_embeddings(destino, expect_model=args.model)
    print(f"conferencia: matriz {matriz.shape}, "
          f"norma media {np.linalg.norm(matriz, axis=1).mean():.6f}")
    print(json.dumps(stamp, ensure_ascii=False, indent=2))


def cmd_identify(args):
    conferir_caminhos(args)
    matriz = np.load(args.gallery_npy).astype(np.float32)
    with open(args.gallery_index) as fh:
        indice = json.load(fh)
    pids = [None] * len(matriz)
    for pid, linha in indice.items():
        if linha < len(pids):
            pids[linha] = pid
    matriz = matriz / np.maximum(
        np.linalg.norm(matriz, axis=1, keepdims=True), 1e-9)
    print(f"Galeria: {matriz.shape[0]} embeddings, {len(indice)} PIDs "
          f"({args.gallery_npy})")

    encoder = build_encoder(args.model, weights=args.weights, gpu=args.gpu)
    aligner = FaceAligner(gpu=args.gpu, det_size=args.det_size)
    pares = sample_pairs(args)

    for pid, retrato, frame in pares:
        try:
            crop_f = resize_crop(read_rgb(frame))
            crop_r, kps_r = aligner.align(read_rgb(retrato))
        except Exception as e:
            print(f"pid {pid}: {e}")
            continue
        alvos = [crop_f] + ([crop_r] if crop_r is not None else [])
        embs = embed_all(encoder, alvos,
                         [TEMPLATE_KPS.copy()] * len(alvos), args.batch)

        sims = embs[0] @ matriz.T
        ordem = np.argsort(-sims)[:args.top]
        linha_pid = indice.get(pid)
        proprio = float(sims[linha_pid]) if linha_pid is not None else None
        posicao = (int((sims > proprio).sum()) + 1) if proprio is not None \
            else None
        retrato_cos = float(embs[0] @ embs[1]) if len(embs) > 1 else None

        print(f"\npid {pid}  frame {Path(frame).name}")
        if proprio is not None:
            print(f"  proprio PID na galeria: cos {proprio:+.4f}, "
                  f"rank {posicao} de {len(sims)}")
        if retrato_cos is not None:
            print(f"  contra o retrato lido do disco: cos {retrato_cos:+.4f}")
        for i in ordem:
            marca = "  <- proprio" if pids[i] == pid else ""
            print(f"  top: pid {pids[i]:>8}  cos {sims[i]:+.4f}{marca}")


def iter_list_scored(path):
    caminho = Path(path)
    if caminho.suffix == ".csv":
        with open(caminho, newline="") as fh:
            leitor = csv.DictReader(fh)
            campo = "quality_score" if "quality_score" in (
                leitor.fieldnames or []) else None
            for registro in leitor:
                nota = float(registro[campo]) if campo else 0.0
                yield registro["path"], nota
        return
    for relativo in iter_list_file(path):
        yield relativo, 0.0


def sample_pairs(args):
    melhor = {}
    for relativo, nota in iter_list_scored(args.list):
        pid = relativo.split("/", 1)[0]
        atual = melhor.get(pid)
        if atual is None or nota > atual[1]:
            melhor[pid] = (relativo, nota)

    retratos = dict(iter_gallery(args.gallery_dir, args.pid_regex))
    pares = [(pid, retratos[pid], Path(args.root) / rel)
             for pid, (rel, _) in sorted(melhor.items()) if pid in retratos]
    notas = [nota for pid, (_, nota) in sorted(melhor.items())
             if pid in retratos][:args.limit]
    if notas and max(notas) > 0:
        print(f"Frames escolhidos por qualidade: score "
              f"{min(notas):.4f}–{max(notas):.4f}")
    return pares[:args.limit]


def separation(gallery_emb, frame_emb):
    similaridades = gallery_emb @ frame_emb.T
    n = len(similaridades)
    genuinos = np.diag(similaridades)
    impostores = similaridades[~np.eye(n, dtype=bool)].reshape(n, n - 1)
    vitorias = genuinos[:, None] > impostores
    return {
        "genuinos": genuinos,
        "genuino_medio": float(genuinos.mean()),
        "impostor_medio": float(impostores.mean()),
        "margem": float(genuinos.mean() - impostores.mean()),
        "auc": float(vitorias.mean()),
        "rank1": float(vitorias.all(1).mean()),
    }


def embed_all(encoder, crops, keypoints, batch):
    saidas = []
    for i in range(0, len(crops), batch):
        pedaco = crops[i:i + batch]
        pontos = keypoints[i:i + batch] if encoder.needs_keypoints else None
        saidas.append(encoder.embed(pedaco, pontos))
    return np.concatenate(saidas)


def check_variants(encoder):
    trocado = "BGR" if encoder.channel_order == "RGB" else "RGB"
    variantes = [("canal trocado", {"channel_order": trocado})]
    if encoder.name != "arcface":
        # testa a normalizacao oposta a declarada; antes so testava [0,1],
        # o que nao media nada em modelo declarado [0,1] (ex.: magface)
        outra = "[-1,1]" if encoder.norm_range == "[0,1]" else "[0,1]"
        variantes.append((f"norm {outra}", {"norm_range": outra}))
    if encoder.needs_keypoints:
        variantes += [
            ("kps em pixel", {"kps_scale": 1.0}),
            ("kps (y,x)", {"kps_order": "yx"}),
            ("kps template", {"kps_template": True}),
        ]
    return variantes


def measure_variant(encoder, retratos, kps_retrato, frames, kps_frame, batch,
                    ajustes):
    ajustes = dict(ajustes)
    template = ajustes.pop("kps_template", False)
    original = {campo: getattr(encoder, campo) for campo in ajustes}
    for campo, valor in ajustes.items():
        setattr(encoder, campo, valor)
    if template:
        kps_retrato = [TEMPLATE_KPS.copy() for _ in retratos]
        kps_frame = [TEMPLATE_KPS.copy() for _ in frames]
    try:
        emb_g = embed_all(encoder, retratos, kps_retrato, batch)
        emb_f = embed_all(encoder, frames, kps_frame, batch)
        return separation(emb_g, emb_f)
    finally:
        for campo, valor in original.items():
            setattr(encoder, campo, valor)


def cmd_check(args):
    conferir_caminhos(args)
    encoder = build_encoder(args.model, weights=args.weights, gpu=args.gpu)
    # sobrescreve a configuracao declarada, para testar uma hipotese sem
    # editar o wrapper; o resultado so vale para esta execucao
    if args.channel_order:
        encoder.channel_order = args.channel_order
    if args.norm_range:
        encoder.norm_range = args.norm_range
    aligner = FaceAligner(gpu=args.gpu, det_size=args.det_size)
    pares = sample_pairs(args)
    print(f"Amostra: {len(pares)} identidades com retrato e frame")

    retratos, frames, kps_retrato, kps_frame, usados = [], [], [], [], []
    descartados = 0
    for pid, retrato, frame in pares:
        try:
            crop_r, kps_r = aligner.align(read_rgb(retrato))
            if crop_r is None:
                descartados += 1
                continue
            crop_f = resize_crop(read_rgb(frame))
        except Exception as e:
            print(f"  descartado {pid}: {e}")
            descartados += 1
            continue
        if encoder.needs_keypoints:
            kps_f, _ = aligner.keypoints_of_crop(crop_f)
        else:
            kps_f = TEMPLATE_KPS.copy()
        retratos.append(crop_r)
        kps_retrato.append(kps_r)
        frames.append(crop_f)
        kps_frame.append(kps_f)
        usados.append((pid, retrato, frame))

    print(f"Usaveis: {len(retratos)} ({descartados} descartados)")
    if len(retratos) < 10:
        raise SystemExit("amostra pequena demais para medir separacao "
                         "(minimo 10 identidades)")

    declarada = measure_variant(encoder, retratos, kps_retrato, frames,
                                kps_frame, args.batch, {})
    resultados = [("declarada", declarada)]
    for nome, ajustes in check_variants(encoder):
        resultados.append((nome, measure_variant(
            encoder, retratos, kps_retrato, frames, kps_frame, args.batch,
            ajustes)))

    print(f"\nmodelo {encoder.name}, canal {encoder.channel_order}, "
          f"norm {encoder.norm_range}")
    for nome, r in resultados:
        print(f"  {nome:<16} genuino {r['genuino_medio']:.4f}  impostor "
              f"{r['impostor_medio']:.4f}  margem {r['margem']:.4f}  "
              f"auc {r['auc']:.4f}  rank-1 {r['rank1']:.4f}")

    genuinos = declarada["genuinos"]
    faixas = np.array([0.0, 0.1, 0.2, 0.3, 0.4, 1.01])
    contagem = np.histogram(genuinos, bins=faixas)[0]
    print("\ndistribuicao dos genuinos (cos retrato x frame):")
    for i, n in enumerate(contagem):
        print(f"  [{faixas[i]:.1f}, {faixas[i + 1]:.1f})  {n:4d}")

    piores = np.argsort(genuinos)[:args.worst]
    if args.worst:
        print(f"\n{len(piores)} piores pares (conferir na mao se sao a mesma "
              f"pessoa):")
        for i in piores:
            pid, retrato, frame = usados[i]
            print(f"  cos {genuinos[i]:+.4f}  pid {pid}\n"
                  f"      retrato {retrato}\n"
                  f"      frame   {frame}")

    print("\nteste pareado (queda do cosseno genuino ao aplicar a variante):")
    piores_variantes = []
    inconclusivas = []
    degeneradas = []
    for nome, r in resultados[1:]:
        if r["auc"] < 0.9 or r["rank1"] < 0.5:
            degeneradas.append(nome)
            print(f"  {nome:<16} degenerada (auc {r['auc']:.4f}, rank-1 "
                  f"{r['rank1']:.4f}) — ignorada no teste pareado")
            continue

        delta = genuinos - r["genuinos"]
        erro = delta.std(ddof=1) / np.sqrt(len(delta)) if len(delta) > 1 else 0
        z = delta.mean() / erro if erro > 0 else 0.0
        if z > args.z:
            veredito = "declarada melhor"
        elif z < -args.z:
            veredito = "VARIANTE MELHOR"
            piores_variantes.append(nome)
        else:
            veredito = "nao discrimina"
            inconclusivas.append(nome)
        print(f"  {nome:<16} delta {delta.mean():+.4f}  z {z:+6.2f}  "
              f"{veredito}")

    if piores_variantes:
        print(f"\nFALHOU: {piores_variantes} separa(m) melhor que a "
              f"configuracao declarada, com apoio estatistico. Conferir na "
              f"implementacao oficial antes de rodar a extracao inteira.")
        return 1
    if declarada["auc"] < args.min_auc:
        print(f"\nFALHOU: auc {declarada['auc']:.4f} abaixo do minimo "
              f"{args.min_auc}.")
        return 1
    print(f"\nOK: nenhuma variante errada supera a declarada.")
    if inconclusivas:
        print(f"ATENCAO: {inconclusivas} nao produz(em) diferenca mensuravel "
              f"nesta amostra — o teste nao verifica essa dimensao, e dizer "
              f"que ela esta certa seria alegar mais do que foi medido.")
    return 0


def build_parser():
    parser = argparse.ArgumentParser(
        description="Extracao de embeddings dos modelos de avaliacao "
                    "(LVFace-B, AdaFace, KP-RPE)")
    sub = parser.add_subparsers(dest="cmd", required=True)

    def comuns(p):
        p.add_argument("--model", required=True,
                       choices=sorted(available_models(kind="identity")))
        p.add_argument("--weights", default=None,
                       help="pesos do modelo (obrigatorio no adaface)")
        p.add_argument("--gpu", type=int, default=0)
        p.add_argument("--det-size", type=int, default=640)
        p.add_argument("--out-dir", default=str(OUTPUT_DIR))

    def lote(p):
        p.add_argument("--batch", type=int, default=64)
        p.add_argument("--chunk", type=int, default=20000,
                       help="chaves por arquivo .npz de parte")
        p.add_argument("--shard", type=int, default=0)
        p.add_argument("--shards", type=int, default=1)
        p.add_argument("--limit", type=int, default=0)

    g = sub.add_parser("gallery", help="retratos do TSE, um por PID")
    comuns(g)
    lote(g)
    g.add_argument("--gallery-dir", default=GALLERY_DIR)
    g.add_argument("--pid-regex", default=r"^(\d+)")
    g.add_argument("--align", choices=["none", "detect"], default="none")
    g.add_argument("--kps", choices=["detect", "template", "file"], default="detect")
    g.add_argument("--kps-file", default=None)
    g.set_defaults(func=cmd_gallery)

    f = sub.add_parser("frames", help="frames de query listados num arquivo")
    comuns(f)
    lote(f)
    f.add_argument("--list", required=True,
                   help="csv com coluna path, jsonl com campo path, ou txt")
    f.add_argument("--root", required=True,
                   help="raiz a que os caminhos da lista sao relativos")
    f.add_argument("--align", choices=["none", "detect"], default="none",
                   help="none assume recorte alinhado 112x112")
    f.add_argument("--kps", choices=["detect", "template", "file"], default="detect",
                   help="origem dos keypoints do KP-RPE")
    f.add_argument("--kps-file", default=None)
    f.set_defaults(func=cmd_frames)

    m = sub.add_parser("merge", help="junta as partes num unico .npz")
    m.add_argument("--model", required=True,
                   choices=sorted(available_models()))
    m.add_argument("--tag", required=True, choices=["gallery", "frames"])
    m.add_argument("--out-dir", default=str(OUTPUT_DIR))
    m.add_argument("--out", default=None)
    m.set_defaults(func=cmd_merge)

    c = sub.add_parser("check",
                       help="gate de pre-processamento: separacao "
                            "genuino/impostor por ordem de canal")
    comuns(c)
    c.add_argument("--list", required=True)
    c.add_argument("--root", required=True)
    c.add_argument("--gallery-dir", default=GALLERY_DIR)
    c.add_argument("--pid-regex", default=r"^(\d+)")
    c.add_argument("--batch", type=int, default=32)
    c.add_argument("--limit", type=int, default=200)
    c.add_argument("--worst", type=int, default=5,
                   help="quantos piores pares genuinos imprimir")
    c.add_argument("--z", type=float, default=2.0,
                   help="z minimo do teste pareado para chamar de diferenca")
    c.add_argument("--min-auc", type=float, default=0.0,
                   help="piso absoluto de AUC; 0.0 so reporta, o gate real e "
                        "a comparacao com as variantes erradas")
    c.add_argument("--channel-order", choices=["RGB", "BGR"], default=None,
                   help="sobrescreve o canal declarado no wrapper")
    c.add_argument("--norm-range", choices=["[0,1]", "[-1,1]"], default=None,
                   help="sobrescreve a normalizacao declarada no wrapper")
    c.set_defaults(func=cmd_check)

    d = sub.add_parser("identify",
                       help="diagnostico: de quem e o rosto do frame, "
                            "procurando na galeria inteira")
    comuns(d)
    d.add_argument("--list", required=True)
    d.add_argument("--root", required=True)
    d.add_argument("--gallery-dir", default=GALLERY_DIR)
    d.add_argument("--pid-regex", default=r"^(\d+)")
    d.add_argument("--gallery-npy", default="../../embeddings/gallery_r100.npy")
    d.add_argument("--gallery-index",
                   default="../../embeddings/gallery_r100_index.json")
    d.add_argument("--batch", type=int, default=8)
    d.add_argument("--limit", type=int, default=10)
    d.add_argument("--top", type=int, default=3)
    d.set_defaults(func=cmd_identify)

    return parser


def main():
    args = build_parser().parse_args()
    return args.func(args) or 0


if __name__ == "__main__":
    sys.exit(main())