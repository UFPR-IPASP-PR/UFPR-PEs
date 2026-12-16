import argparse
import csv
import json
import os
import sys
import unicodedata
from pathlib import Path

import numpy as np

from base import OUTPUT_DIR, load_embeddings

FAIXAS = ("easy", "medium", "hard")
FPIR_ALVOS = np.logspace(-5, 0, 26)
RANKS_K = (1, 3, 5, 10, 20)

INSTRUMENTO = "arcface"
MODELOS_AVALIADOS = ("adaface", "lvface", "kprpe")


def pid_do_frame(chave):
    return chave.split("/", 1)[0]


def carregar_demografia(path, pid_col, raca_col, sep):
    mapa = {}
    with open(path, newline="", encoding="utf-8", errors="replace") as fh:
        leitor = csv.DictReader(fh, delimiter=sep)
        campos = leitor.fieldnames or []
        if pid_col not in campos or raca_col not in campos:
            raise SystemExit(
                f"{path} nao tem as colunas {pid_col!r} e {raca_col!r}; "
                f"disponiveis: {campos}")
        for registro in leitor:
            pid = (registro.get(pid_col) or "").strip()
            raca = unicodedata.normalize("NFC", registro.get(raca_col) or "").strip().upper()
            # raca = (registro.get(raca_col) or "").strip().upper()
            if pid and pid not in mapa:
                mapa[pid] = raca or "SEM ROTULO"
    return mapa


def emparelhar(frame_keys, gallery_keys):
    linha = {}
    duplicados = 0
    for i, pid in enumerate(gallery_keys):
        if pid in linha:
            duplicados += 1
            continue
        linha[pid] = i
    if duplicados:
        raise SystemExit(
            f"a galeria tem {duplicados} PIDs repetidos. O mascaramento do "
            f"open-set assume uma linha por identidade; com varios retratos "
            f"por PID ele precisa ser feito por PID, nao por indice")
    manter, propria = [], []
    for i, chave in enumerate(frame_keys):
        j = linha.get(pid_do_frame(chave))
        if j is not None:
            manter.append(i)
            propria.append(j)
    return np.array(manter, np.int64), np.array(propria, np.int64)


def varrer(frames_emb, gallery_emb, propria, chunk):
    n = len(frames_emb)
    s_own = np.empty(n, np.float32)
    rank = np.empty(n, np.int32)
    s_alheio = np.empty(n, np.float32)
    for i in range(0, n, chunk):
        bloco_emb = frames_emb[i:i + chunk]
        sims = bloco_emb @ gallery_emb.T
        linhas = np.arange(len(bloco_emb))
        alvo = propria[i:i + chunk]
        s = sims[linhas, alvo]
        s_own[i:i + chunk] = s
        rank[i:i + chunk] = 1 + (sims > s[:, None]).sum(1)
        sims[linhas, alvo] = -2.0
        s_alheio[i:i + chunk] = sims.max(1)
    return s_own, rank, s_alheio


def amostrar_impostores(frames_emb, gallery_emb, propria, k, seed, chunk):
    rng = np.random.default_rng(seed)
    n_g = len(gallery_emb)
    escolha = rng.integers(0, n_g, size=(len(frames_emb), k))
    colisao = escolha == propria[:, None]
    while colisao.any():
        escolha[colisao] = rng.integers(0, n_g, size=int(colisao.sum()))
        colisao = escolha == propria[:, None]
    saida = np.empty(escolha.shape, np.float32)
    for i in range(0, len(frames_emb), chunk):
        bloco_emb = frames_emb[i:i + chunk]
        saida[i:i + chunk] = np.einsum("ij,ikj->ik", bloco_emb,
                                       gallery_emb[escolha[i:i + chunk]])
    return saida


def nearest_impostors(frames_emb, gallery_emb, own_idx, k, chunk):
    out = np.empty((len(frames_emb), k), np.float32)
    for i in range(0, len(frames_emb), chunk):
        sims = frames_emb[i:i + chunk] @ gallery_emb.T
        sims[np.arange(len(sims)), own_idx[i:i + chunk]] = -np.inf
        out[i:i + chunk] = np.partition(sims, -k, axis=1)[:, -k:]
    return out


def load_keys(path):
    with open(path) as fh:
        return {line.strip() for line in fh if line.strip()}


def atomic_write_text(path, text):
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text)
    os.replace(tmp, path)


def auc_eer(genuinos, impostores):
    n_g, n_i = len(genuinos), len(impostores)
    if n_g < 2 or n_i < 2:
        return float("nan"), float("nan")
    todos = np.concatenate([genuinos, impostores]).astype(np.float64)
    ordem = np.argsort(todos, kind="mergesort")
    postos = np.empty(len(todos), np.float64)
    postos[ordem] = np.arange(1, len(todos) + 1)
    auc = (postos[:n_g].sum() - n_g * (n_g + 1) / 2) / (n_g * n_i)
    g = np.sort(genuinos)
    im = np.sort(impostores)
    limiares = np.linspace(todos.min(), todos.max(), 4001)
    fnmr = np.searchsorted(g, limiares, "left") / n_g
    fmr = 1.0 - np.searchsorted(im, limiares, "right") / n_i
    i = int(np.argmin(np.abs(fnmr - fmr)))
    return float(auc), float((fnmr[i] + fmr[i]) / 2)


def curva_det(rank, s_own, s_alheio):
    n = len(s_alheio)
    if n == 0:
        return [], float("nan")
    minimo = 1.0 / n
    pontos = []
    for alvo in FPIR_ALVOS:
        if alvo < minimo:
            continue
        limiar = float(np.quantile(s_alheio, 1.0 - alvo))
        fnir = float(np.mean((rank != 1) | (s_own < limiar)))
        pontos.append({"fpir": float(alvo), "limiar": limiar, "fnir": fnir})
    return pontos, float(minimo)


def ic_rank1(pids, rank, n_boot, seed):
    if n_boot <= 0:
        return None
    _, inverso = np.unique(pids, return_inverse=True)
    acertos = np.bincount(inverso, weights=(rank == 1).astype(np.float64))
    totais = np.bincount(inverso).astype(np.float64)
    if len(totais) < 2:
        return None
    rng = np.random.default_rng(seed)
    escolha = rng.integers(0, len(totais), size=(n_boot, len(totais)))
    amostras = acertos[escolha].sum(1) / totais[escolha].sum(1)
    return [float(np.percentile(amostras, 2.5)),
            float(np.percentile(amostras, 97.5))]


def bloco(sel, s_own, rank, s_alheio, imp, pids, n_boot, seed):
    if not sel.any():
        return None
    r = rank[sel]
    cmc = {f"rank_{k}": float(np.mean(r <= k)) for k in RANKS_K}
    auc, eer = auc_eer(s_own[sel], imp[sel].ravel())
    det, fpir_min = curva_det(r, s_own[sel], s_alheio[sel])
    return {
        "n_frames": int(sel.sum()),
        "n_identidades": int(len(np.unique(pids[sel]))),
        "auc": auc,
        "eer": eer,
        "cmc": cmc,
        "rank_1_ic95": ic_rank1(pids[sel], r, n_boot, seed),
        "det": det,
        "fpir_minimo_resolvivel": fpir_min,
    }


def carregar_par(gallery, frames):
    g_keys, g_emb, g_stamp = load_embeddings(gallery)
    f_keys, f_emb, f_stamp = load_embeddings(frames)
    if g_stamp.get("model") != f_stamp.get("model"):
        raise SystemExit(
            f"galeria e frames sao de modelos diferentes "
            f"({g_stamp.get('model')} x {f_stamp.get('model')}): o cosseno "
            f"entre esses espacos e ruido")
    manter, propria = emparelhar(f_keys, g_keys)
    if not len(manter):
        raise SystemExit("nenhum frame casou com um PID da galeria")
    return g_keys, g_emb, g_stamp, f_keys, f_emb, f_stamp, manter, propria


def gravar_estratos(destino, keys, estrato, valores, stamp):
    destino = Path(destino)
    destino.parent.mkdir(parents=True, exist_ok=True)
    tmp = destino.with_name(destino.name + ".tmp")
    with open(tmp, "wb") as fh:
        np.savez(fh,
                 keys=np.array(keys, dtype=np.str_),
                 estrato=np.array(estrato, dtype=np.str_),
                 valor=np.asarray(valores, dtype=np.float32),
                 stamp=np.array(json.dumps(stamp, ensure_ascii=False),
                                dtype=np.str_))
    os.replace(tmp, destino)
    for nome in FAIXAS:
        n = int((estrato == nome).sum())
        print(f"  {nome:<7} {n:>8} ({100 * n / len(estrato):.2f}%)")
    print(f"\nestratos gravados em {destino}")
    print(json.dumps(stamp, ensure_ascii=False, indent=2))


def cmd_strata(args):
    _, g_emb, g_stamp, f_keys, _, _, manter, propria = carregar_par(
        args.gallery, args.frames)
    _, f_emb, _ = load_embeddings(args.frames)
    cs = np.einsum("ij,ij->i", f_emb[manter], g_emb[propria]).astype(np.float32)
    estrato = np.where(cs >= args.easy, "easy",
                       np.where(cs <= args.hard, "hard", "medium"))
    stamp = {
        "eixo": "similaridade",
        "baseline": g_stamp.get("model"),
        "weights": g_stamp.get("weights"),
        "easy": args.easy,
        "hard": args.hard,
        "n": int(len(manter)),
    }
    gravar_estratos(args.out, [f_keys[i] for i in manter], estrato, cs, stamp)
    print(f"\nATENCAO: {stamp['baseline']} entra aqui so como instrumento de "
          f"particao. Nao reporte metricas dele sobre estes estratos.")
    return 0


def cmd_strata_fiqa(args):
    keys, scores, stamp_f = load_embeddings(args.scores)
    q = np.asarray(scores, dtype=np.float32).ravel()
    if len(q) != len(keys):
        raise SystemExit(
            f"{args.scores} tem {len(q)} valores para {len(keys)} chaves; "
            f"o arquivo de FIQA deve ter um escalar por frame")

    if args.match_strata:
        with np.load(args.match_strata, allow_pickle=False) as data:
            ref = np.array([str(v) for v in data["estrato"]])
        p_hard = float((ref == "hard").mean())
        p_easy = float((ref == "easy").mean())
        corte_hard = float(np.quantile(q, p_hard))
        corte_easy = float(np.quantile(q, 1.0 - p_easy))
        print(f"quantis herdados de {args.match_strata}: "
              f"hard {100 * p_hard:.2f}%, easy {100 * p_easy:.2f}% "
              f"-> cortes hard<={corte_hard:.4f}, easy>={corte_easy:.4f}")
    else:
        corte_hard, corte_easy = args.hard, args.easy

    estrato = np.where(q >= corte_easy, "easy",
                       np.where(q <= corte_hard, "hard", "medium"))
    stamp = {
        "eixo": "qualidade",
        "baseline": "clibfiqa",
        "weights": stamp_f.get("weights"),
        "easy": corte_easy,
        "hard": corte_hard,
        "proporcoes_herdadas_de": args.match_strata,
        "n": int(len(q)),
    }
    gravar_estratos(args.out, keys, estrato, q, stamp)
    return 0


def cmd_report(args):
    _, g_emb, g_stamp, f_keys, f_emb, _, manter, propria = carregar_par(
        args.gallery, args.frames)
    modelo = g_stamp.get("model")

    if modelo == INSTRUMENTO and not args.allow_instrument:
        raise SystemExit(
            f"{modelo} foi usado na busca em galeria durante a construcao do "
            f"dataset e define os estratos de dificuldade: reportar metricas "
            f"dele sobre este conjunto e circular. Use-o so em 'strata'. Para "
            f"forcar (diagnostico), passe --allow-instrument")

    keys_missing = 0
    if args.keys_file:
        subset = load_keys(args.keys_file)
        keep = np.array([f_keys[i] in subset for i in manter], bool)
        keys_missing = len(subset) - int(keep.sum())
        manter, propria = manter[keep], propria[keep]
        print(f"keys-file: {int(keep.sum())} frames kept, "
              f"{keys_missing} keys not found among the embedded frames")
        if not len(manter):
            raise SystemExit(f"no frame of {args.keys_file} was found")

    with np.load(args.strata, allow_pickle=False) as data:
        s_keys = [str(k) for k in data["keys"]]
        s_val = [str(v) for v in data["estrato"]]
        s_stamp = json.loads(str(data["stamp"]))
    mapa_estrato = dict(zip(s_keys, s_val))

    chaves = [f_keys[i] for i in manter]
    faltando = [c for c in chaves if c not in mapa_estrato]
    if faltando:
        raise SystemExit(
            f"{len(faltando)} frames sem estrato definido (ex.: "
            f"{faltando[0]}). Gere os estratos sobre a mesma lista de frames "
            f"antes de reportar, ou este modelo esta sendo avaliado num "
            f"subconjunto diferente dos demais")
    estrato = np.array([mapa_estrato[c] for c in chaves])
    pids = np.array([pid_do_frame(c) for c in chaves])

    emb = f_emb[manter]
    s_own, rank, s_alheio = varrer(emb, g_emb, propria, args.chunk)
    if args.impostor_protocol == "nearest":
        imp = nearest_impostors(emb, g_emb, propria, args.impostores,
                                args.chunk)
    else:
        imp = amostrar_impostores(emb, g_emb, propria, args.impostores,
                                  args.seed, args.chunk)

    demografia = carregar_demografia(args.demographics, args.pid_col,
                                     args.raca_col, args.sep)
    raca = np.array([demografia.get(p, "SEM ROTULO") for p in pids])
    sem_rotulo = int(np.isin(raca, ["SEM ROTULO", "NÃO INFORMADO", "NÃO DIVULGÁVEL"]).sum())
    if sem_rotulo:
        print(f"aviso: {sem_rotulo} frames sem raca/cor utilizavel")

    relatorio = {
        "modelo": modelo,
        "weights": g_stamp.get("weights"),
        "estratos_de": s_stamp,
        "n_galeria": int(len(g_emb)),
        "n_frames": int(len(chaves)),
        "n_identidades": int(len(np.unique(pids))),
        "impostores_por_frame": args.impostores,
        "impostor_protocol": args.impostor_protocol,
        "keys_file": args.keys_file,
        "keys_file_missing": keys_missing,
        "geral": bloco(np.ones(len(chaves), bool), s_own, rank, s_alheio,
                       imp, pids, args.boot, args.seed),
        "por_estrato": {},
    }
    for nome in FAIXAS:
        sel = estrato == nome
        entrada = {"total": bloco(sel, s_own, rank, s_alheio, imp, pids, args.boot, args.seed), "grupos": {}}
        EXCLUIR = {"SEM ROTULO", "NÃO INFORMADO", "NÃO DIVULGÁVEL"}
        for grupo in sorted(set(raca) - EXCLUIR):
            sub = sel & (raca == grupo)
            r = bloco(sub, s_own, rank, s_alheio, imp, pids, args.boot,
                      args.seed)
            if r is not None:
                entrada["grupos"][grupo] = r
        relatorio["por_estrato"][nome] = entrada

    eixo = s_stamp.get("eixo", "eixo")
    destino = Path(args.out or (OUTPUT_DIR / f"report_{eixo}_{modelo}.json"))
    destino.parent.mkdir(parents=True, exist_ok=True)
    atomic_write_text(destino, json.dumps(relatorio, ensure_ascii=False, indent=2))

    print(f"\n{modelo} ({g_stamp.get('weights')}) | estratos por {eixo}")
    print(f"{'estrato':<8} {'n':>9} {'auc':>8} {'eer':>8} {'rank-1':>8} "
          f"{'rank-5':>8}")
    for nome in FAIXAS:
        r = relatorio["por_estrato"][nome]["total"]
        if r is None:
            continue
        print(f"{nome:<8} {r['n_frames']:>9} {r['auc']:>8.4f} "
              f"{r['eer']:>8.4f} {r['cmc']['rank_1']:>8.4f} "
              f"{r['cmc']['rank_5']:>8.4f}")
    g = relatorio["geral"]
    print(f"{'geral':<8} {g['n_frames']:>9} {g['auc']:>8.4f} "
          f"{g['eer']:>8.4f} {g['cmc']['rank_1']:>8.4f} "
          f"{g['cmc']['rank_5']:>8.4f}")
    print(f"\n{destino}")
    return 0


def cmd_compare(args):
    relatorios = [json.loads(Path(p).read_text()) for p in args.reports]

    circulares = sorted({r["modelo"] for r in relatorios
                         if r["modelo"] == INSTRUMENTO})
    if circulares:
        raise SystemExit(
            f"{circulares} construiu o dataset e definiu os estratos; nao "
            f"pode entrar na tabela comparativa")

    base = relatorios[0]["estratos_de"]
    for r in relatorios[1:]:
        if r["estratos_de"] != base:
            raise SystemExit(
                f"{r['modelo']} foi avaliado sobre estratos diferentes; a "
                f"comparacao entre modelos so vale sobre a mesma particao")

    eixo = base.get("eixo", "eixo")
    print(f"Estratos por {eixo} "
          f"(baseline {base.get('baseline')}, easy>={base.get('easy')}, "
          f"hard<={base.get('hard')})\n")

    print("| modelo | estrato | n | AUC | EER | rank-1 | rank-5 |")
    print("|---|---|---|---|---|---|---|")
    for r in relatorios:
        for nome in FAIXAS:
            b = r["por_estrato"][nome]["total"]
            if b is None:
                continue
            print(f"| {r['modelo']} | {nome} | {b['n_frames']} | "
                  f"{b['auc']:.4f} | {b['eer']:.4f} | "
                  f"{b['cmc']['rank_1']:.4f} | {b['cmc']['rank_5']:.4f} |")

    for nome in FAIXAS:
        grupos = sorted(relatorios[0]["por_estrato"][nome]["grupos"])
        if not grupos:
            continue
        print(f"\n\nrank-1 por raca/cor, estrato {nome}\n")
        print("| modelo | " + " | ".join(grupos) + " |")
        print("|---" * (len(grupos) + 1) + "|")
        for r in relatorios:
            celulas = []
            for grupo in grupos:
                g = r["por_estrato"][nome]["grupos"].get(grupo)
                celulas.append(f"{g['cmc']['rank_1']:.4f}" if g else "—")
            print(f"| {r['modelo']} | " + " | ".join(celulas) + " |")

    print(f"\n\nFPIR minimo resolvivel por grupo, estrato hard "
          f"(abaixo disso a curva DET e artefato)\n")
    hard = relatorios[0]["por_estrato"]["hard"]["grupos"]
    print("| grupo | identidades | FPIR minimo |")
    print("|---|---|---|")
    for grupo in sorted(hard):
        g = hard[grupo]
        print(f"| {grupo} | {g['n_identidades']} | "
              f"{g['fpir_minimo_resolvivel']:.2e} |")
    return 0


def build_parser():
    parser = argparse.ArgumentParser(
        description="Avaliacao de vies sobre embeddings ja extraidos")
    sub = parser.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("strata",
                       help="congela os estratos pela similaridade do modelo "
                            "de construcao (instrumento)")
    s.add_argument("--gallery", required=True)
    s.add_argument("--frames", required=True)
    s.add_argument("--easy", type=float, default=0.60)
    s.add_argument("--hard", type=float, default=0.30)
    s.add_argument("--out", default=str(OUTPUT_DIR / "estratos_cs.npz"))
    s.set_defaults(func=cmd_strata)

    q = sub.add_parser("strata-fiqa",
                       help="estratos pelo eixo de qualidade (CLIB-FIQA)")
    q.add_argument("--scores", required=True)
    q.add_argument("--match-strata", default=None,
                   help="herda as proporcoes de um estratos_cs.npz")
    q.add_argument("--easy", type=float, default=0.70)
    q.add_argument("--hard", type=float, default=0.40)
    q.add_argument("--out", default=str(OUTPUT_DIR / "estratos_fiqa.npz"))
    q.set_defaults(func=cmd_strata_fiqa)

    r = sub.add_parser("report", help="metricas de um modelo")
    r.add_argument("--gallery", required=True)
    r.add_argument("--frames", required=True)
    r.add_argument("--strata", default=str(OUTPUT_DIR / "estratos_cs.npz"))
    r.add_argument("--demographics", required=True)
    r.add_argument("--pid-col", default="PID")
    r.add_argument("--raca-col", default="DS_COR_RACA")
    r.add_argument("--sep", default=";")
    r.add_argument("--impostores", type=int, default=20)
    r.add_argument("--impostor-protocol", choices=["random", "nearest"],
                   default="random")
    r.add_argument("--keys-file", default=None)
    r.add_argument("--boot", type=int, default=1000)
    r.add_argument("--seed", type=int, default=0)
    r.add_argument("--chunk", type=int, default=2048)
    r.add_argument("--allow-instrument", action="store_true",
                   help="permite reportar o modelo de construcao "
                        "(diagnostico, resultado circular)")
    r.add_argument("--out", default=None)
    r.set_defaults(func=cmd_report)

    c = sub.add_parser("compare", help="tabela a partir dos jsons de report")
    c.add_argument("reports", nargs="+")
    c.set_defaults(func=cmd_compare)

    return parser


def main():
    args = build_parser().parse_args()
    return args.func(args) or 0


if __name__ == "__main__":
    sys.exit(main())