"""048: metadados complementares do v2 (para o release e para analises de robustez).

  0  metadados dos videos com frame selected via YouTube Data API (videos.list, part=snippet,contentDetails;
     1 unidade de cota por 50 videos): data de publicacao, duracao, definicao (hd/sd), canal, titulo, categoria.
     A busca da rodada 1 nao guardou a data de publicacao.
  1  intervalo retrato -> video (anos) e idade no video
  2  tipo de video por regras de canal/titulo/duracao/proporcao: shorts, sessao_legislativa, tv_imprensa,
     canal_proprio, outros
  3  resolucao do video (1 frame por par, so o cabecalho do jpg) e duracao
  4  frames consecutivos quase duplicados e segmentos (cosseno AdaFace e IoU da bbox entre frames vizinhos da
     mesma janela); sensibilidade do rank-1 e da diferenca Branca-Parda a deduplicacao
  5  distrator mais parecido de cada identidade da galeria (retrato x retrato, AdaFace e KP-RPE), cruzado com as
     duplicatas do catalogo (mesmo titulo ou nome+nascimento)
  Para 1-3: rank-1 por faixa e por grupo (AdaFace e KP-RPE, acertos do 040).

Le so (exceto a chamada a API); escreve na pasta --out (nova).
"""
import argparse
import json
import os
import re
import sys
import time
import unicodedata
from collections import Counter

import numpy as np
import pandas as pd

sys.path.insert(0, "/home/adsouza/pipelineV2/model-benchmark")
sys.path.insert(0, "/home/adsouza/pipelineV2/construction")
from base import load_embeddings  # noqa: E402

AV = "/nobackup3/face_rec_pep/UFPR_PEs/aval_v2_completa"
OUT40 = f"{AV}/output"
V3 = "/nobackup3/face_rec_pep/UFPR_PEs/dataset_v3"
CK = "/home/adsouza/pipelineV2/checkpoints"
DEMO = "/home/adsouza/pipelineV2/construction/politicos_PID_final_with2020.csv"
KEYS = "/home/adsouza/pipelineV2/infra/api_keys.txt"
MODELOS = ["adaface", "kprpe"]
GRUPOS = ["BRANCA", "PARDA", "PRETA"]
F_RE = re.compile(r"_f_(\d+)")


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def sem_acento(s):
    return "".join(c for c in unicodedata.normalize("NFD", str(s).lower()) if unicodedata.category(c) != "Mn")


def iso_dur(s):
    if not isinstance(s, str):
        return np.nan
    m = re.fullmatch(r"P(?:(\d+)D)?T?(?:(\d+)H)?(?:(\d+)M)?(?:(\d+)S)?", s or "")
    if not m:
        return np.nan
    d, h, mi, se = (int(x) if x else 0 for x in m.groups())
    return d * 86400 + h * 3600 + mi * 60 + se


def buscar_api(vids, out):
    from search_videos_v2 import QuotaManager, yt_call
    qm = QuotaManager(KEYS, state_file=f"{out}/quota_state_048.json")
    cache = f"{out}/videos_api.jsonl"
    feitos = set()
    if os.path.exists(cache):
        feitos = {json.loads(l)["id"] for l in open(cache) if l.strip()}
    falta = [v for v in vids if v not in feitos]
    log(f"API: {len(vids)} videos, {len(falta)} a buscar ({(len(falta) + 49) // 50} chamadas)")
    with open(cache, "a") as fh:
        for i in range(0, len(falta), 50):
            lote = falta[i:i + 50]
            data = yt_call(qm, "videos", {"part": "snippet,contentDetails", "id": ",".join(lote), "maxResults": 50})
            achou = set()
            for it in data.get("items", []):
                sn, cd = it.get("snippet") or {}, it.get("contentDetails") or {}
                achou.add(it["id"])
                fh.write(json.dumps({"id": it["id"], "published": sn.get("publishedAt"), "channel": sn.get("channelTitle"),
                                     "title": sn.get("title"), "category": sn.get("categoryId"),
                                     "live": sn.get("liveBroadcastContent"), "duration": cd.get("duration"),
                                     "definition": cd.get("definition")}, ensure_ascii=False) + "\n")
            for v in set(lote) - achou:
                fh.write(json.dumps({"id": v, "indisponivel": True}) + "\n")
            if (i // 50) % 200 == 0:
                fh.flush()
                log(f"  {i + len(lote)}/{len(falta)}")
    return pd.DataFrame([json.loads(l) for l in open(cache) if l.strip()]).drop_duplicates("id").set_index("id")


def busca_local():
    meta = {}
    for f in ("checkpoint_fase1_busca.json", "checkpoint_fase1_busca_r2.json"):
        for v in json.load(open(f"{CK}/{f}")).values():
            for t in v.get("top", []):
                meta.setdefault(t["video_id"], {}).update({k: t.get(k) for k in ("published", "channel", "title",
                                                                                 "duration") if t.get(k)})
    return pd.DataFrame.from_dict(meta, orient="index")


def tipo_video(row, nome_tokens):
    canal, titulo = sem_acento(row.get("channel") or ""), sem_acento(row.get("title") or "")
    txt = canal + " " + titulo
    dur = row.get("dur_s")
    if "#short" in txt or (pd.notna(dur) and dur <= 60) or row.get("vertical"):
        return "shorts_vertical"
    if re.search(r"camara|assembleia|legislativ|sessao|sessoes|plenari|audiencia publica|senado|tv cam|vereador", txt):
        return "sessao_legislativa"
    if re.search(r"\btv\b|jornal|entrevista|debate|band|globo|record|sbt|cnn|radio|podcast|noticia|g1\b|portal", txt):
        return "tv_imprensa"
    if nome_tokens and any(t in canal for t in nome_tokens):
        return "canal_proprio"
    return "outros"


def r1_tab(d, fator, hits, nome):
    rows = []
    for val, sub in d.groupby(fator, observed=True):
        for g in ["todos"] + GRUPOS:
            s = sub if g == "todos" else sub[sub.raca == g]
            if len(s) == 0:
                continue
            r = {"fator": nome, "valor": str(val), "grupo": g, "frames": len(s), "pids": s.PID.nunique()}
            for m in MODELOS:
                h = hits[m][s.index.to_numpy()]
                r[f"r1_{m}"] = float(h.mean())
                r[f"r1pid_{m}"] = float(pd.Series(h).groupby(s.PID.to_numpy()).mean().mean())
            rows.append(r)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--sem-api", action="store_true")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)  # a tentativa seguinte do .sh pode trazer o cache da API
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 30)
    pd.set_option("display.max_rows", 300)

    q = pd.read_parquet(f"{AV}/data/queries.parquet",
                        columns=["key", "PID", "VIDEO_ID", "FRAME", "janela", "x1", "y1", "x2", "y2", "DS_COR_RACA",
                                 "ANO_ELEICAO", "DT_NASCIMENTO"])
    q["PID"] = q.PID.astype(str)
    q["raca"] = q.DS_COR_RACA.astype(str).str.strip().str.upper()
    q = q.reset_index(drop=True)
    cs = np.load(f"{OUT40}/estratos_cs.npz")
    q["cs"] = pd.Series(cs["estrato"].astype(str), index=cs["keys"].astype(str)).reindex(q.key).to_numpy()
    hits = {}
    for m in MODELOS:
        pf = np.load(f"{OUT40}/cs/perframe_{m}.npz")
        hits[m] = pd.Series(pf["hit"], index=pf["keys"].astype(str)).reindex(q.key).to_numpy().astype(bool)
    log(f"frames {len(q)} | PIDs {q.PID.nunique()} | videos {q.VIDEO_ID.nunique()} | pares {q.groupby(['PID', 'VIDEO_ID']).ngroups}")
    demo = pd.read_csv(DEMO, sep=";", dtype=str).drop_duplicates("PID").set_index("PID")

    # ---------- 0. metadados dos videos
    vids = sorted(q.VIDEO_ID.unique())
    loc = busca_local()
    if a.sem_api:
        api = pd.DataFrame(index=pd.Index([], name="id"))
    else:
        api = buscar_api(vids, a.out)
    vm = pd.DataFrame(index=pd.Index(vids, name="VIDEO_ID"))
    for c in ("published", "channel", "title"):
        vm[c] = api[c].reindex(vids) if c in api else np.nan
        vm[c] = vm[c].fillna(loc[c].reindex(vids) if c in loc else np.nan)
    vm["dur_s"] = api["duration"].reindex(vids).map(iso_dur) if "duration" in api else np.nan
    vm["dur_s"] = vm["dur_s"].fillna(loc["duration"].reindex(vids) if "duration" in loc else np.nan)
    vm["definition"] = api["definition"].reindex(vids) if "definition" in api else np.nan
    vm["category"] = api["category"].reindex(vids) if "category" in api else np.nan
    vm["indisponivel"] = api["indisponivel"].reindex(vids).fillna(False) if "indisponivel" in api else np.nan
    log(f"videos com data de publicacao: {vm.published.notna().sum()}/{len(vm)} | indisponiveis na API: "
        f"{int(vm.indisponivel.fillna(False).sum()) if 'indisponivel' in vm else 'n/a'}")

    # ---------- 3. resolucao: 1 frame por par (cabecalho do jpg)
    from PIL import Image
    um = q.drop_duplicates(["PID", "VIDEO_ID"])[["PID", "VIDEO_ID", "FRAME"]]
    res, falhas = {}, 0
    for i, (p, v, f) in enumerate(zip(um.PID, um.VIDEO_ID, um.FRAME)):
        try:
            with Image.open(f"{V3}/frames/{p}/{v}/selected/{f}") as im:
                res[v] = im.size
        except OSError:
            falhas += 1
            if falhas > 500 and falhas > i / 2:
                raise SystemExit("ABORTADO: falhas demais lendo frames; disco?")
        if i % 20000 == 0:
            log(f"  resolucao {i}/{len(um)}")
    vm["width"] = [res.get(v, (np.nan, np.nan))[0] for v in vm.index]
    vm["height"] = [res.get(v, (np.nan, np.nan))[1] for v in vm.index]
    vm["vertical"] = vm.height > vm.width
    log(f"resolucao lida em {len(res)} videos ({falhas} falhas)")

    # ---------- 2. tipo de video (com o nome de urna do PID para canal proprio)
    pid_v = q.drop_duplicates(["PID", "VIDEO_ID"])[["PID", "VIDEO_ID"]]
    tipos = {}
    for p, v in zip(pid_v.PID, pid_v.VIDEO_ID):
        nm = sem_acento(demo.NM_URNA_CANDIDATO.get(p, "") or "")
        tok = [t for t in re.split(r"\W+", nm) if len(t) >= 4 and t not in {"vereador", "vereadora", "prefeito",
                                                                              "prefeita", "doutor", "doutora", "professor", "professora", "pastor", "irmao", "irma"}]
        tipos[(p, v)] = tipo_video(vm.loc[v].to_dict(), tok)
    q["tipo_video"] = [tipos[(p, v)] for p, v in zip(q.PID, q.VIDEO_ID)]

    # ---------- 1. intervalo retrato -> video e idade
    pub = pd.to_datetime(vm.published, utc=True, errors="coerce").dt.tz_localize(None).reindex(q.VIDEO_ID).to_numpy()
    retrato = pd.to_datetime(q.ANO_ELEICAO.astype(str) + "-08-15", errors="coerce").to_numpy()
    nasc = pd.to_datetime(q.DT_NASCIMENTO, format="%d/%m/%Y", errors="coerce").to_numpy()
    q["anos_retrato_video"] = (pub - retrato) / np.timedelta64(1, "D") / 365.25
    q["idade_no_video"] = (pub - nasc) / np.timedelta64(1, "D") / 365.25
    q["faixa_intervalo"] = pd.cut(q.anos_retrato_video, [-99, -2, -1, 0, 1, 2, 4, 99],
                                  labels=["<-2", "-2..-1", "-1..0", "0..1", "1..2", "2..4", ">4"])
    q["faixa_idade_video"] = pd.cut(q.idade_no_video, [0, 30, 40, 50, 60, 70, 200], right=False,
                                    labels=["<30", "30-39", "40-49", "50-59", "60-69", "70+"])
    q["altura_video"] = vm.height.reindex(q.VIDEO_ID).to_numpy()
    q["faixa_resolucao"] = pd.cut(q.altura_video, [0, 400, 600, 900, 99999], labels=["<=360", "480", "720", ">=1080"])
    q["faixa_duracao"] = pd.cut(vm.dur_s.reindex(q.VIDEO_ID).to_numpy(), [0, 60, 300, 1200, 3600, 1e9],
                                labels=["<=1min", "1-5min", "5-20min", "20-60min", ">1h"])
    log(f"frames com intervalo conhecido: {q.anos_retrato_video.notna().mean():.4f}")

    # ---------- 4. quase duplicados e segmentos
    k, e, _ = load_embeddings(f"{OUT40}/adaface_frames.npz")
    idx = pd.Series(np.arange(len(k)), index=k).reindex(q.key).to_numpy()
    q["f_idx"] = q.FRAME.str.extract(F_RE)[0].astype(float)
    o = q.sort_values(["PID", "VIDEO_ID", "janela", "f_idx"]).index.to_numpy()
    prev, cur = o[:-1], o[1:]
    mesmo = ((q.PID.to_numpy()[prev] == q.PID.to_numpy()[cur]) & (q.VIDEO_ID.to_numpy()[prev] == q.VIDEO_ID.to_numpy()[cur])
             & (q.janela.to_numpy()[prev] == q.janela.to_numpy()[cur])
             & (q.f_idx.to_numpy()[cur] - q.f_idx.to_numpy()[prev] == 1))
    cosv = np.full(len(cur), np.nan, np.float32)
    for i in range(0, len(cur), 500000):
        s = slice(i, i + 500000)
        cosv[s] = (e[idx[prev[s]]] * e[idx[cur[s]]]).sum(1)
    del e
    b = q[["x1", "y1", "x2", "y2"]].to_numpy(np.float64)
    bp, bc = b[prev], b[cur]
    iw = np.clip(np.minimum(bp[:, 2], bc[:, 2]) - np.maximum(bp[:, 0], bc[:, 0]), 0, None)
    ih = np.clip(np.minimum(bp[:, 3], bc[:, 3]) - np.maximum(bp[:, 1], bc[:, 1]), 0, None)
    inter = iw * ih
    area = lambda x: (x[:, 2] - x[:, 0]) * (x[:, 3] - x[:, 1])  # noqa: E731
    iou = inter / np.maximum(area(bp) + area(bc) - inter, 1e-9)
    cosv[~mesmo] = np.nan
    iou[~mesmo] = np.nan
    print("\n=== 4. frames consecutivos (mesma janela, 0,5 s): cosseno AdaFace e IoU da bbox")
    print(f"pares consecutivos: {mesmo.sum()} de {len(cur)}")
    print("cosseno quantis p5/25/50/75/95:", np.round(np.nanquantile(cosv, [.05, .25, .5, .75, .95]), 4))
    print("IoU     quantis p5/25/50/75/95:", np.round(np.nanquantile(iou, [.05, .25, .5, .75, .95]), 4))
    dup = mesmo & (cosv >= 0.95) & (iou >= 0.8)
    corte = ~mesmo | (cosv < 0.5) | (iou < 0.3)
    q["cos_prev"] = np.nan
    q["iou_prev"] = np.nan
    q["quase_dup_prev"] = False
    q.loc[cur, "cos_prev"] = cosv
    q.loc[cur, "iou_prev"] = iou
    q.loc[cur, "quase_dup_prev"] = dup
    seg = np.zeros(len(q), np.int64)
    seg[o[0]] = 0
    seg[cur] = np.cumsum(corte)
    q["segmento"] = seg
    q["grupo_dup"] = 0
    q.loc[o[0], "grupo_dup"] = 0
    q.loc[cur, "grupo_dup"] = np.cumsum(~dup)
    rep = ~q.duplicated("grupo_dup")
    print(f"quase duplicados do anterior (cos>=0,95 e IoU>=0,8): {int(dup.sum())} ({dup.sum() / len(q):.4f}) | "
          f"frames apos deduplicar: {int(rep.sum())} | segmentos: {q.segmento.nunique()} "
          f"(mediana {q.groupby('segmento').size().median():.0f} frames)")
    rows = []
    for nome, sel in (("todos", np.ones(len(q), bool)), ("dedup", rep.to_numpy())):
        for e_ in ("all", "medium", "hard"):
            s = sel if e_ == "all" else sel & (q.cs.to_numpy() == e_)
            r = {"conjunto": nome, "estrato": e_, "frames": int(s.sum())}
            for m in MODELOS:
                h = hits[m]
                for g in ("BRANCA", "PARDA"):
                    gg = s & (q.raca.to_numpy() == g)
                    r[f"{m}_{g}_frame"] = float(h[gg].mean())
                    r[f"{m}_{g}_pid"] = float(pd.Series(h[gg]).groupby(q.PID.to_numpy()[gg]).mean().mean())
                r[f"{m}_dif_frame"] = r[f"{m}_BRANCA_frame"] - r[f"{m}_PARDA_frame"]
                r[f"{m}_dif_pid"] = r[f"{m}_BRANCA_pid"] - r[f"{m}_PARDA_pid"]
            rows.append(r)
    D4 = pd.DataFrame(rows)
    D4.to_csv(f"{a.out}/4_dedup_sensibilidade.csv", index=False)
    print("\nsensibilidade a deduplicacao (Branca-Parda)")
    print(D4.round(4).to_string(index=False))

    # ---------- tabelas de rank-1 por fator (1, 2, 3)
    rows = []
    for fat in ("faixa_intervalo", "faixa_idade_video", "tipo_video", "faixa_resolucao", "faixa_duracao"):
        rows += r1_tab(q, fat, hits, fat)
    T = pd.DataFrame(rows)
    T.to_csv(f"{a.out}/123_rank1_por_fator.csv", index=False)
    print("\n=== 1-3. rank-1 por fator (todos os grupos | Branca | Parda | Preta)")
    for fat, sub in T.groupby("fator", sort=False):
        print(f"\n{fat}")
        print(sub.pivot_table(index="valor", columns="grupo", values=["frames", "r1pid_kprpe"],
                              aggfunc="first").round(4).to_string())
    print("\ntipo de video x grupo (fracao dos frames do grupo)")
    print(pd.crosstab(q.tipo_video, q.raca, normalize="columns")[GRUPOS].round(4).to_string())
    print("\nintervalo retrato->video por grupo (mediana, anos):",
          q.groupby("raca").anos_retrato_video.median().reindex(GRUPOS).round(2).to_dict())

    # ---------- 5. distrator mais parecido de cada identidade da galeria
    dup_cat = set()
    dd = pd.read_csv(DEMO, sep=";", dtype=str)
    for col in ("NR_TITULO_ELEITORAL_CANDIDATO", None):
        if col:
            g = dd[dd[col].notna()].groupby(col).PID
        else:
            g = dd.assign(k=dd.NM_CANDIDATO.str.strip().str.upper() + "|" + dd.DT_NASCIMENTO.fillna("")).groupby("k").PID
        for _, v in g:
            v = sorted(set(v))
            dup_cat |= {(x, y) for x in v for y in v if x != y}
    viz = {}
    for m in MODELOS:
        gk, ge, _ = load_embeddings(f"{OUT40}/{m}_gallery.npz")
        gk = np.array(gk)
        nn = np.empty(len(gk), np.int64)
        ns = np.empty(len(gk), np.float32)
        for i in range(0, len(gk), 4096):
            s = ge[i:i + 4096] @ ge.T
            s[np.arange(len(s)), np.arange(i, i + len(s))] = -2
            nn[i:i + 4096] = s.argmax(1)
            ns[i:i + 4096] = s.max(1)
        viz[m] = pd.DataFrame({"PID": gk, f"viz_{m}": gk[nn], f"sim_{m}": ns}).set_index("PID")
        cat = [ns[i] for i in range(len(gk)) if (gk[i], gk[nn[i]]) in dup_cat]
        print(f"\n=== 5. {m}: similaridade do vizinho mais proximo na galeria: quantis p50/90/99/99,9 "
              f"{np.round(np.quantile(ns, [.5, .9, .99, .999]), 4)} | vizinho e duplicata do catalogo em {len(cat)} "
              f"identidades (sim mediana {np.median(cat) if cat else np.nan:.4f})")
    V = viz[MODELOS[0]].join(viz[MODELOS[1]])
    V["mutuo_e_concorda"] = V[f"viz_{MODELOS[0]}"] == V[f"viz_{MODELOS[1]}"]
    V["dup_catalogo"] = [(p, x) in dup_cat for p, x in zip(V.index, V[f"viz_{MODELOS[0]}"])]
    V["com_consultas"] = V.index.isin(set(q.PID))
    V.to_csv(f"{a.out}/5_vizinho_galeria.csv")
    for c in ("NM_URNA_CANDIDATO", "SG_UF", "ANO_ELEICAO", "DS_CARGO"):
        V[c] = demo[c].reindex(V.index).values
        V[c + "_viz"] = demo[c].reindex(V[f"viz_{MODELOS[0]}"]).values
    top = V[V.mutuo_e_concorda].sort_values(f"sim_{MODELOS[0]}", ascending=False)
    print(f"\nidentidades cujo vizinho e o mesmo nos dois modelos: {V.mutuo_e_concorda.sum()}; "
          f"dessas, duplicata do catalogo: {int(top.dup_catalogo.sum())}")
    print(top.head(60).round(4).to_string())
    top.head(2000).to_csv(f"{a.out}/5_vizinhos_mais_parecidos_top2000.csv")

    # ---------- saidas por frame e por video (para o release)
    vm.to_csv(f"{a.out}/videos_metadados.csv")
    cols = ["key", "tipo_video", "anos_retrato_video", "idade_no_video", "altura_video", "cos_prev", "iou_prev",
            "quase_dup_prev", "segmento", "grupo_dup"]
    q[cols].to_parquet(f"{a.out}/frames_metadados_048.parquet", index=False)
    print("\ncontagem por tipo de video:", Counter(q.drop_duplicates(["PID", "VIDEO_ID"]).tipo_video))
    log("fim")


if __name__ == "__main__":
    main()
