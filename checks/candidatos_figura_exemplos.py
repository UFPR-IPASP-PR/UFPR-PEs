"""065: candidatos para a figura de exemplos do paper, so com as 10 identidades que autorizaram o uso da imagem.
Para cada PID: resumo (frames por estrato, videos) e uma folha de contato com o retrato e ate 8 frames por estrato
de dificuldade (videos distintos quando possivel), cada um com o frame inteiro reduzido (bbox desenhada) e o recorte
do rosto com contexto. Le so; escreve PNGs e um CSV em checks/candidatos_figura_exemplos/ (pasta nova).
"""
import os

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw

AV = "/nobackup3/face_rec_pep/UFPR_PEs/aval_v2_completa"
V3 = "/nobackup3/face_rec_pep/UFPR_PEs/dataset_v3"
OUT = os.path.expanduser("~/pipelineV2/checks/candidatos_figura_exemplos")
PIDS = ["62096", "69289", "41713", "20751", "89024", "2142", "50872", "63273", "70404", "34941"]
N_POR_ESTRATO = 8
os.makedirs(OUT, exist_ok=False)

q = pd.read_parquet(f"{AV}/data/queries.parquet",
                    columns=["key", "PID", "VIDEO_ID", "FRAME", "sim_alvo", "x1", "y1", "x2", "y2", "n_rostos",
                             "DS_COR_RACA", "DS_GENERO", "ANO_ELEICAO"])
q["PID"] = q.PID.astype(str)
q = q[q.PID.isin(PIDS)].set_index("key")
s = np.load(f"{AV}/output/estratos_cs.npz")
q["cs"] = pd.Series(s["estrato"].astype(str), index=s["keys"].astype(str)).reindex(q.index)
s = np.load(f"{AV}/output/estratos_fiqaq_tercis.npz")
q["fq"] = pd.Series(s["estrato"].astype(str), index=s["keys"].astype(str)).reindex(q.index)
fz = np.load(f"{AV}/fiqa_scores.npz")
q["fiqa"] = pd.Series(fz["embeddings"][:, 0], index=fz["keys"].astype(str)).reindex(q.index)
q["face_h"] = q.y2 - q.y1
print(f"frames das 10 identidades: {len(q)} | PIDs com frames: {q.PID.nunique()} de {len(PIDS)}")
print(f"PIDs sem frames: {sorted(set(PIDS) - set(q.PID))}")
res = q.groupby("PID").agg(frames=("cs", "size"), videos=("VIDEO_ID", "nunique"), raca=("DS_COR_RACA", "first"),
                           genero=("DS_GENERO", "first"), ano=("ANO_ELEICAO", "first"),
                           easy=("cs", lambda x: (x == "easy").sum()), medium=("cs", lambda x: (x == "medium").sum()),
                           hard=("cs", lambda x: (x == "hard").sum()), fiqa_med=("fiqa", "median"),
                           h_med=("face_h", "median"))
print(res.to_string())

rng = np.random.default_rng(0)
escolhidos = []


def tile_frame(r, w=320):
    img = Image.open(f"{V3}/frames/{r.PID}/{r.VIDEO_ID}/selected/{r.FRAME}").convert("RGB")
    W, H = img.size
    d = ImageDraw.Draw(img)
    d.rectangle([r.x1, r.y1, r.x2, r.y2], outline=(255, 0, 0), width=max(2, W // 300))
    full = img.resize((w, int(H * w / W)))
    bw, bh = r.x2 - r.x1, r.y2 - r.y1
    cx, cy, lado = (r.x1 + r.x2) / 2, (r.y1 + r.y2) / 2, 1.8 * max(bw, bh)
    crop = Image.open(f"{V3}/frames/{r.PID}/{r.VIDEO_ID}/selected/{r.FRAME}").convert("RGB").crop(
        (int(cx - lado / 2), int(cy - lado / 2), int(cx + lado / 2), int(cy + lado / 2))).resize((180, 180))
    t = Image.new("RGB", (w + 190, max(full.size[1], 180) + 34), "white")
    t.paste(full, (0, 0))
    t.paste(crop, (w + 10, 0))
    ImageDraw.Draw(t).text((2, max(full.size[1], 180) + 4),
                           f"{r.name} | sim {r.sim_alvo:.3f} | FIQA {r.fiqa:.3f} ({r.fq}) | h {r.face_h:.0f}px "
                           f"| {r.VIDEO_ID}", fill=(0, 0, 0))
    return t


for pid in PIDS:
    sub = q[q.PID == pid]
    if sub.empty:
        continue
    linhas = []
    ret = Image.open(f"{V3}/image_gallery/{pid}.jpg").convert("RGB")
    ret = ret.resize((180, int(ret.size[1] * 180 / ret.size[0])))
    for e in ("easy", "medium", "hard"):
        c = sub[sub.cs == e]
        if c.empty:
            continue
        # um frame por video primeiro (aleatorio), depois completa
        um = c.groupby("VIDEO_ID", group_keys=False).apply(lambda x: x.sample(1, random_state=int(rng.integers(1e9))))
        pick = um.sample(min(N_POR_ESTRATO, len(um)), random_state=0)
        if len(pick) < N_POR_ESTRATO:
            resto = c.drop(pick.index)
            pick = pd.concat([pick, resto.sample(min(N_POR_ESTRATO - len(pick), len(resto)), random_state=0)])
        tiles = []
        for k, r in pick.iterrows():
            try:
                tiles.append(tile_frame(r))
                escolhidos.append({"key": k, "PID": pid, "estrato": e, "VIDEO_ID": r.VIDEO_ID, "FRAME": r.FRAME,
                                   "sim": r.sim_alvo, "fiqa": r.fiqa, "fq": r.fq, "face_h": r.face_h,
                                   "x1": r.x1, "y1": r.y1, "x2": r.x2, "y2": r.y2})
            except Exception as ex:  # noqa: BLE001
                print(f"falha {k}: {ex}")
        linhas.append((e, tiles))
    cols = 4
    tw = 510
    th = max((t.size[1] for _, ts in linhas for t in ts), default=200)
    nlin = sum((len(ts) + cols - 1) // cols for _, ts in linhas)
    folha = Image.new("RGB", (200 + cols * (tw + 10), max(ret.size[1] + 30, nlin * (th + 30) + 20)), "white")
    folha.paste(ret, (10, 30))
    dd = ImageDraw.Draw(folha)
    dd.text((10, 5), f"PID {pid} (retrato)", fill=(0, 0, 0))
    y = 10
    for e, ts in linhas:
        dd.text((200, y), e.upper(), fill=(200, 0, 0))
        for i, t in enumerate(ts):
            if i and i % cols == 0:
                y += th + 30
            folha.paste(t, (200 + (i % cols) * (tw + 10), y + 15))
        y += th + 30
    folha.save(f"{OUT}/folha_{pid}.png")
    print(f"{pid}: folha com {sum(len(ts) for _, ts in linhas)} frames")

pd.DataFrame(escolhidos).to_csv(f"{OUT}/candidatos.csv", index=False)
print("\n065_exemplos_candidatos done")
