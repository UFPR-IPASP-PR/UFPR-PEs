"""056: contagem de PIDs/frames de consulta por raca/cor e base de treino declarada de cada modelo. So leitura."""
import ast
import os
import re
from pathlib import Path

import pyarrow.parquet as pq

AV = Path("/nobackup3/face_rec_pep/UFPR_PEs/aval_v2_completa")
MB = Path.home() / "pipelineV2/model-benchmark"
MODELS_DIR = Path.home() / "pipelineV2/models"
INSIGHT = Path.home() / ".insightface/models"
MODELOS = ["arcface", "adaface", "lvface", "kprpe", "curricularface", "elasticface", "magface", "topofr"]
PAD = re.compile(r"glint|webface|ms1m|ms-celeb|casia|vggface|umdface|treinad|trained|train|dataset", re.I)

print("=== 1. consultas por raca/cor (queries.parquet)")
t = pq.read_table(AV / "data/queries.parquet", columns=["PID", "DS_COR_RACA"]).to_pandas()
print(f"frames: {len(t):,} | PIDs unicos: {t.PID.nunique():,}")
multi = t.groupby("PID").DS_COR_RACA.nunique()
print(f"PIDs com mais de uma raca/cor no parquet: {(multi > 1).sum()}")
pid_raca = t.drop_duplicates("PID").set_index("PID").DS_COR_RACA
g = (t.groupby("DS_COR_RACA").agg(frames=("PID", "size"), pids=("PID", "nunique"))
     .sort_values("pids", ascending=False))
g["pct_pids"] = (100 * g.pids / g.pids.sum()).round(2)
g["pct_frames"] = (100 * g.frames / g.frames.sum()).round(2)
print(g.to_string())
print(f"soma PIDs: {g.pids.sum():,} (deve bater com PIDs unicos se nao houver PID com 2 racas)")
print(f"frames por PID: mediana {t.groupby('PID').size().median():.0f}")

print("\n=== 2. modelos: pesos e base de treino declarada no codigo")
for m in MODELOS:
    f = MB / f"{m}.py"
    print(f"\n--- {m} ({f.name}, existe={f.exists()})")
    if not f.exists():
        continue
    src = f.read_text(errors="replace")
    tree = ast.parse(src)
    doc = ast.get_docstring(tree)
    if doc:
        print("docstring do modulo:", doc.strip()[:600])
    for node in ast.walk(tree):
        if isinstance(node, ast.ClassDef) and ast.get_docstring(node):
            print(f"docstring de {node.name}:", ast.get_docstring(node).strip()[:600])
    for i, linha in enumerate(src.splitlines(), 1):
        if "DEFAULT_WEIGHTS" in linha and "=" in linha or PAD.search(linha):
            print(f"  {i}: {linha.strip()[:200]}")

print("\n=== 3. arquivos de pesos")
for d in (MODELS_DIR, INSIGHT):
    print(f"--- {d}")
    if not d.exists():
        print("  (nao existe)")
        continue
    for p in sorted(d.rglob("*")):
        if p.is_file() and p.suffix.lower() in {".onnx", ".ckpt", ".pt", ".pth", ".safetensors", ".md", ".txt", ".json", ".yaml"}:
            print(f"  {p.relative_to(d)}  {p.stat().st_size/1e6:.1f} MB")

print("\n=== 4. pesos passados explicitamente no 040 (wargs)")
s040 = (Path.home() / "pipelineV2/checks/avaliar_v2_completa_8_modelos.sh").read_text()
for linha in s040.splitlines():
    if "--weights" in linha:
        print(" ", linha.strip())

print("\n056_intro_lacunas done")
