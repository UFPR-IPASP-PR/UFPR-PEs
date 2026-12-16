"""025: estado da validacao manual do v2 (frame_validator). So le.

Andamento por anotador e por dia, logins recentes, tipos de erro e taxa de erro por faixa de
similaridade (o sim esta no nome do frame), usando o frames.csv do snapshot 20261110 como denominador.
"""
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

import pandas as pd

FV = Path("/home/adsouza/pipelineV2/construction/frame_validator")
SNAP = "/home/adsouza/pipelineV2/model-benchmark/v2snap_20261110/frames.csv"
FAIXAS = [0.0, 0.20, 0.25, 0.30, 0.40, 0.50, 0.60, 1.01]
RX_SIM = re.compile(r"_sim(-?\d+\.\d+)")

asg = json.loads((FV / "assignments.json").read_text())
por_anot = {a: set(p) for a, p in asg["assignments"].items()}
todos = set().union(*por_anot.values())
print(f"assignments criados em {asg.get('created_at')} | anotadores: {len(por_anot)} | PIDs distribuidos: {len(todos)}")

anns = {}
for f in (FV / "annotations").glob("*.json"):
    try:
        anns[f.stem] = json.loads(f.read_text())
    except ValueError:
        print(f"  ilegivel: {f.name}")
print(f"anotacoes: {len(anns)} | dentro dos assignments atuais: {len(set(anns) & todos)} | "
      f"fora (de distribuicoes antigas?): {len(set(anns) - todos)}")

print("\n--- por anotador (feitos / distribuidos, ultima anotacao)")
ult = defaultdict(str)
feitos = Counter()
for pid, a in anns.items():
    feitos[a.get("annotator", "?")] += 1
    ult[a.get("annotator", "?")] = max(ult[a.get("annotator", "?")], a.get("completed_at", ""))
for a in sorted(por_anot, key=lambda x: -feitos[x]):
    n = len(por_anot[a])
    print(f"  {a:4s} {feitos[a]:5d} / {n:5d} ({100 * feitos[a] / max(n, 1):5.1f}%)  ultima: {ult[a] or '-'}")
outros = set(feitos) - set(por_anot)
for a in outros:
    print(f"  {a:4s} {feitos[a]:5d} (anotador fora da lista atual) ultima: {ult[a]}")

print("\n--- anotacoes por dia")
dias = Counter(a.get("completed_at", "")[:10] for a in anns.values())
for d in sorted(dias):
    print(f"  {d or '-'}: {dias[d]}")
recentes = [d for d in sorted(dias) if d][-7:]
ritmo = sum(dias[d] for d in recentes) / max(len(recentes), 1)
faltam = len(todos - set(anns))
print(f"faltam {faltam} PIDs | ritmo medio nos ultimos {len(recentes)} dias com anotacao: {ritmo:.0f} PIDs/dia"
      + (f" | no ritmo atual: ~{faltam / ritmo:.0f} dias" if ritmo else ""))

print("\n--- logins (auth_log.jsonl), ultimos 15 registros")
try:
    linhas = (FV / "auth_log.jsonl").read_text().strip().splitlines()
    for l in linhas[-15:]:
        print("  " + l[:160])
except OSError as e:
    print(f"  {e}")

print("\n--- erros marcados")
tipos = Counter()
pid_com_erro = 0
err_sel = Counter()
err_dis = Counter()
for pid, a in anns.items():
    es = a.get("errors") or []
    pid_com_erro += bool(es)
    for e in es:
        tipos[(e.get("folder"), e.get("type"))] += 1
        m = RX_SIM.search(e.get("path", ""))
        if m:
            fx = pd.cut([float(m.group(1))], FAIXAS, right=False)[0]
            (err_sel if e.get("folder") == "selected" else err_dis)[str(fx)] += 1
print(f"PIDs com pelo menos 1 erro: {pid_com_erro} de {len(anns)} ({100 * pid_com_erro / max(len(anns), 1):.1f}%)")
print("por pasta e tipo:", {f"{k[0]}/{k[1]}": v for k, v in tipos.most_common()})

f = pd.read_csv(SNAP, dtype={"PID": str}, usecols=["PID", "pasta", "sim_alvo"])
f = f[f["PID"].isin(anns.keys())]
f["faixa"] = pd.cut(f["sim_alvo"], FAIXAS, right=False).astype(str)
print(f"\nframes dos PIDs anotados no snapshot de 10/11: {len(f)} "
      f"(selected {int((f['pasta'] == 'selected').sum())}, discarded {int((f['pasta'] == 'discarded').sum())})")
print("obs.: o snapshot e de 10/11; PIDs que ganharam videos depois da anotacao tem frames a mais no denominador")
print("\ntaxa de erro por faixa de sim_alvo")
print(f"  {'faixa':14s} {'selected':>9s} {'FP':>6s} {'taxa':>7s} | {'discarded':>9s} {'marcados':>8s} {'taxa':>7s}")
for fx in sorted(f["faixa"].unique()):
    ns = int(((f["faixa"] == fx) & (f["pasta"] == "selected")).sum())
    nd = int(((f["faixa"] == fx) & (f["pasta"] == "discarded")).sum())
    es, ed = err_sel[fx], err_dis[fx]
    print(f"  {fx:14s} {ns:9d} {es:6d} {100 * es / ns if ns else 0:6.2f}% | {nd:9d} {ed:8d} {100 * ed / nd if nd else 0:6.2f}%")
ns, nd = int((f["pasta"] == "selected").sum()), int((f["pasta"] == "discarded").sum())
print(f"  {'TOTAL':14s} {ns:9d} {sum(err_sel.values()):6d} {100 * sum(err_sel.values()) / max(ns, 1):6.2f}% | "
      f"{nd:9d} {sum(err_dis.values()):8d} {100 * sum(err_dis.values()) / max(nd, 1):6.2f}%")
print("\nanotacao v2 lida.")
