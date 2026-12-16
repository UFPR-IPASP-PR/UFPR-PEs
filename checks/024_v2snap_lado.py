"""024 (passo 4): v1full e v2snap lado a lado, por modelo e estrato. So le os report_cs_*.json."""
import json
import sys

v1, v2 = sys.argv[1], sys.argv[2]
print(f"{'modelo':8s} {'run':7s} {'n':>7s} {'ids':>6s} | " +
      " | ".join(f"{s:>6s}: {'n':>6s} {'r1':>6s} {'auc':>6s}" for s in ("easy", "medium", "hard")))
for m in ("arcface", "adaface", "lvface", "kprpe"):
    for nome, run in (("v1full", v1), ("v2snap", v2)):
        try:
            r = json.load(open(f"{run}/report_cs_{m}.json"))
        except OSError as e:
            print(f"{m:8s} {nome:7s} sem relatorio ({e})")
            continue
        e = r["por_estrato"]
        cel = []
        for s in ("easy", "medium", "hard"):
            t = e[s]["total"]
            cel.append(f"{s:>6s}: {t['n_frames']:>6d} {t['cmc']['rank_1']:.4f} {t['auc']:.4f}")
        print(f"{m:8s} {nome:7s} {r['n_frames']:>7d} {r['n_identidades']:>6d} | " + " | ".join(cel))
print("arcface definiu os estratos nos dois runs: numeros dele sao circulares, so para referencia.")
