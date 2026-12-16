import json, os, random
B = "/nobackup3/face_rec_pep/UFPR_PEs/dataset_v3/frames"
CK = os.path.expanduser("~/pipelineV2/checkpoints/checkpoint_fase3_verificacao")
c3 = json.load(open(CK + ".json"))
for l in open(CK + ".jsonl"):
    l = l.strip()
    if l:
        try:
            r = json.loads(l); c3[r["k"]] = r["v"]
        except Exception:
            pass
ac = {k: v for k, v in c3.items() if v.get("status") == "ACEITO"}
novos = [k for k, v in ac.items() if v.get("ts", "") >= "2026-11-10"]
antigos = [k for k, v in ac.items() if "2026-08" <= v.get("ts", "") < "2026-11-10"]
random.seed(0)
amostra = random.sample(antigos, min(2000, len(antigos)))
def conta(keys):
    tot = n = falta = 0
    for k in keys:
        pid, vid = k.split("|", 1)
        p = os.path.join(B, pid, vid, "bboxes.json")
        try:
            d = json.load(open(p))
        except Exception:
            falta += 1; continue
        tot += sum(1 for e in d.values() if e.get("pasta") == "selected"); n += 1
    return tot, n, falta
print(f"ACEITO total {len(ac)} | desde 10/11 {len(novos)}")
t, n, f = conta(novos)
print(f"desde 10/11: {t} frames selected em {n} pares (media {t/max(n,1):.1f}; sem bboxes {f})")
t2, n2, f2 = conta(amostra)
print(f"amostra anteriores: {t2} em {n2} pares (media {t2/max(n2,1):.1f}; sem bboxes {f2})")
