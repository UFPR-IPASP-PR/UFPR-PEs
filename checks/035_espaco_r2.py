import json, os, sys
from collections import defaultdict
B = "/nobackup3/face_rec_pep/UFPR_PEs/dataset_v3"
CK = os.path.expanduser("~/pipelineV2/checkpoints/checkpoint_fase2_download_r2")
ck = json.load(open(CK + ".json"))
for line in open(CK + ".jsonl"):
    line = line.strip()
    if line:
        r = json.loads(line); ck[r["k"]] = r["v"]
ok = {k: v for k, v in ck.items() if v.get("status") == "OK"}
print(f"janelas no checkpoint r2: {len(ck)} | OK: {len(ok)}")
inodes = {}; por_dia = defaultdict(int); faltando = 0; pares = set()
for k, v in ok.items():
    vid, pos = k.rsplit("|", 1)
    p = os.path.join(B, "videos", v["pid"], vid, f"janela_{pos}.mp4")
    try:
        st = os.stat(p)
    except OSError:
        faltando += 1; continue
    pares.add((v["pid"], vid))
    if st.st_ino not in inodes:
        inodes[st.st_ino] = st.st_size
        por_dia[v.get("ts", "")[:10]] += st.st_size
tv = sum(inodes.values())
print(f"videos r2: {len(inodes)} arquivos unicos, {tv/1e9:.1f} GB (faltando no disco: {faltando})")
for d in sorted(por_dia):
    print(f"  {d}: {por_dia[d]/1e9:.1f} GB")
tf = 0; nf = 0
for pid, vid in pares:
    d = os.path.join(B, "frames", pid, vid)
    if os.path.isdir(d):
        for e in os.scandir(d):
            if e.is_file():
                tf += e.stat().st_size; nf += 1
print(f"frames dos pares r2: {nf} arquivos, {tf/1e9:.1f} GB")
print(f"total r2: {(tv+tf)/1e9:.1f} GB")
