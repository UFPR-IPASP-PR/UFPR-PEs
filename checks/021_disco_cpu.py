import collections
import datetime as dt
import json
import os
import subprocess
import sys

FFPROBE = "/home/adsouza/.conda/envs/ufpr_pes/bin/ffprobe"
FALHA_RO = dt.datetime(2026, 11, 10, 9, 45, 25).timestamp()


def fmt(ts):
    return dt.datetime.fromtimestamp(ts).strftime("%Y-%m-%d %H:%M:%S")


def ext4():
    base = "/sys/fs/ext4/sdb"
    if not os.path.isdir(base):
        print(f"{base} nao existe")
        return
    for name in sorted(os.listdir(base)):
        if "error" not in name:
            continue
        p = os.path.join(base, name)
        try:
            v = open(p).read().strip()
        except OSError as e:
            v = f"<{e}>"
        if name.endswith("_time") and v.isdigit() and int(v) > 0:
            v = f"{v} ({fmt(int(v))})"
        print(f"{name}: {v}")
    for p in ("/sys/block/sdb/device/ioerr_cnt", "/sys/block/sdb/device/iodone_cnt",
              "/sys/block/sdb/device/model", "/sys/block/sdb/device/state",
              "/sys/block/sdb/size"):
        try:
            print(f"{p}: {open(p).read().strip()}")
        except OSError as e:
            print(f"{p}: <{e}>")


def check_file(path, size):
    ext = os.path.splitext(path)[1].lower()
    if size == 0:
        return "VAZIO"
    try:
        if ext == ".json":
            json.load(open(path))
        elif ext in (".jpg", ".jpeg", ".png"):
            from PIL import Image
            with Image.open(path) as im:
                im.verify()
        elif ext == ".mp4":
            r = subprocess.run([FFPROBE, "-v", "error", "-show_entries",
                                "format=duration", "-of", "csv=p=0", path],
                               capture_output=True, text=True, timeout=60)
            if r.returncode != 0 or r.stderr.strip() or not r.stdout.strip():
                return "MP4_RUIM: " + (r.stderr.strip()[:120] or "sem duracao")
        else:
            return "NAO_CHECADO"
    except Exception as e:
        return f"CORROMPIDO: {type(e).__name__}: {str(e)[:120]}"
    return "OK"


def integridade(lista, inode_file):
    rows = []
    for line in open(lista):
        parts = line.rstrip("\n").split(" ", 3)
        if len(parts) != 4:
            continue
        ts, size, typ, path = float(parts[0]), int(parts[1]), parts[2], parts[3]
        rows.append((ts, size, typ, path))
    files = [r for r in rows if r[2] == "f"]
    dirs = [r for r in rows if r[2] == "d"]
    print(f"entradas: {len(rows)} | arquivos: {len(files)} | pastas: {len(dirs)}")
    if not rows:
        return
    print(f"mais antiga: {fmt(min(r[0] for r in rows))} | mais recente: {fmt(max(r[0] for r in rows))}")
    depois = [r for r in rows if r[0] > FALHA_RO]
    print(f"modificadas depois de 09:45:25 (esperado 0 com disco ro): {len(depois)}")
    for r in depois[:10]:
        print(f"  {fmt(r[0])} {r[3]}")

    por_min = collections.Counter(dt.datetime.fromtimestamp(r[0]).strftime("%H:%M") for r in files)
    print("arquivos por minuto (ultimos 20 minutos com escrita):")
    for k in sorted(por_min)[-20:]:
        print(f"  {k}: {por_min[k]}")

    por_area = collections.Counter()
    for r in files:
        rel = r[3].split("/nobackup3/", 1)[-1].split("/")
        por_area["/".join(rel[:4])] += 1
    print("arquivos por area (4 niveis):")
    for k, n in por_area.most_common(15):
        print(f"  {n:7d} {k}")

    por_ext = collections.Counter(os.path.splitext(r[3])[1].lower() or "<sem>" for r in files)
    print(f"extensoes: {dict(por_ext.most_common(12))}")

    parciais = [r for r in files if ".part" in r[3] or ".tmp" in r[3]]
    print(f"parciais (.part/.tmp) deixados: {len(parciais)}")
    for r in parciais[:20]:
        print(f"  {fmt(r[0])} {r[1]:>10} {r[3]}")

    # checa tudo se for pouco; senao, tudo dos 15 min antes da falha + amostra do resto
    LIM = 20000
    perto = [r for r in files if r[0] >= FALHA_RO - 900]
    resto = [r for r in files if r[0] < FALHA_RO - 900]
    alvo = perto + resto[::max(1, len(resto) // max(1, LIM - len(perto)))] if len(files) > LIM else files
    print(f"checando {len(alvo)} arquivos ({len(perto)} dos 15 min antes da falha)")
    res = collections.Counter()
    ruins = []
    for i, (ts, size, _, path) in enumerate(alvo):
        st = check_file(path, size)
        res[st.split(":")[0]] += 1
        if st not in ("OK", "NAO_CHECADO"):
            ruins.append((ts, size, path, st))
        if (i + 1) % 5000 == 0:
            print(f"  {i + 1}/{len(alvo)}")
    print(f"resultado: {dict(res)}")
    ruins.sort()
    print(f"problemas: {len(ruins)}")
    for ts, size, path, st in ruins[:60]:
        print(f"  {fmt(ts)} {size:>10} {path} -> {st}")

    ultimos = sorted(files)[-15:]
    print("15 ultimos arquivos gravados antes da falha:")
    for ts, size, _, path in ultimos:
        print(f"  {fmt(ts)} {size:>10} {path}")

    for line in open(inode_file):
        path = line.split(" ", 1)[1].strip()
        try:
            stt = os.stat(path)
            print(f"inode 99831111 -> {path} | {stt.st_size} bytes | mtime {fmt(stt.st_mtime)} | {check_file(path, stt.st_size)}")
        except OSError as e:
            print(f"inode 99831111 -> {path} | stat falhou: {e}")


if __name__ == "__main__":
    if sys.argv[1] == "ext4":
        ext4()
    else:
        integridade(sys.argv[2], sys.argv[3])
