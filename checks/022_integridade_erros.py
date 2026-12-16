"""022: integridade do que foi gravado perto da falha do sdb + raio-x dos ERRO da fase 3. So le.

Parte 1 (download r2): entradas do checkpoint de download por horario em 10/11;
  janelas OK gravadas entre 09:00 e 11:00 -> existe? tamanho? ffprobe + decodificacao;
  copias espelhadas para outros PIDs; entradas nao-OK depois de 09:44 (erro de disco?).
Parte 2 (verificacao): status por horario em 10/11; ACEITO entre 09:00 e 11:00 ->
  bboxes.json legivel e frames selected presentes; ERRO por mensagem, tentativas,
  data, janelas e frames extraidos; ERRO sem mensagem -> estado das janelas no
  checkpoint de download e ffprobe numa amostra.
Escreve so em OUT (pasta nova): erro_pares.csv, janelas_checadas.csv, aceitos_checados.csv.
"""
import csv
import json
import os
import random
import re
import subprocess
import sys
import time
from collections import Counter, defaultdict

sys.path.insert(0, "/home/adsouza/pipelineV2/construction")
from common import (MAX_ATTEMPTS, TS_FMT, index_pids_by_video, load_checkpoint,  # noqa: E402
                    load_json, window_positions)

V3 = "/nobackup3/face_rec_pep/UFPR_PEs/dataset_v3"
VIDEOS = f"{V3}/videos"
FRAMES = f"{V3}/frames"
CK = "/home/adsouza/pipelineV2/checkpoints"
FFPROBE = "/home/adsouza/.conda/envs/ufpr_pes/bin/ffprobe"
FFMPEG = "/home/adsouza/.conda/envs/ufpr_pes/bin/ffmpeg"
OUT = sys.argv[1]

DIA = "2026-11-10"
T_INI, T_TIMEOUT1, T_RO, T_FIM = "2026-11-10T09:00:00", "2026-11-10T09:20:00", \
    "2026-11-10T09:44:16", "2026-11-10T11:00:00"
MAX_FFPROBE = 400


def hhmm10(ts):
    return ts[11:15] + "0" if ts and ts.startswith(DIA) else None


def checa_mp4(path):
    if not os.path.exists(path):
        return "AUSENTE", 0, 0.0
    size = os.path.getsize(path)
    if size == 0:
        return "VAZIO", 0, 0.0
    try:
        r = subprocess.run([FFPROBE, "-v", "error", "-show_entries", "format=duration",
                            "-of", "csv=p=0", path], capture_output=True, text=True, timeout=60)
        if r.returncode != 0 or not r.stdout.strip():
            return "PROBE_FALHOU: " + r.stderr.strip()[:100], size, 0.0
        dur = float(r.stdout.strip().split(",")[0] or 0)
        d = subprocess.run([FFMPEG, "-v", "error", "-xerror", "-i", path, "-f", "null", "-"],
                           capture_output=True, text=True, timeout=180)
        if d.returncode != 0 or d.stderr.strip():
            return "DECODE_ERRO: " + d.stderr.strip().splitlines()[-1][:100], size, dur
        return "OK", size, dur
    except Exception as e:
        return f"EXCECAO: {type(e).__name__}: {str(e)[:80]}", size, 0.0


def norm_erro(e):
    if not e:
        return "<sem mensagem: 0 frames extraidos em todas as janelas>"
    e = re.sub(r"/[^\s'\"]+", "<path>", e)
    e = re.sub(r"\d+", "N", e)
    return e[:110]


def parte1(ck2, mirrors):
    print("=================== PARTE 1: DOWNLOAD R2 ===================", flush=True)
    print(f"entradas no checkpoint: {len(ck2)} | status: "
          f"{dict(Counter(v.get('status') for v in ck2.values()).most_common())}")
    dia = [(k, v) for k, v in ck2.items() if (v.get("ts") or "").startswith(DIA)]
    print(f"entradas com ts em {DIA}: {len(dia)}")
    hist = defaultdict(Counter)
    for k, v in dia:
        hist[hhmm10(v["ts"])][v.get("status")] += 1
    print("por faixa de 10 min (status):")
    for h in sorted(hist):
        print(f"  {h}  {dict(hist[h])}")
    print(f"ultima entrada do dia: {max((v['ts'] for _, v in dia), default='-')}")

    pos_ro = [(k, v) for k, v in dia if v["ts"] >= T_RO]
    print(f"entradas depois do remount ro ({T_RO}): {len(pos_ro)}")
    for msg, n in Counter(norm_erro(v.get("erro")) if v.get("status") != "OK" else "OK"
                          for _, v in pos_ro).most_common(10):
        print(f"  {n:6d}  {msg}")

    alvo = sorted([(k, v) for k, v in dia if v.get("status") == "OK"
                   and T_INI <= v["ts"] < T_FIM], key=lambda kv: kv[1]["ts"])
    print(f"janelas OK com ts entre 09:00 e 11:00: {len(alvo)} (checando ate {MAX_FFPROBE} arquivos)")
    res = Counter()
    res_faixa = defaultdict(Counter)
    n = 0
    with open(os.path.join(OUT, "janelas_checadas.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["ts", "video_id", "pos", "pid", "copia", "resultado", "bytes", "dur"])
        for k, v in alvo:
            vid, pos = k.split("|", 1)
            pids = [v.get("pid")] + [p for p in mirrors.get(vid, []) if p != v.get("pid")]
            for i, pid in enumerate(pids):
                if n >= MAX_FFPROBE:
                    break
                path = os.path.join(VIDEOS, pid, vid, f"janela_{pos}.mp4")
                r, size, dur = checa_mp4(path)
                n += 1
                cat = r.split(":")[0]
                res[cat] += 1
                fx = "antes 09:20" if v["ts"] < T_TIMEOUT1 else ("09:20-09:44" if v["ts"] < T_RO else "depois ro")
                res_faixa[fx][cat] += 1
                w.writerow([v["ts"], vid, pos, pid, int(i > 0), r, size, f"{dur:.1f}"])
                if r != "OK":
                    print(f"  {v['ts']} {vid} {pos} pid={pid} copia={int(i > 0)} -> {r}")
    print(f"resultado ({n} arquivos): {dict(res)}")
    for fx in ("antes 09:20", "09:20-09:44", "depois ro"):
        if res_faixa[fx]:
            print(f"  {fx}: {dict(res_faixa[fx])}")


def parte2(ck3, ck2):
    print("\n=================== PARTE 2: VERIFICACAO (FASE 3) ===================", flush=True)
    st = Counter(v.get("status") for v in ck3.values())
    print(f"pares no checkpoint: {len(ck3)} | status: {dict(st.most_common())}")
    dia = [(k, v) for k, v in ck3.items() if (v.get("ts") or "").startswith(DIA)]
    hist = defaultdict(Counter)
    for k, v in dia:
        hist[hhmm10(v["ts"])][v.get("status")] += 1
    print(f"pares com ts em {DIA}: {len(dia)} | por faixa de 10 min:")
    for h in sorted(hist):
        print(f"  {h}  {dict(hist[h])}")
    print(f"ultima entrada do dia: {max((v['ts'] for _, v in dia), default='-')}")
    pos_ro = [(k, v) for k, v in dia if v["ts"] >= T_RO]
    print(f"pares gravados depois do remount ro: {len(pos_ro)} | "
          f"{dict(Counter(v.get('status') for _, v in pos_ro))}")
    for msg, c in Counter(norm_erro(v.get("erro")) for _, v in pos_ro
                          if v.get("status") == "ERRO").most_common(8):
        print(f"  {c:6d}  {msg}")

    # ACEITO perto da falha: bboxes.json e frames selected
    ac = [(k, v) for k, v in dia if v.get("status") == "ACEITO" and T_INI <= v["ts"] < T_FIM]
    print(f"\nACEITO com ts entre 09:00 e 11:00: {len(ac)}")
    res = Counter()
    with open(os.path.join(OUT, "aceitos_checados.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["ts", "pid", "video_id", "resultado", "entradas_bboxes",
                    "selected_no_json", "selected_no_disco"])
        for k, v in sorted(ac, key=lambda kv: kv[1]["ts"]):
            pid, vid = k.split("|", 1)
            bp = os.path.join(FRAMES, pid, vid, "bboxes.json")
            nb = ns_json = ns_disk = 0
            try:
                bb = json.load(open(bp))
                nb = len(bb)
                ns_json = sum(1 for x in bb.values() if x.get("pasta") == "selected")
                sd = os.path.join(FRAMES, pid, vid, "selected")
                ns_disk = len(os.listdir(sd)) if os.path.isdir(sd) else 0
                r = "OK" if ns_disk >= ns_json and nb > 0 else "FRAMES_FALTANDO"
            except FileNotFoundError:
                r = "SEM_BBOXES"
            except Exception as e:
                r = f"BBOXES_CORROMPIDO: {type(e).__name__}"
            res[r.split(":")[0]] += 1
            w.writerow([v["ts"], pid, vid, r, nb, ns_json, ns_disk])
            if r != "OK":
                print(f"  {v['ts']} {k} -> {r} (bboxes={nb}, sel_json={ns_json}, sel_disco={ns_disk})")
    print(f"resultado ACEITO: {dict(res)}")

    # Raio-x dos ERRO
    er = [(k, v) for k, v in ck3.items() if v.get("status") == "ERRO"]
    print(f"\nERRO: {len(er)} pares")
    msgs = Counter(norm_erro(v.get("erro")) for _, v in er)
    print("por mensagem (normalizada):")
    for m, c in msgs.most_common(20):
        print(f"  {c:6d}  {m}")
    print("por tentativas:", dict(sorted(Counter(v.get("tentativas", 0) for _, v in er).items())))
    print(f"esgotados (tentativas >= {MAX_ATTEMPTS}, nao voltam para a fila): "
          f"{sum(1 for _, v in er if v.get('tentativas', 0) >= MAX_ATTEMPTS)}")
    print("por data do ultimo registro:", dict(sorted(Counter((v.get('ts') or '-')[:10] for _, v in er).items())))
    print("por numero de janelas processadas:", dict(sorted(Counter(len(v.get("janelas", {})) for _, v in er).items())))
    print("por frames extraidos (soma das janelas):",
          dict(Counter("0" if sum(j.get("frames_extraidos", 0) for j in v.get("janelas", {}).values()) == 0
                       else ">0" for _, v in er)))

    sem_msg = [(k, v) for k, v in er if not v.get("erro")]
    print(f"\nERRO sem mensagem (0 frames em todas as janelas, video novo): {len(sem_msg)}")
    st_jan = Counter()
    for k, v in sem_msg:
        pid, vid = k.split("|", 1)
        for pos in v.get("janelas", {}):
            st_jan[(ck2.get(f"{vid}|{pos}") or {}).get("status", "<sem entrada>")] += 1
    print(f"  status no download das janelas processadas: {dict(st_jan)}")
    random.seed(22)
    amostra = random.sample(sem_msg, min(30, len(sem_msg)))
    res = Counter()
    for k, v in amostra:
        pid, vid = k.split("|", 1)
        for pos in list(v.get("janelas", {}))[:1]:
            r, size, dur = checa_mp4(os.path.join(VIDEOS, pid, vid, f"janela_{pos}.mp4"))
            res[r.split(":")[0]] += 1
            if r != "OK":
                print(f"    {k} janela {pos}: {r} ({size} bytes)")
            else:
                print(f"    {k} janela {pos}: OK no ffprobe ({size} bytes, {dur:.1f}s)")
    print(f"  amostra de {len(amostra)} janelas (ffprobe + decodificacao): {dict(res)}")

    with open(os.path.join(OUT, "erro_pares.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["pid", "video_id", "tentativas", "ts", "n_janelas", "frames_extraidos", "erro"])
        for k, v in er:
            pid, vid = k.split("|", 1)
            jan = v.get("janelas", {})
            w.writerow([pid, vid, v.get("tentativas", 0), v.get("ts"), len(jan),
                        sum(j.get("frames_extraidos", 0) for j in jan.values()), v.get("erro", "")])


def main():
    os.makedirs(OUT, exist_ok=False)
    t0 = time.time()
    ck2 = load_checkpoint(f"{CK}/checkpoint_fase2_download_r2.json")
    ck3 = load_checkpoint(f"{CK}/checkpoint_fase3_verificacao.json")
    mirrors = index_pids_by_video(load_json(f"{CK}/checkpoint_fase1_busca_r2.json", {}))
    print(f"checkpoints carregados em {time.time() - t0:.0f}s", flush=True)
    parte1(ck2, mirrors)
    parte2(ck3, ck2)
    print(f"\ntempo total {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
