import glob
import os
import queue
import random
import shutil
import subprocess
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from common import (AUDIT_MAX, AUDIT_MIN, CS_SELECT, CS_THRESHOLD,
                    EXTRACTION_FPS, MAX_ATTEMPTS, MAX_WINDOWS,
                    MIN_ACCEPT_FRAMES, SHORT_VIDEO, TERMINAL_VERIFY_STATUSES,
                    WINDOW_DUR, append_checkpoint, clear_workers,
                    compact_checkpoint, env_bin, exhausted_windows,
                    ffprobe_duration, get_face_app, install_signal_handlers,
                    json_lock, load_checkpoint, load_json, now_ts,
                    register_workers, run_group, save_json, shutdown_workers,
                    window_positions)

# A CUDA failure poisons the onnxruntime context: every later pair fails in
# seconds. Recording them as ERRO burns attempts of healthy pairs (24/10/2026:
# Xid 69+32 on GPU 0 turned ~79k pairs into ERRO), so verify stops instead.
CUDA_FATAL = ("CUDA failure", "CUDNN failure", "cudaError", "CUDA error",
              "CUDA_ERROR")


def is_cuda_fatal(error):
    return bool(error) and any(p in error for p in CUDA_FATAL)


def extract_frames(video_path, tmp_dir, start=None):
    cap = WINDOW_DUR if start is not None else SHORT_VIDEO
    ffmpeg = env_bin("ffmpeg")
    cmd = [ffmpeg, "-y", "-v", "error", "-threads", "2"]
    if start is not None:
        cmd += ["-ss", str(start)]
    cmd += ["-t", str(cap), "-i", video_path,
            "-vf", f"fps={EXTRACTION_FPS}", "-strict", "unofficial",
            os.path.join(tmp_dir, "f_%04d.jpg")]
    try:
        proc = run_group(cmd, timeout=300)
    except subprocess.TimeoutExpired as e:
        proc = subprocess.CompletedProcess(cmd, 1, "", e.stderr or "timeout")
    frames = sorted(glob.glob(os.path.join(tmp_dir, "f_*.jpg")))
    if not frames:
        cmd2 = [ffmpeg, "-y", "-v", "error", "-threads", "2"]
        if start is not None:
            cmd2 += ["-ss", str(start)]
        cmd2 += ["-t", str(cap), "-i", video_path,
                 "-vf", "select=not(mod(n\\,15))", "-fps_mode", "vfr",
                 "-strict", "unofficial",
                 os.path.join(tmp_dir, "f_%04d.jpg")]
        try:
            proc = run_group(cmd2, timeout=300)
        except subprocess.TimeoutExpired as e:
            proc = subprocess.CompletedProcess(cmd2, 1, "",
                                               e.stderr or "timeout")
        frames = sorted(glob.glob(os.path.join(tmp_dir, "f_*.jpg")))
    if not frames and proc.stderr:
        last = proc.stderr.strip().splitlines()[-1][:200]
        print(f"    ffmpeg 0 frames in {video_path}: {last}", flush=True)
    return frames


def extract_to_dir(video_path, start=None):
    tmp = tempfile.mkdtemp(prefix="win_")
    try:
        frames = extract_frames(video_path, tmp, start)
    except Exception:
        shutil.rmtree(tmp, ignore_errors=True)
        raise
    return tmp, frames


def verify_frames(app, frames, target_emb, pid, vid, pos, output_dir,
                  readers=2):
    import cv2
    sims = []
    approved = 0
    records = []
    with ThreadPoolExecutor(max_workers=readers) as pool:
        for fpath, img in zip(frames, pool.map(cv2.imread, frames)):
            if img is None:
                continue
            faces = app.get(img)
            faces_info = []
            best_cs = -1.0
            best_idx = -1
            for face in faces:
                cs = float(np.dot(face.normed_embedding, target_emb))
                if cs > best_cs:
                    best_cs = cs
                    best_idx = len(faces_info)
                faces_info.append(
                    {"bbox": [round(float(x), 2) for x in face.bbox],
                     "sim_alvo": round(cs, 4),
                     "alvo": False})
            if best_idx < 0:
                continue
            faces_info[best_idx]["alvo"] = True
            sims.append(best_cs)
            records.append((fpath, best_cs, faces_info))
            if best_cs >= CS_THRESHOLD:
                approved += 1
    accepted = approved >= MIN_ACCEPT_FRAMES
    bboxes = {}
    for fpath, cs, faces_info in records:
        folder = "selected" if cs >= CS_SELECT else "discarded"
        dest_dir = os.path.join(output_dir, pid, vid, folder)
        os.makedirs(dest_dir, exist_ok=True)
        base = os.path.splitext(os.path.basename(fpath))[0]
        name = f"janela{pos}_{base}_sim{cs:.4f}.jpg"
        dest = os.path.join(dest_dir, name)
        shutil.copyfile(fpath, dest + ".tmp.jpg")
        os.replace(dest + ".tmp.jpg", dest)
        bboxes[name] = {"janela": pos, "pasta": folder, "faces": faces_info}
    if bboxes:
        bbox_path = os.path.join(output_dir, pid, vid, "bboxes.json")
        merged = load_json(bbox_path, {})
        merged.update(bboxes)
        save_json(bbox_path, merged)
    return accepted, sims


def legacy_video_path(videos_v1_dirs, pid, vid):
    for base in videos_v1_dirs:
        p = os.path.join(base, pid, vid + ".mp4")
        if os.path.exists(p):
            return p
    return None


def resolve_window(pid, vid, pos, dur, videos_dir, legacy, exhausted):
    window_path = os.path.join(videos_dir, pid, vid, f"janela_{pos}.mp4")
    if os.path.exists(window_path):
        return window_path, None, None
    old_path = os.path.join(videos_dir, vid, f"janela_{pos}.mp4")
    if os.path.exists(old_path):
        return old_path, None, None
    if legacy:
        start = None if pos == "full" else int(dur * int(pos) / 100)
        return legacy, start, None
    if pos in exhausted:
        return None, None, "SKIP"
    return None, None, "DEMAND"


def process_pair(app, target_emb, pid, vid, dur, videos_v1_dirs, videos_dir,
                 output_dir, done_windows, exhausted=()):
    legacy = legacy_video_path(videos_v1_dirs, pid, vid)
    if legacy:
        disk_dur = ffprobe_duration(legacy)
        if disk_dur and disk_dur > 1:
            dur = disk_dur
    positions = [p for p in window_positions(dur)[:MAX_WINDOWS]
                 if not (p in done_windows
                         and not done_windows[p]["aceita"])]
    result = None
    demand_pos = None
    pending = []
    for pos in positions:
        path, start, flag = resolve_window(
            pid, vid, pos, dur, videos_dir, legacy, exhausted)
        if flag == "DEMAND":
            if demand_pos is None:
                demand_pos = pos
            continue
        if flag == "SKIP":
            continue
        pending.append((pos, path, start))

    if result is None and pending:
        with ThreadPoolExecutor(max_workers=1) as pool:
            future = pool.submit(extract_to_dir, pending[0][1],
                                 pending[0][2])
            for i, (pos, path, start) in enumerate(pending):
                tmp, frames = future.result()
                if i + 1 < len(pending):
                    nxt = pending[i + 1]
                    future = pool.submit(extract_to_dir, nxt[1], nxt[2])
                try:
                    accepted, sims = verify_frames(
                        app, frames, target_emb, pid, vid, pos, output_dir)
                finally:
                    shutil.rmtree(tmp, ignore_errors=True)
                done_windows[pos] = {
                    "aceita": accepted,
                    "frames_extraidos": len(frames),
                    "n_frames": len(sims),
                    "max_sim": max(sims) if sims else 0.0,
                    "media_sim": float(np.mean(sims)) if sims else 0.0,
                }
                if accepted:
                    result = "ACEITO"
                    break

    if result == "ACEITO":
        demand_pos = None

    if result is None:
        all_positions = window_positions(dur)[:MAX_WINDOWS]
        has_pending = any(p not in done_windows and p not in exhausted
                          for p in all_positions)
        if has_pending and not legacy:
            result = "AGUARDANDO_JANELA"
        elif not done_windows and not legacy:
            result = "SEM_JANELA"
        else:
            result = "NO_TARGET"
    if result == "NO_TARGET" and done_windows and \
            all(j.get("frames_extraidos", 0) == 0
                for j in done_windows.values()):
        if not legacy:
            result = "ERRO"
        else:
            demand_pos = None
            result = "SEM_FRAMES"
    max_sim = max((j["max_sim"] for j in done_windows.values()), default=0.0)
    return result, done_windows, max_sim, demand_pos


def build_verify_queue(phase1, legacy_processed, ckpt3):
    pairs = []
    for pid, entry in phase1.items():
        for v in entry.get("top", []):
            vid = v["video_id"]
            key = f"{pid}|{vid}"
            if key in legacy_processed:
                continue
            previous = ckpt3.get(key, {})
            state = previous.get("status")
            if state in TERMINAL_VERIFY_STATUSES:
                continue
            if state == "ERRO" and \
                    previous.get("tentativas", 0) >= MAX_ATTEMPTS:
                continue
            pairs.append((pid, vid, v.get("duration", 0)))
    return pairs


def verify_worker(wq, rq, cfg):
    install_signal_handlers()
    gallery = np.load(cfg["gallery"], mmap_mode="r")
    index = load_json(cfg["gallery_index"], {})
    app = get_face_app(cfg["det_size"], gpu_id=cfg["gpu_id"],
                       ort_threads=cfg["ort_threads"],
                       lean_arena=cfg["lean_arena"],
                       require_cuda=cfg.get("require_cuda", False))
    while True:
        item = wq.get()
        if item is None:
            break
        pid, vid, dur, done_windows, exhausted = item
        try:
            target_emb = np.asarray(gallery[index[pid]], dtype=np.float32)
            result, dw, max_sim, demand_pos = process_pair(
                app, target_emb, pid, vid, dur, cfg["videos_v1_dirs"],
                cfg["videos_dir"], cfg["output_dir"], done_windows,
                exhausted)
            rq.put((pid, vid, result, dw, max_sim, demand_pos, None))
        except Exception as e:
            rq.put((pid, vid, "ERRO", done_windows, 0.0, None,
                    f"{type(e).__name__}: {e}"[:300]))


def record_result(args, ckpt3, pid, vid, result, done_windows,
                  max_sim, demand_pos, error):
    if demand_pos is not None:
        json_lock(args.demand, lambda d: d.__setitem__(vid, demand_pos))
    key = f"{pid}|{vid}"
    previous = ckpt3.get(key, {})
    entry = {
        "status": result,
        "janelas": done_windows,
        "max_sim": max_sim,
        "auditar": result == "NO_TARGET" and AUDIT_MIN <= max_sim < AUDIT_MAX,
        "tentativas": previous.get("tentativas", 0) + 1,
        "ts": now_ts(),
    }
    if error:
        entry["erro"] = error
    ckpt3[key] = entry
    append_checkpoint(args.checkpoint, key, entry)


def feed_queue(wq, pending, task, n_workers):
    for pid, vid, dur in pending:
        wq.put(task(pid, vid, dur))
    for _ in range(n_workers):
        wq.put(None)


def drain_queue(wq, feeder, limit=120):
    deadline = time.monotonic() + limit
    while feeder.is_alive() and time.monotonic() < deadline:
        try:
            wq.get(timeout=1)
        except queue.Empty:
            pass
    feeder.join(timeout=5)


def filter_with_window(pairs, videos_dir):
    kept = []
    for pid, vid, dur in pairs:
        d = os.path.join(videos_dir, pid, vid)
        if os.path.isdir(d) and any(f.startswith("janela_")
                                    for f in os.listdir(d)):
            kept.append((pid, vid, dur))
    return kept


def cmd_verify(args):
    gallery = np.load(args.gallery, mmap_mode="r")
    index = load_json(args.gallery_index, {})
    phase1 = load_json(args.phase1, {})
    legacy_processed = load_json(args.legacy_processed, {})
    ckpt3 = load_checkpoint(args.checkpoint)
    ckpt2 = load_checkpoint(args.ckpt2)
    videos_v1_dirs = [d for d in args.videos_v1.split(",") if d]
    pairs = build_verify_queue(phase1, legacy_processed, ckpt3)
    del phase1, legacy_processed
    if args.legacy_only:
        pairs = [(pid, vid, dur) for pid, vid, dur in pairs
                 if legacy_video_path(videos_v1_dirs, pid, vid)]
    elif args.new_only:
        pairs = [(pid, vid, dur) for pid, vid, dur in pairs
                 if not legacy_video_path(videos_v1_dirs, pid, vid)]
    if args.with_window_only:
        before = len(pairs)
        pairs = filter_with_window(pairs, args.videos_dir)
        print(f"{before - len(pairs)} pairs without window on disk skipped")
    if args.shuffle:
        random.Random(args.shuffle).shuffle(pairs)
    if args.limit:
        pairs = pairs[:args.limit]
    print(f"Verification queue: {len(pairs)} pairs (PID, video)")
    counts = {"ACEITO": 0, "NO_TARGET": 0, "AGUARDANDO_JANELA": 0,
              "SEM_GALERIA": 0, "SEM_JANELA": 0, "SEM_FRAMES": 0,
              "ERRO": 0}
    mark = {"t": None, "done": 0}

    def progress(done, pid, vid, result, max_sim):
        counts[result] = counts.get(result, 0) + 1
        if mark["t"] is None:
            mark["t"] = time.monotonic()
            mark["done"] = done
        elapsed = time.monotonic() - mark["t"]
        measured = done - mark["done"]
        rate = measured / elapsed if elapsed > 0 and measured else 0
        eta_h = (len(pairs) - done) / rate / 3600 if rate > 0 else 0
        pace = f"{rate * 3600:.0f} pairs/h, ETA {eta_h:.1f}h" if rate \
            else "measuring pace"
        print(f"[{done}/{len(pairs)}] {pid}|{vid}: {result} "
              f"(max_sim={max_sim:.3f}) | "
              f"session: {counts['ACEITO']} accepted, "
              f"{counts['NO_TARGET']} no_target | {pace}")

    pending = []
    no_gallery = 0
    done = 0
    for pid, vid, dur in pairs:
        if pid not in index:
            entry = {"status": "SEM_GALERIA", "ts": now_ts()}
            ckpt3[f"{pid}|{vid}"] = entry
            append_checkpoint(args.checkpoint, f"{pid}|{vid}", entry)
            no_gallery += 1
            continue
        pending.append((pid, vid, dur))
    print(f"{no_gallery} SEM_GALERIA pairs recorded; "
          f"{len(pending)} pairs to verify")
    pairs = pending

    if not pending:
        compact_checkpoint(args.checkpoint)
        print("Nothing to verify in this pass")
        return 0

    gpus = [int(g) for g in str(args.gpu_ids).split(",") if g != ""] or [0]

    def task(pid, vid, dur):
        done_windows = ckpt3.get(f"{pid}|{vid}", {}).get("janelas", {})
        return (pid, vid, dur, done_windows,
                exhausted_windows(ckpt2, vid, dur))

    if args.workers <= 1:
        app = get_face_app(args.det_size, gpu_id=gpus[0],
                           ort_threads=args.ort_threads,
                           lean_arena=args.lean_arena,
                           require_cuda=not args.allow_cpu)
        for pid, vid, dur in pending:
            _, _, _, done_windows, exhausted = task(pid, vid, dur)
            try:
                result, dw, max_sim, demand_pos = process_pair(
                    app, np.asarray(gallery[index[pid]], dtype=np.float32),
                    pid, vid, dur, videos_v1_dirs, args.videos_dir,
                    args.output_dir, done_windows, exhausted)
                error = None
            except Exception as e:
                result, dw, max_sim, demand_pos = \
                    "ERRO", done_windows, 0.0, None
                error = f"{type(e).__name__}: {e}"[:300]
                if is_cuda_fatal(error):
                    compact_checkpoint(args.checkpoint)
                    raise SystemExit(f"CUDA failure on {pid}|{vid}, pair not "
                                     f"recorded; check the GPU and restart:"
                                     f"\n{error}")
            record_result(args, ckpt3, pid, vid, result, dw,
                          max_sim, demand_pos, error)
            done += 1
            progress(done, pid, vid, result, max_sim)
            if done % args.compact_every == 0:
                compact_checkpoint(args.checkpoint)
    else:
        import multiprocessing
        ctx = multiprocessing.get_context("spawn")
        wq = ctx.Queue(maxsize=args.workers * 8)
        rq = ctx.Queue()
        procs = []
        for i in range(args.workers):
            cfg = {"det_size": args.det_size, "gpu_id": gpus[i % len(gpus)],
                   "ort_threads": args.ort_threads,
                   "lean_arena": args.lean_arena,
                   "gallery": args.gallery,
                   "gallery_index": args.gallery_index,
                   "videos_v1_dirs": videos_v1_dirs,
                   "videos_dir": args.videos_dir,
                   "output_dir": args.output_dir,
                   "require_cuda": not args.allow_cpu}
            procs.append(ctx.Process(target=verify_worker,
                                     args=(wq, rq, cfg), daemon=True))
        for p in procs:
            p.start()
        register_workers(procs)
        print(f"{len(procs)} workers on GPUs "
              f"{[gpus[i % len(gpus)] for i in range(args.workers)]}")
        feeder = threading.Thread(
            target=feed_queue, args=(wq, pending, task, len(procs)),
            daemon=True)
        feeder.start()
        remaining = len(pending)
        while remaining > 0:
            try:
                res = rq.get(timeout=300)
            except queue.Empty:
                if not any(p.is_alive() for p in procs):
                    print(f"WARNING: all workers died with "
                          f"{remaining} pairs in the queue; the next pass "
                          f"resumes them")
                    drain_queue(wq, feeder)
                    break
                continue
            pid, vid, result, dw, max_sim, demand_pos, error = res
            if is_cuda_fatal(error):
                drain_queue(wq, feeder)
                shutdown_workers(procs)
                clear_workers()
                compact_checkpoint(args.checkpoint)
                raise SystemExit(f"CUDA failure on {pid}|{vid}, pair not "
                                 f"recorded; check the GPU and restart:"
                                 f"\n{error}")
            record_result(args, ckpt3, pid, vid, result, dw,
                          max_sim, demand_pos, error)
            remaining -= 1
            done += 1
            progress(done, pid, vid, result, max_sim)
            if done % args.compact_every == 0:
                compact_checkpoint(args.checkpoint)
        shutdown_workers(procs)
        clear_workers()

    compact_checkpoint(args.checkpoint)
    ckpt3 = load_checkpoint(args.checkpoint)
    accepted = sum(1 for v in ckpt3.values() if v.get("status") == "ACEITO")
    nt = sum(1 for v in ckpt3.values() if v.get("status") == "NO_TARGET")
    aud = sum(1 for v in ckpt3.values() if v.get("auditar"))
    print(f"\nVerification: {accepted} ACEITO, {nt} NO_TARGET "
          f"({aud} flagged for audit)")
    return done