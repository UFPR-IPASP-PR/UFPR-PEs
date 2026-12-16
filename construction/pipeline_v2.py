import argparse
import glob
import json
import os
import re
import subprocess
import sys
import time

import numpy as np

from common import (BASE_V3, CS_SELECT, CS_THRESHOLD, DOWNLOAD_TIMEOUT,
                    GALLERY_MODULES, JOURNAL_MAX, MAX_ATTEMPTS,
                    MIN_ACCEPT_FRAMES, ORT_THREADS, VERIFY_WAIT,
                    VERIFY_WAIT_MAX, VIDEOS_V1, append_checkpoint,
                    compact_checkpoint, env_bin, exhausted_windows,
                    ffprobe_duration, get_face_app, index_phase1,
                    index_pids_by_video, install_signal_handlers,
                    journal_is_large, journal_path, json_lock, largest_face,
                    load_checkpoint, load_json, load_proxies, now_ts,
                    run_group, save_json, save_npy, should_requeue,
                    shutdown_workers, window_exhausted, window_positions)

from download import (build_download_queue, classify_error, cmd_download,
                      cmd_mirror, download_window, download_with_rotation,
                      error_summary, mirror_window, remove_partials)
from verify import (build_verify_queue, cmd_verify, extract_frames,
                    extract_to_dir, legacy_video_path, process_pair,
                    resolve_window, verify_frames, verify_worker)


def cmd_gallery(args):
    import cv2
    app = get_face_app(args.det_size, gpu_id=args.gpu,
                       modules=GALLERY_MODULES)
    index = load_json(args.index, {})
    if os.path.exists(args.out) and index:
        embs = list(np.load(args.out))
    else:
        embs = []
        index = {}
    files = sorted(glob.glob(os.path.join(args.gallery_dir, "*")))
    rx = re.compile(args.pid_regex)
    pending = []
    for a in files:
        m = rx.search(os.path.basename(a))
        if m and m.group(1) not in index:
            pending.append((m.group(1), a))
    print(f"Gallery: {len(files)} files, {len(index)} already processed, "
          f"{len(pending)} pending")
    no_face = []
    for i, (pid, path) in enumerate(pending):
        img = cv2.imread(path)
        if img is None:
            no_face.append(pid)
            continue
        faces = app.get(img)
        face = largest_face(faces)
        if face is None:
            no_face.append(pid)
            continue
        emb = face.normed_embedding.astype(np.float32)
        index[pid] = len(embs)
        embs.append(emb)
        if (i + 1) % args.save_every == 0:
            save_npy(args.out, np.stack(embs))
            save_json(args.index, index)
            print(f"  [{i + 1}/{len(pending)}] checkpoint saved")
    if embs:
        save_npy(args.out, np.stack(embs))
    save_json(args.index, index)
    if no_face:
        save_json(args.no_face, no_face)
    print(f"Done: {len(index)} PIDs with embedding, "
          f"{len(no_face)} with no face detected")


def tmux(*cmd):
    subprocess.run(["tmux"] + list(cmd), check=False)


def cmd_orchestrate(args):
    proxies = load_proxies(args.proxies)
    session = args.session
    here = os.path.abspath(__file__)
    py = sys.executable
    tmux_windows = []
    gpus = [g for g in str(args.gpu_ids).split(",") if g != ""] or ["0"]
    if not args.no_verify:
        tmux_windows.append((
            "verify_legacy",
            f"{py} {here} verify --legacy-only --loop "
            f"--workers {args.verify_workers} --gpu-ids {gpus[0]} "
            f"--ort-threads {args.ort_threads} --with-window-only "
            f"--videos-v1 {args.videos_v1}"))
        tmux_windows.append((
            "verify_new",
            f"{py} {here} verify --new-only --loop "
            f"--workers {args.verify_workers} --gpu-ids {gpus[0]} "
            f"--ort-threads {args.ort_threads} --with-window-only "
            f"--videos-v1 {args.videos_v1}"))
    dl_files = "".join(f" --{flag} {value}" for flag, value in (
        ("phase1", args.phase1), ("checkpoint", args.checkpoint),
        ("demand", args.demand)) if value)
    for i, p in enumerate(proxies):
        tmux_windows.append((f"dl_{p['name']}",
                             f"{py} {here} download --proxy {p['name']} "
                             f"--shard {i}/{len(proxies)} "
                             f"--proxy-retries {args.proxy_retries} --loop"
                             f"{dl_files}"))
    if not tmux_windows:
        print("Nothing to orchestrate (no proxies and --no-verify)")
        return
    tmux("kill-session", "-t", session)
    for i, (name, cmd) in enumerate(tmux_windows):
        if i == 0:
            tmux("new-session", "-d", "-s", session, "-n", name)
        else:
            tmux("new-window", "-t", session, "-n", name)
        tmux("send-keys", "-t", f"{session}:{name}", cmd, "Enter")
    verifiers = 0 if args.no_verify else 2
    print(f"tmux session '{session}' created: {verifiers} verifiers + "
          f"{len(proxies)} download workers")
    print(f"Follow with: tmux attach -t {session}")


def cmd_report(args):
    phase1 = load_json(args.phase1, {})
    ckpt2 = load_checkpoint(args.ckpt2)
    ckpt3 = load_checkpoint(args.ckpt3)
    legacy_processed = load_json(args.legacy_processed, {})
    report = {}
    for pid, entry in phase1.items():
        videos = [v["video_id"] for v in entry.get("top", [])]
        states = {}
        for vid in videos:
            key = f"{pid}|{vid}"
            if key in ckpt3:
                states[vid] = ckpt3[key].get("status", "PENDING")
            elif key in legacy_processed:
                states[vid] = "LEGACY_PROCESSED"
            else:
                states[vid] = "PENDING"
        report[pid] = {
            "n_videos": len(videos),
            "accepted": sum(1 for s in states.values() if s == "ACEITO"),
            "no_target": sum(1 for s in states.values() if s == "NO_TARGET"),
            "error": sum(1 for s in states.values() if s == "ERRO"),
            "legacy_processed": sum(1 for s in states.values()
                                    if s == "LEGACY_PROCESSED"),
            "pending": sum(1 for s in states.values()
                           if s in ("PENDING", "AGUARDANDO_JANELA")),
            "no_window": sum(1 for s in states.values()
                             if s == "SEM_JANELA"),
            "no_frames": sum(1 for s in states.values()
                             if s == "SEM_FRAMES"),
        }
    total = lambda field: sum(r[field] for r in report.values())
    summary = {
        "candidates": len(report),
        "with_accept": sum(1 for r in report.values() if r["accepted"]),
        "pairs_total": total("n_videos"),
        "pairs_accepted": total("accepted"),
        "pairs_no_target": total("no_target"),
        "pairs_error": total("error"),
        "pairs_error_at_cap": sum(
            1 for v in ckpt3.values()
            if v.get("status") == "ERRO"
            and v.get("tentativas", 0) >= MAX_ATTEMPTS),
        "pairs_legacy": total("legacy_processed"),
        "verify_queue": total("pending"),
        "pairs_no_window": total("no_window"),
        "pairs_no_frames": total("no_frames"),
        "awaiting_download": sum(1 for v in ckpt3.values()
                                 if v.get("status") == "AGUARDANDO_JANELA"),
        "downloads_ok": sum(1 for v in ckpt2.values()
                            if v.get("status") == "OK"),
        "pairs_verified": len(ckpt3),
        "ts": now_ts(),
    }
    save_json(args.out, {"summary": summary, "per_candidate": report})
    print(json.dumps(summary, indent=1, ensure_ascii=False))


def main():
    parser = argparse.ArgumentParser(
        description="UFPR-PEs pipeline v2: gallery, download, "
                    "verification and orchestration")
    sub = parser.add_subparsers(dest="cmd", required=True)

    g = sub.add_parser("gallery")
    g.add_argument("--gallery-dir", default=f"{BASE_V3}/image_gallery")
    g.add_argument("--out", default="../embeddings/gallery_r100.npy")
    g.add_argument("--index", default="../embeddings/gallery_r100_index.json")
    g.add_argument("--no-face", default="../embeddings/gallery_sem_face.json")
    g.add_argument("--pid-regex", default=r"^(\d+)")
    g.add_argument("--det-size", type=int, default=640)
    g.add_argument("--save-every", type=int, default=500)
    g.add_argument("--gpu", type=int, default=0)
    g.set_defaults(func=cmd_gallery)

    d = sub.add_parser("download")
    d.add_argument("--phase1",
                   default="../checkpoints/checkpoint_fase1_busca.json")
    d.add_argument("--checkpoint",
                   default="../checkpoints/checkpoint_fase2_download.json")
    d.add_argument("--legacy-downloaded",
                   default="../legacy/legacy_downloaded.json")
    d.add_argument("--legacy-status",
                   default="../legacy/legacy_video_status.json")
    d.add_argument("--proxies", default="../infra/proxies.conf")
    d.add_argument("--proxy", default="")
    d.add_argument("--pot-url", default="http://127.0.0.1:4416")
    d.add_argument("--proxychains-bin", default="~/.local/bin/proxychains4")
    d.add_argument("--videos-dir", default=f"{BASE_V3}/videos")
    d.add_argument("--demand", default="../checkpoints/demanda_janelas.json")
    d.add_argument("--throttle", type=float, default=5)
    d.add_argument("--cooldown", type=float, default=30)
    d.add_argument("--proxy-retries", type=int, default=3,
                   help="on BLOCKED/INFRA, how many distinct exit IPs to try "
                        "before marking the window")
    d.add_argument("--limit", type=int, default=0)
    d.add_argument("--shard", default="",
                   help="i/n: process only slice i of the queue (prevents "
                        "concurrent workers from downloading the same video)")
    d.add_argument("--timeout", type=float, default=DOWNLOAD_TIMEOUT,
                   help="seconds per download attempt before killing the "
                        "process group and switching proxy")
    d.add_argument("--loop", action="store_true")
    d.add_argument("--compact-after", type=int, default=JOURNAL_MAX,
                   help="size in bytes of the .jsonl journal that triggers "
                        "compaction of checkpoint 2")
    d.set_defaults(func=cmd_download)

    v = sub.add_parser("verify")
    v.add_argument("--phase1",
                   default="../checkpoints/checkpoint_fase1_busca.json")
    v.add_argument("--checkpoint",
                   default="../checkpoints/checkpoint_fase3_verificacao.json")
    v.add_argument("--legacy-processed",
                   default="../legacy/legacy_processed.json")
    v.add_argument("--gallery", default="../embeddings/gallery_r100.npy")
    v.add_argument("--gallery-index",
                   default="../embeddings/gallery_r100_index.json")
    v.add_argument("--videos-v1", default=VIDEOS_V1,
                   help="v1 video folders, comma-separated")
    v.add_argument("--videos-dir", default=f"{BASE_V3}/videos")
    v.add_argument("--output-dir", default=f"{BASE_V3}/frames")
    v.add_argument("--demand", default="../checkpoints/demanda_janelas.json")
    v.add_argument("--ckpt2",
                   default="../checkpoints/checkpoint_fase2_download.json")
    v.add_argument("--det-size", type=int, default=640)
    v.add_argument("--limit", type=int, default=0)
    v.add_argument("--legacy-only", action="store_true")
    v.add_argument("--new-only", action="store_true",
                   help="complement of --legacy-only: only pairs with no v1 "
                        "video on disk (windows downloaded by phase 2)")
    v.add_argument("--with-window-only", action="store_true",
                   help="process only pairs whose window is already on disk; "
                        "avoids scanning tens of thousands of empty paths")
    v.add_argument("--workers", type=int, default=1,
                   help="parallel verification processes on the GPU")
    v.add_argument("--gpu-ids", default="0",
                   help="GPUs used by the workers, round-robin (e.g. 0,1)")
    v.add_argument("--ort-threads", type=int, default=ORT_THREADS,
                   help="intra-op threads per onnxruntime session")
    v.add_argument("--allow-cpu", action="store_true",
                   help="allow onnxruntime to run on CPU; without it, verify "
                        "aborts when CUDAExecutionProvider fails to load, "
                        "instead of silently running ~50x slower")
    v.add_argument("--lean-arena", action="store_true",
                   help="arena_extend_strategy=kSameAsRequested; saves "
                        "VRAM at the cost of speed")
    v.add_argument("--shuffle", type=int, default=0,
                   help="seed to shuffle the queue; use different seeds "
                        "in concurrent verify processes")
    v.add_argument("--compact-every", type=int, default=2000,
                   help="pairs between compactions of the checkpoint 3 "
                        "journal")
    v.add_argument("--loop", action="store_true")
    v.set_defaults(func=cmd_verify)

    o = sub.add_parser("orchestrate")
    o.add_argument("--proxies", default="../infra/proxies.conf")
    o.add_argument("--session", default="pipelinev2")
    o.add_argument("--no-verify", action="store_true",
                   help="download workers only (verify runs separately)")
    o.add_argument("--gpu-ids", default="0",
                   help="GPU for the legacy verify and the new-videos verify")
    o.add_argument("--videos-v1", default=VIDEOS_V1,
                   help="passed to both verifiers; it is what separates "
                        "the legacy queue from the new-videos queue")
    o.add_argument("--verify-workers", type=int, default=1,
                   help="GPU workers in EACH of the two verifiers; each "
                        "worker takes ~2-3 GB of VRAM and the GPUs are "
                        "shared, so check nvidia-smi before raising this "
                        "number")
    o.add_argument("--ort-threads", type=int, default=2,
                   help="intra-op threads per verify worker")
    o.add_argument("--proxy-retries", type=int, default=3,
                   help="passed to each download worker; 1 keeps strict "
                        "isolation of 1 worker per exit IP")
    o.add_argument("--phase1", default="",
                   help="passed to each download worker (e.g. the round-2 "
                        "checkpoint_fase1_busca_r2.json)")
    o.add_argument("--checkpoint", default="",
                   help="passed to each download worker")
    o.add_argument("--demand", default="",
                   help="passed to each download worker")
    o.set_defaults(func=cmd_orchestrate)

    e = sub.add_parser("mirror")
    e.add_argument("--phase1",
                   default="../checkpoints/checkpoint_fase1_busca.json")
    e.add_argument("--checkpoint",
                   default="../checkpoints/checkpoint_fase2_download.json")
    e.add_argument("--videos-dir", default=f"{BASE_V3}/videos")
    e.add_argument("--dry-run", action="store_true")
    e.set_defaults(func=cmd_mirror)

    r = sub.add_parser("report")
    r.add_argument("--phase1",
                   default="../checkpoints/checkpoint_fase1_busca.json")
    r.add_argument("--ckpt2",
                   default="../checkpoints/checkpoint_fase2_download.json")
    r.add_argument("--ckpt3",
                   default="../checkpoints/checkpoint_fase3_verificacao.json")
    r.add_argument("--out",
                   default="../checkpoints/checkpoint_fase4_relatorio.json")
    r.add_argument("--legacy-processed",
                   default="../legacy/legacy_processed.json")
    r.set_defaults(func=cmd_report)

    args = parser.parse_args()
    install_signal_handlers()
    if args.cmd == "verify" and getattr(args, "loop", False):
        wait = VERIFY_WAIT
        while True:
            if args.func(args):
                wait = VERIFY_WAIT
            else:
                wait = min(wait * 2, VERIFY_WAIT_MAX)
                print(f"Next pass in {wait:.0f}s", flush=True)
            time.sleep(wait)
    else:
        args.func(args)


if __name__ == "__main__":
    main()