import glob
import os
import random
import shutil
import subprocess
import sys
import time
import zlib

from common import (BLOCKED_PATTERNS, DOWNLOAD_TIMEOUT, JOURNAL_MAX,
                    LIVE_PATTERNS, PERMANENT_PATTERNS, WINDOW_DUR,
                    append_checkpoint, compact_checkpoint, env_bin,
                    index_phase1, index_pids_by_video, journal_is_large,
                    json_lock, load_checkpoint, load_json, load_proxies,
                    now_ts, run_group, should_requeue, window_positions)


def clean_stderr(stderr):
    return "\n".join(
        l for l in stderr.splitlines()
        if not l.startswith("[proxychains]")
        and "libproxychains4.so" not in l)


def error_summary(stderr):
    cleaned = clean_stderr(stderr)
    lines = [l for l in cleaned.splitlines() if l.startswith("ERROR:")]
    return lines[-1][:300] if lines else cleaned[-300:]


def classify_error(stderr):
    s = clean_stderr(stderr).lower()
    for p in PERMANENT_PATTERNS:
        if p in s:
            return "PERMANENT"
    for p in LIVE_PATTERNS:
        if p in s:
            return "LIVE"
    if "video is available in" in s:
        return "GEO"
    for p in BLOCKED_PATTERNS:
        if p in s:
            return "BLOCKED"
    if "timed out" in s or "connection" in s or "network" in s or \
            "proxy" in s or "unable to download" in s:
        return "INFRA"
    return "FAIL"


def yt_dlp_bin():
    return env_bin("yt-dlp")


def remove_partials(dest):
    final = dest + ".part.mp4"
    leftovers = glob.glob(final + ".part*") + glob.glob(dest + ".part.f*")
    for leftover in leftovers:
        if leftover == final:
            continue
        try:
            os.remove(leftover)
        except OSError:
            pass


def download_window(video_id, pos, duration, out_dir, proxy, pot_url, pc_bin,
                    timeout=DOWNLOAD_TIMEOUT):
    os.makedirs(out_dir, exist_ok=True)
    dest = os.path.join(out_dir, f"janela_{pos}.mp4")
    if os.path.exists(dest):
        return "OK", ""
    cmd = [yt_dlp_bin(), "--no-playlist",
           "-f", "bv*[height<=720]+ba/b[height<=720]/b",
           "--merge-output-format", "mp4",
           "-o", dest + ".part.mp4",
           "--extractor-args",
           "youtubepot-bgutilscript:script_path=/nonexistent.js",
           f"https://www.youtube.com/watch?v={video_id}"]
    env_dir = os.path.dirname(sys.executable)
    if os.path.exists(os.path.join(env_dir, "ffmpeg")):
        cmd += ["--ffmpeg-location", env_dir]
    if pot_url:
        cmd += ["--extractor-args",
                f"youtubepot-bgutilhttp:base_url={pot_url}"]
    pc_conf = proxy.get("pc_conf", "")
    if pc_conf and os.path.exists(pc_conf) and os.path.exists(pc_bin):
        cmd = [pc_bin, "-f", pc_conf] + cmd
    elif proxy.get("url"):
        cmd += ["--proxy", proxy["url"]]
    if pos != "full":
        start = int(duration * int(pos) / 100)
        end = min(int(duration), start + WINDOW_DUR)
        cmd += ["--download-sections", f"*{start}-{end}"]
    cmd += ["--downloader-args", "ffmpeg:-threads 2",
            "--downloader-args", "ffmpeg_i:-threads 2"]
    try:
        r = run_group(cmd, timeout=timeout)
    finally:
        remove_partials(dest)
    partial = dest + ".part.mp4"
    if r.returncode == 0 and os.path.exists(partial):
        if os.path.getsize(partial) > 10240:
            os.replace(partial, dest)
            return "OK", ""
        os.remove(partial)
        return "FAIL", "empty or truncated file after download"
    return classify_error(r.stderr), error_summary(r.stderr)


def download_with_rotation(video_id, pos, duration, out_dir, proxies,
                           pot_url, pc_bin, attempts=3, pause=5,
                           preferred=None, timeout=DOWNLOAD_TIMEOUT):
    pref_name = preferred["name"] if preferred else None
    others = [p for p in proxies if p["name"] != pref_name]
    random.shuffle(others)
    candidates = ([preferred] if preferred else []) + others
    candidates = candidates[:max(1, attempts)]
    status, error, name = "FAIL", "", candidates[0]["name"]
    for i, proxy in enumerate(candidates):
        name = proxy["name"]
        try:
            status, error = download_window(video_id, pos, duration, out_dir,
                                            proxy, pot_url, pc_bin, timeout)
        except subprocess.TimeoutExpired:
            status, error = "INFRA", "timeout"
        if status == "GEO" and name != "direto":
            print(f"  {video_id} geo-blocked via {name}, "
                  f"trying direct connection (BR)")
            name = "direto"
            try:
                status, error = download_window(
                    video_id, pos, duration, out_dir,
                    {"name": "direto", "url": ""}, pot_url, pc_bin, timeout)
            except subprocess.TimeoutExpired:
                status, error = "INFRA", "timeout"
            return status, error, name
        if status not in ("BLOCKED", "INFRA"):
            return status, error, name
        if i + 1 < len(candidates):
            print(f"  {video_id} {status} via {name}, switching IP "
                  f"({i + 2}/{len(candidates)})")
            time.sleep(pause)
    return status, error, name


def mirror_window(videos_dir, vid, pos, source_pid, pids, dry_run=False):
    source = os.path.join(videos_dir, source_pid, vid, f"janela_{pos}.mp4")
    if not os.path.exists(source):
        return 0
    done = 0
    for pid in pids:
        if pid == source_pid:
            continue
        dest = os.path.join(videos_dir, pid, vid, f"janela_{pos}.mp4")
        if os.path.exists(dest):
            continue
        done += 1
        if dry_run:
            continue
        os.makedirs(os.path.dirname(dest), exist_ok=True)
        tmp = dest + f".tmp{os.getpid()}"
        try:
            os.link(source, tmp)
        except OSError:
            shutil.copyfile(source, tmp)
        os.replace(tmp, dest)
    return done


def build_download_queue(phase1_idx, ckpt2, legacy_downloaded, legacy_status,
                         demand):
    queue = []
    seen = set()
    dead = []
    for vid, pos in demand.items():
        key = f"{vid}|{pos}"
        entry = ckpt2.get(key)
        if entry is not None and not should_requeue(entry):
            dead.append((vid, pos))
            continue
        if vid not in phase1_idx:
            dead.append((vid, pos))
            continue
        pid, dur = phase1_idx[vid]
        queue.append((pid, vid, pos, dur))
        seen.add(vid)
    for vid, (pid, dur) in phase1_idx.items():
        if vid in seen:
            continue
        ld = legacy_downloaded.get(vid)
        if ld and ld.get("on_disk"):
            continue
        if legacy_status.get(vid, {}).get("status") == "PERMANENT":
            continue
        pos = window_positions(dur)[0]
        entry = ckpt2.get(f"{vid}|{pos}")
        if entry is not None and not should_requeue(entry):
            continue
        queue.append((pid, vid, pos, dur))
        seen.add(vid)
    return queue, dead


def cmd_download(args):
    phase1 = load_json(args.phase1, {})
    phase1_idx = index_phase1(phase1)
    pids_by_video = index_pids_by_video(phase1)
    del phase1
    legacy_downloaded = load_json(args.legacy_downloaded, {})
    legacy_status = load_json(args.legacy_status, {})
    proxies = load_proxies(args.proxies)
    preferred = None
    if args.proxy:
        matches = [p for p in proxies if p["name"] == args.proxy]
        preferred = matches[0] if matches else {"name": "manual",
                                                "url": args.proxy}
        if not matches:
            proxies = [preferred] + proxies
    if not proxies:
        proxies = [{"name": "direto", "url": ""}]
    pc_dir = os.path.join(os.path.dirname(args.proxies), "proxychains")
    for p in proxies:
        p["pc_conf"] = os.path.join(pc_dir, f"{p['name']}.conf")
    pc_bin = os.path.expanduser(args.proxychains_bin)
    cooldown = args.cooldown
    while True:
        demand = load_json(args.demand, {})
        ckpt2 = load_checkpoint(args.checkpoint)
        queue, dead = build_download_queue(
            phase1_idx, ckpt2, legacy_downloaded, legacy_status, demand)
        if dead:
            def clear_dead(d):
                for v, p in dead:
                    if str(d.get(v)) == str(p):
                        del d[v]
            json_lock(args.demand, clear_dead)
            print(f"Demand: {len(dead)} requests closed "
                  f"(window already downloaded or no retry possible)")
        if args.shard:
            i, ntot = map(int, args.shard.split("/"))
            queue = [item for item in queue
                     if zlib.crc32(item[1].encode()) % ntot == i]
        if args.limit:
            queue = queue[:args.limit]
        if not queue:
            if not args.loop:
                break
            time.sleep(30)
            continue
        print(f"Download queue: {len(queue)} windows")
        for pid, vid, pos, dur in queue:
            key = f"{vid}|{pos}"
            out_dir = os.path.join(args.videos_dir, pid, vid)
            status, error, proxy_name = download_with_rotation(
                vid, pos, dur, out_dir, proxies, args.pot_url, pc_bin,
                attempts=args.proxy_retries, pause=args.throttle,
                preferred=preferred, timeout=args.timeout)
            previous = ckpt2.get(key, {})
            entry = {
                "status": status,
                "pid": pid,
                "proxy": proxy_name,
                "tentativas": previous.get("tentativas", 0) + 1,
                "erro": error,
                "ts": now_ts(),
            }
            ckpt2[key] = entry
            append_checkpoint(args.checkpoint, key, entry)
            print(f"  {vid} window {pos} [{proxy_name}]: {status}")
            if status == "OK" and vid in pids_by_video:
                n = mirror_window(args.videos_dir, vid, pos, pid,
                                  pids_by_video[vid])
                if n:
                    print(f"    mirrored to {n} other PID(s)")
            if status == "BLOCKED":
                cooldown = min(cooldown * 2, 600)
                print(f"    cooldown {cooldown}s")
                time.sleep(cooldown)
            else:
                cooldown = args.cooldown
                time.sleep(args.throttle)
            if status == "OK" or not should_requeue(entry):
                def remove_demand(d):
                    if str(d.get(vid)) == str(pos):
                        del d[vid]
                json_lock(args.demand, remove_demand)
        if journal_is_large(args.checkpoint, args.compact_after):
            n = compact_checkpoint(args.checkpoint)
            if n:
                print(f"Checkpoint 2 compacted ({n} journal records)")
        if not args.loop:
            break
    compact_checkpoint(args.checkpoint)
    ckpt2 = load_checkpoint(args.checkpoint)
    ok = sum(1 for v in ckpt2.values() if v.get("status") == "OK")
    print(f"Download: {ok}/{len(ckpt2)} windows OK")


def cmd_mirror(args):
    phase1 = load_json(args.phase1, {})
    pids_by_video = index_pids_by_video(phase1)
    del phase1
    ckpt2 = load_checkpoint(args.checkpoint)
    total = done = videos = 0
    missing = 0
    for key, entry in ckpt2.items():
        if entry.get("status") != "OK":
            continue
        vid, pos = key.split("|", 1)
        pids = pids_by_video.get(vid)
        if not pids:
            continue
        source = entry.get("pid")
        if not source:
            continue
        path = os.path.join(args.videos_dir, source, vid,
                            f"janela_{pos}.mp4")
        if not os.path.exists(path):
            missing += 1
            continue
        n = mirror_window(args.videos_dir, vid, pos, source, pids,
                          dry_run=args.dry_run)
        total += 1
        if n:
            done += n
            videos += 1
        if total % 500 == 0:
            print(f"  {total} windows checked, {done} mirrored")
    mode = "would be mirrored" if args.dry_run else "mirrored"
    print(f"Multi-candidate video windows checked: {total}")
    print(f"Copies {mode}: {done} (in {videos} windows)")
    if missing:
        print(f"OK windows in checkpoint without file on disk: {missing}")