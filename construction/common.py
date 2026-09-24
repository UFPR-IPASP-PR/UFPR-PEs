import fcntl
import json
import os
import shutil
import signal
import subprocess
import sys
import time
import warnings

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

import numpy as np

warnings.filterwarnings("ignore", category=FutureWarning, module="insightface")

WINDOW_PCTS = [10, 30, 50, 70, 85]
WINDOW_DUR = 30
SHORT_VIDEO = 90
MAX_WINDOWS = 5
CS_THRESHOLD = 0.20
CS_SELECT = 0.25
MIN_ACCEPT_FRAMES = 3
AUDIT_MIN = 0.15
AUDIT_MAX = 0.20
EXTRACTION_FPS = 2
ORT_THREADS = 4
VERIFY_MODULES = ("detection", "recognition")
GALLERY_MODULES = ("detection", "recognition")
JOURNAL_MAX = 4_000_000
VIDEOS_V1 = "/nobackup3/face_rec_pep/UFPR_PEs/dataset_v3/videos_legado"
BASE_V3 = "/nobackup3/face_rec_pep/UFPR_PEs/dataset_v3"

BLOCKED_PATTERNS = ["sign in to confirm", "http error 403",
                    "http error 429", "too many requests",
                    "confirm you are not a bot", "vpn/proxy detected",
                    "blocked it in your country"]
PERMANENT_PATTERNS = ["private video", "video unavailable", "removed",
                      "account associated", "terminated", "copyright",
                      "age-restricted",
                      "this video is not available",
                      "this video is unavailable"]
LIVE_PATTERNS = ["this live event will begin", "premieres in",
                 "premiere will begin"]
TERMINAL_STATUSES = ("OK", "PERMANENT", "BLOCKED", "GEO")
TERMINAL_VERIFY_STATUSES = ("ACEITO", "NO_TARGET", "SEM_GALERIA",
                            "SEM_JANELA", "SEM_FRAMES")
MAX_ATTEMPTS = 10
MAX_ATTEMPTS_LIVE = 5
DOWNLOAD_TIMEOUT = 300
VERIFY_WAIT = 60
VERIFY_WAIT_MAX = 900
LIVE_WAIT_H = 24
TS_FMT = "%Y-%m-%dT%H:%M:%S"


def now_ts():
    return time.strftime(TS_FMT)


def load_json(path, default):
    if os.path.exists(path):
        with open(path) as f:
            return json.load(f)
    return default


def save_json(path, data):
    tmp = f"{path}.tmp{os.getpid()}"
    with open(tmp, "w") as f:
        json.dump(data, f, ensure_ascii=False, indent=1)
    os.replace(tmp, path)


def json_lock(path, fn):
    with open(path + ".lock", "w") as lock_file:
        fcntl.flock(lock_file, fcntl.LOCK_EX)
        data = load_json(path, {})
        fn(data)
        save_json(path, data)


def journal_path(path):
    return os.path.splitext(path)[0] + ".jsonl"


def _apply_journal(fh, data):
    n = 0
    for line in fh:
        line = line.strip()
        if not line:
            continue
        try:
            record = json.loads(line)
        except ValueError:
            continue
        data[record["k"]] = record["v"]
        n += 1
    return n


def load_checkpoint(path):
    data = load_json(path, {})
    journal = journal_path(path)
    if not os.path.exists(journal):
        return data
    with open(journal) as f:
        fcntl.flock(f, fcntl.LOCK_SH)
        _apply_journal(f, data)
    return data


def append_checkpoint(path, key, entry):
    line = json.dumps({"k": key, "v": entry}, ensure_ascii=False)
    with open(journal_path(path), "a") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        f.write(line + "\n")
        f.flush()
        os.fsync(f.fileno())


def compact_checkpoint(path):
    journal = journal_path(path)
    if not os.path.exists(journal) or os.path.getsize(journal) == 0:
        return 0
    with open(journal, "a+") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        f.seek(0)
        data = load_json(path, {})
        n = _apply_journal(f, data)
        if n:
            save_json(path, data)
            f.truncate(0)
    return n


def journal_is_large(path, limit):
    journal = journal_path(path)
    return os.path.exists(journal) and os.path.getsize(journal) >= limit


def save_npy(path, arr):
    tmp = path + ".tmp.npy"
    np.save(tmp, arr)
    os.replace(tmp, path)


_CURRENT_GROUP = None
_CURRENT_WORKERS = []


def register_workers(procs):
    _CURRENT_WORKERS.extend(procs)


def clear_workers():
    _CURRENT_WORKERS.clear()


def run_group(cmd, timeout, **kwargs):
    global _CURRENT_GROUP
    proc = subprocess.Popen(cmd, start_new_session=True,
                            stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                            text=True, **kwargs)
    _CURRENT_GROUP = proc
    try:
        try:
            out, err = proc.communicate(timeout=timeout)
        except subprocess.TimeoutExpired:
            kill_group(proc)
            try:
                out, err = proc.communicate(timeout=30)
            except subprocess.TimeoutExpired:
                out, err = "", ""
            raise subprocess.TimeoutExpired(cmd, timeout, output=out,
                                            stderr=err)
    finally:
        _CURRENT_GROUP = None
    return subprocess.CompletedProcess(cmd, proc.returncode, out, err)


def kill_group(proc):
    try:
        os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
    except (ProcessLookupError, PermissionError):
        return
    for _ in range(20):
        if proc.poll() is not None:
            break
        time.sleep(0.5)
    try:
        os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
    except (ProcessLookupError, PermissionError):
        pass


def shutdown_workers(procs, wait=60, terminate_wait=15):
    for p in procs:
        p.join(timeout=wait)
    alive = [p for p in procs if p.is_alive()]
    if not alive:
        return
    print(f"WARNING: {len(alive)} worker(s) still alive after {wait}s; "
          f"terminating to avoid pile-up on the next pass")
    for p in alive:
        p.terminate()
    for p in alive:
        p.join(timeout=terminate_wait)
    for p in alive:
        if p.is_alive():
            p.kill()
            p.join(timeout=terminate_wait)


def kill_group_on_signal(signum, frame):
    proc = _CURRENT_GROUP
    if proc is not None:
        kill_group(proc)
    if _CURRENT_WORKERS:
        shutdown_workers(_CURRENT_WORKERS, wait=0)
    os._exit(1)


def install_signal_handlers():
    for sig in (signal.SIGTERM, signal.SIGINT):
        signal.signal(sig, kill_group_on_signal)


def env_bin(name):
    candidate = os.path.join(os.path.dirname(sys.executable), name)
    if os.path.exists(candidate):
        return candidate
    return shutil.which(name) or name


def load_proxies(path):
    proxies = []
    if os.path.exists(path):
        with open(path) as f:
            for line in f:
                line = line.strip()
                if line and not line.startswith("#") and "|" in line:
                    name, url = line.split("|", 1)
                    proxies.append({"name": name, "url": url})
    return proxies


def ffprobe_duration(path):
    try:
        out = run_group(
            [env_bin("ffprobe"), "-v", "quiet", "-show_entries",
             "format=duration", "-of", "csv=p=0", path], timeout=60)
        return float(out.stdout.strip())
    except (ValueError, subprocess.SubprocessError, OSError):
        return 0.0


def window_positions(duration):
    if duration and duration < SHORT_VIDEO:
        return ["full"]
    return [str(p) for p in WINDOW_PCTS]


def hours_since(ts):
    if not ts:
        return float("inf")
    try:
        return (time.time() - time.mktime(time.strptime(ts, TS_FMT))) / 3600
    except ValueError:
        return float("inf")


def should_requeue(entry):
    status = entry.get("status")
    if status in TERMINAL_STATUSES:
        return False
    attempts = entry.get("tentativas", 0)
    if status == "LIVE":
        return (attempts < MAX_ATTEMPTS_LIVE
                and hours_since(entry.get("ts")) >= LIVE_WAIT_H)
    return attempts < MAX_ATTEMPTS


def window_exhausted(ckpt2, video_id, pos):
    entry = ckpt2.get(f"{video_id}|{pos}")
    if not entry:
        return False
    if entry.get("status") == "OK":
        return False
    return not should_requeue(entry)


def exhausted_windows(ckpt2, vid, dur):
    return tuple(pos for pos in window_positions(dur)[:MAX_WINDOWS]
                 if window_exhausted(ckpt2, vid, pos))


def _limit_ort_threads(intra):
    import onnxruntime as ort
    if getattr(ort, "_limited_threads", None) == intra:
        return
    base = getattr(ort, "_original_session", None) or ort.InferenceSession
    ort._original_session = base

    class LeanSession(base):
        def __init__(self, model_path, sess_options=None, **kwargs):
            so = sess_options or ort.SessionOptions()
            so.intra_op_num_threads = intra
            so.inter_op_num_threads = 1
            super().__init__(model_path, sess_options=so, **kwargs)

    ort.InferenceSession = LeanSession
    ort._limited_threads = intra


def app_providers(app):
    providers = {}
    for name, model in getattr(app, "models", {}).items():
        session = getattr(model, "session", None)
        if session is not None:
            providers[name] = list(session.get_providers())
    return providers


def check_cuda(app, gpu_id):
    providers = app_providers(app)
    if not providers:
        raise RuntimeError(
            "no onnxruntime session visible in FaceAnalysis: cannot confirm "
            "that CUDAExecutionProvider was loaded")
    without_cuda = [n for n, p in providers.items()
                    if "CUDAExecutionProvider" not in p]
    if without_cuda:
        raise RuntimeError(
            f"onnxruntime fell back to CPU on GPU {gpu_id}: models "
            f"{without_cuda} without CUDAExecutionProvider "
            f"(providers={providers}). Check onnxruntime-gpu, CUDA/cuDNN "
            f"and free VRAM in nvidia-smi. To run on CPU on purpose, use "
            f"--allow-cpu.")


def get_face_app(det_size, gpu_id=0, ort_threads=ORT_THREADS,
                 lean_arena=False, modules=VERIFY_MODULES,
                 require_cuda=False):
    _limit_ort_threads(ort_threads)
    from insightface.app import FaceAnalysis
    cuda_opts = {"device_id": gpu_id,
                 "cudnn_conv_algo_search": "HEURISTIC"}
    if lean_arena:
        cuda_opts["arena_extend_strategy"] = "kSameAsRequested"
    kwargs = {"name": "antelopev2",
              "providers": [("CUDAExecutionProvider", cuda_opts), "CPUExecutionProvider"]}
    if modules:
        kwargs["allowed_modules"] = list(modules)
    app = FaceAnalysis(**kwargs)
    app.prepare(ctx_id=gpu_id, det_size=(det_size, det_size))
    if require_cuda:
        check_cuda(app, gpu_id)
    else:
        providers = app_providers(app)
        if any("CUDAExecutionProvider" not in p for p in providers.values()):
            print(f"WARNING: running on CPU (providers={providers})",
                  flush=True)
    return app


def largest_face(faces):
    if not faces:
        return None
    return max(faces, key=lambda f: (f.bbox[2] - f.bbox[0]) *
                                    (f.bbox[3] - f.bbox[1]))


def index_phase1(phase1):
    idx = {}
    for pid, entry in phase1.items():
        for v in entry.get("top", []):
            idx.setdefault(v["video_id"], (pid, v.get("duration", 0)))
    return idx


def index_pids_by_video(phase1):
    idx = {}
    for pid, entry in phase1.items():
        for v in entry.get("top", []):
            idx.setdefault(v["video_id"], []).append(pid)
    return {vid: pids for vid, pids in idx.items() if len(pids) > 1}
