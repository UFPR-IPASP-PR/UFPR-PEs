import csv
import json
import random
from datetime import datetime
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

BASE_DIR = Path(__file__).resolve().parent
DATASET_ROOT = Path("/nobackup3/face_rec_pep/UFPR_PEs/dataset_v3/frames")
GALLERY_ROOT = Path("/nobackup3/face_rec_pep/UFPR_PEs/dataset_v3/image_gallery")
DEMOGRAPHICS_CSV = Path("/nobackup3/face_rec_pep/UFPR_PEs/dataset_v3/csv/politicos_PID_final.csv")
ANNOTATIONS_DIR = BASE_DIR / "annotations"
ASSIGNMENTS_FILE = BASE_DIR / "assignments.json"
INDEX_HTML = BASE_DIR / "index.html"

ANNOTATORS = ["ad", "vf", "pe", "gp", "ls"]
SEED = 42
BATCH_SIZE = 20

SELECTED_DIRNAME = "selected"
DISCARDED_DIRNAME = "discarded"
BBOXES_FILENAME = "bboxes.json"
GALLERY_EXTS = (".jpg", ".jpeg", ".png", ".webp")
IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}

COL_ID = "PID"
COL_BALLOT_NAME = "NM_URNA_CANDIDATO"
COL_FULL_NAME = "NM_CANDIDATO"
COL_STATE = "SG_UF"
COL_MUNICIPALITY = "NM_UE"
COL_OFFICE = "DS_CARGO"
COL_URL = "URL_PERFIL"
COL_YEAR = "ANO_ELEICAO"
COL_RACE = "DS_COR_RACA"

VERIFY_CHECKPOINT = Path("/home/adsouza/pipelineV2/checkpoints/checkpoint_fase3_verificacao.json")
ANNOTATIONS_DIR.mkdir(parents=True, exist_ok=True)

_POLITICIANS = None


class LoginIn(BaseModel):
    annotator: str


class CommitIn(BaseModel):
    annotator: str
    error_paths: list[str] = []


def _clean(row, col):
    return (row.get(col) or "").strip()


def _pid_keys(pid):
    pid = str(pid).strip()
    short = pid.lstrip("0") or "0"
    return [pid] if short == pid else [pid, short]


def load_politicians():
    global _POLITICIANS
    if _POLITICIANS is not None:
        return _POLITICIANS
    table = {}
    if not DEMOGRAPHICS_CSV.is_file():
        print(f"[warning] CSV not found: {DEMOGRAPHICS_CSV}")
        _POLITICIANS = table
        return table
    with DEMOGRAPHICS_CSV.open(newline="", encoding="utf-8") as fh:
        for row in csv.DictReader(fh, delimiter=";"):
            pid = _clean(row, COL_ID)
            if not pid:
                continue
            record = {
                "ballot_name": _clean(row, COL_BALLOT_NAME),
                "full_name": _clean(row, COL_FULL_NAME),
                "state": _clean(row, COL_STATE),
                "municipality": _clean(row, COL_MUNICIPALITY),
                "office": _clean(row, COL_OFFICE),
                "url": _clean(row, COL_URL),
                "year": _clean(row, COL_YEAR),
                "race": _clean(row, COL_RACE),
            }
            for key in _pid_keys(pid):
                table.setdefault(key, []).append(record)
    print(f"[info] {len(table)} keys loaded from CSV")
    _POLITICIANS = table
    return table


def politician_info(pid):
    table = load_politicians()
    records = []
    for key in _pid_keys(pid):
        records = table.get(key, [])
        if records:
            break
    unique = {}
    for r in records:
        key = r["ballot_name"] or r["full_name"]
        if not key:
            continue
        current = unique.get(key)
        if current is None or r["year"] > current["year"]:
            unique[key] = r
    return {
        "records": list(unique.values()),
        "ambiguous": len(unique) > 1,
    }


def list_all_pids():
    return sorted(p.name for p in DATASET_ROOT.iterdir() if p.is_dir())


def annotation_path(pid):
    return ANNOTATIONS_DIR / f"{pid}.json"


def is_done(pid):
    return annotation_path(pid).exists()


_ACCEPTED_PIDS = None


def load_accepted_pids():
    global _ACCEPTED_PIDS
    if _ACCEPTED_PIDS is not None:
        return _ACCEPTED_PIDS
    pids = set()
    if not VERIFY_CHECKPOINT.is_file():
        print(f"[warning] verification checkpoint not found: {VERIFY_CHECKPOINT}")
        _ACCEPTED_PIDS = pids
        return pids
    data = json.loads(VERIFY_CHECKPOINT.read_text())
    for key, entry in data.items():
        if entry.get("status") == "ACEITO":
            pids.add(key.split("|", 1)[0])
    print(f"[info] {len(pids)} PIDs with at least one accepted video")
    _ACCEPTED_PIDS = pids
    return pids

def check_dataset_consistency():
    accepted = load_accepted_pids()
    if not accepted:
        return
    disk = set(list_all_pids())
    hit = len(disk & accepted)
    print(f"[info] {DATASET_ROOT}: {len(disk)} PIDs on disk, {hit} of {len(accepted)} accepted PIDs found")
    if hit < 0.5 * len(accepted):
        print("[warning] fewer than half the accepted PIDs are on disk — check DATASET_ROOT")

def video_has_selected(video_dir):
    sub = video_dir / SELECTED_DIRNAME
    if not sub.is_dir():
        return False
    return any(f.suffix.lower() in IMAGE_EXTS for f in sub.iterdir())


def pid_has_selected(pid):
    pid_dir = DATASET_ROOT / pid
    if not pid_dir.is_dir():
        return False
    return any(video_has_selected(v) for v in pid_dir.iterdir() if v.is_dir())

def generate_assignments():
    accepted = load_accepted_pids()
    pending = [pid for pid in list_all_pids()
               if not is_done(pid) and pid in accepted and pid_has_selected(pid)]
    random.Random(SEED).shuffle(pending)
    buckets = {name: [] for name in ANNOTATORS}
    for i, pid in enumerate(pending):
        buckets[ANNOTATORS[i % len(ANNOTATORS)]].append(pid)
    data = {
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "seed": SEED,
        "annotators": ANNOTATORS,
        "assignments": buckets,
    }
    ASSIGNMENTS_FILE.write_text(json.dumps(data, indent=2, ensure_ascii=False))
    return data


def load_assignments():
    if not ASSIGNMENTS_FILE.exists():
        return generate_assignments()
    return json.loads(ASSIGNMENTS_FILE.read_text())


def find_gallery(pid):
    for ext in GALLERY_EXTS:
        if (GALLERY_ROOT / f"{pid}{ext}").exists():
            return f"/gallery/{pid}{ext}"
    return None


def load_bboxes(video_dir):
    path = video_dir / BBOXES_FILENAME
    if not path.is_file():
        return {}
    try:
        return json.loads(path.read_text())
    except ValueError:
        return {}


def target_face(entry):
    faces = entry.get("faces", [])
    for face in faces:
        if face.get("alvo"):
            return face
    return faces[0] if faces else None


def index_pid_frames(pid):
    pid_dir = DATASET_ROOT / pid
    if not pid_dir.is_dir():
        return None
    selected, discarded = [], []
    for video_dir in sorted(pid_dir.iterdir()):
        if not video_dir.is_dir():
            continue
        bboxes = load_bboxes(video_dir)
        for folder, bucket in ((SELECTED_DIRNAME, selected), (DISCARDED_DIRNAME, discarded)):
            sub = video_dir / folder
            if not sub.is_dir():
                continue
            for f in sorted(sub.iterdir()):
                if f.suffix.lower() in IMAGE_EXTS:
                    rel = f.relative_to(DATASET_ROOT).as_posix()
                    entry = bboxes.get(f.name, {})
                    face = target_face(entry)
                    bucket.append({
                        "path": rel,
                        "folder": folder,
                        "video_id": video_dir.name,
                        "url": f"/images/{rel}",
                        "bbox": face["bbox"] if face else None,
                        "sim": face.get("sim_alvo") if face else None,
                        "n_faces": len(entry.get("faces", [])),
                    })
    return selected + discarded


def require_annotator(annotator):
    if annotator not in ANNOTATORS:
        raise HTTPException(403, "Anotador nao autorizado")


def require_owns_pid(annotator, pid):
    data = load_assignments()
    if pid not in data["assignments"].get(annotator, []):
        raise HTTPException(403, "PID nao pertence a este anotador")


app = FastAPI()
app.mount("/images", StaticFiles(directory=str(DATASET_ROOT)), name="images")
app.mount("/gallery", StaticFiles(directory=str(GALLERY_ROOT)), name="gallery")


@app.get("/")
def root():
    return FileResponse(str(INDEX_HTML))


@app.post("/api/login")
def login(payload: LoginIn):
    require_annotator(payload.annotator)
    load_assignments()
    return {"annotator": payload.annotator}


@app.get("/api/queue")
def queue(annotator: str, offset: int = 0, limit: int = BATCH_SIZE):
    require_annotator(annotator)
    data = load_assignments()
    mine = data["assignments"].get(annotator, [])
    pending = [pid for pid in mine if not is_done(pid)]
    return {
        "pids": pending[offset:offset + limit],
        "total_pending": len(pending),
        "total_assigned": len(mine),
        "offset": offset,
    }

@app.get("/api/stats")
def stats(annotator: str = ""):
    total = len(load_accepted_pids() & set(list_all_pids()))
    annotated = len(list(ANNOTATIONS_DIR.glob("*.json")))
    result = {"total": total, "annotated": annotated}
    if annotator in ANNOTATORS:
        mine = load_assignments()["assignments"].get(annotator, [])
        result["mine_done"] = sum(1 for pid in mine if is_done(pid))
        result["mine_total"] = len(mine)
    return result

# @app.get("/api/stats")
# def stats():
#     total = len(list_all_pids())
#     annotated = len(list(ANNOTATIONS_DIR.glob("*.json")))
#     return {"total": total, "annotated": annotated}


@app.get("/api/pid/{pid}")
def pid_detail(pid: str, annotator: str):
    require_annotator(annotator)
    require_owns_pid(annotator, pid)
    frames = index_pid_frames(pid)
    if frames is None:
        raise HTTPException(404, "PID nao encontrado")
    ap = annotation_path(pid)
    marked = []
    if ap.exists():
        marked = [e["path"] for e in json.loads(ap.read_text()).get("errors", [])]
    info = politician_info(pid)
    return {
        "pid": pid,
        "gallery_url": find_gallery(pid),
        "records": info["records"],
        "ambiguous": info["ambiguous"],
        "frames": frames,
        "selected_count": sum(1 for f in frames if f["folder"] == SELECTED_DIRNAME),
        "discarded_count": sum(1 for f in frames if f["folder"] == DISCARDED_DIRNAME),
        "no_bbox_count": sum(1 for f in frames if not f["bbox"]),
        "videos": sorted({f["video_id"] for f in frames}),
        "marked_error_paths": marked,
        "already_done": ap.exists(),
    }


@app.post("/api/pid/{pid}/commit")
def commit(pid: str, payload: CommitIn):
    require_annotator(payload.annotator)
    require_owns_pid(payload.annotator, pid)
    frames = index_pid_frames(pid)
    if frames is None:
        raise HTTPException(404, "PID nao encontrado")
    by_path = {f["path"]: f for f in frames}
    errors = []
    for p in payload.error_paths:
        f = by_path.get(p)
        if f is None:
            raise HTTPException(400, f"Frame inexistente: {p}")
        etype = "false_positive" if f["folder"] == SELECTED_DIRNAME else "false_negative"
        errors.append({"path": p, "folder": f["folder"], "type": etype})
    record = {
        "pid": pid,
        "annotator": payload.annotator,
        "completed_at": datetime.now().isoformat(timespec="seconds"),
        "errors": errors,
    }
    annotation_path(pid).write_text(json.dumps(record, indent=2, ensure_ascii=False))
    return {"ok": True, "pid": pid, "errors_count": len(errors)}

check_dataset_consistency()

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=8501)