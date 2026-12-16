import csv
import io
import json
import random
from functools import lru_cache
from datetime import datetime
from pathlib import Path

from fastapi import Depends, FastAPI, HTTPException, Request, Response
from fastapi.responses import FileResponse
from pydantic import BaseModel

from auth import (
    SESSION_COOKIE,
    SESSION_TTL,
    check_credentials,
    log_auth,
    make_token,
    read_token,
)

BASE_DIR = Path(__file__).resolve().parent
DATASET_ROOT = Path("/nobackup3/face_rec_pep/UFPR_PEs/dataset_v3/frames")
GALLERY_ROOT = Path("/nobackup3/face_rec_pep/UFPR_PEs/dataset_v3/image_gallery")
DEMOGRAPHICS_CSV = Path("/nobackup3/face_rec_pep/UFPR_PEs/dataset_v3/csv/politicos_PID_final_with2020.csv")
ANNOTATIONS_DIR = BASE_DIR / "annotations"
ASSIGNMENTS_FILE = BASE_DIR / "assignments.json"
INDEX_HTML = BASE_DIR / "index.html"

ANNOTATORS = ["ad", "vf", "pe", "gp", "ls", "dm", "cs", "lt", "jp", "mn", "ne", "ig", "rl", "ch", "lm"]
SEED = 42
BATCH_SIZE = 20

SELECTED_DIRNAME = "selected"
DISCARDED_DIRNAME = "discarded"
BBOXES_FILENAME = "bboxes.json"
GALLERY_EXTS = (".jpg", ".jpeg", ".png", ".webp")
IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}
IMAGE_CACHE_HEADERS = {"Cache-Control": "private, max-age=86400"}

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
    password: str


class CommitIn(BaseModel):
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


def current_annotator(request: Request):
    name = read_token(request.cookies.get(SESSION_COOKIE))
    if not name:
        raise HTTPException(401, "Sessao expirada ou invalida. Faca login novamente.")
    return name


def require_owns_pid(annotator, pid):
    data = load_assignments()
    if pid not in data["assignments"].get(annotator, []):
        raise HTTPException(403, "PID nao pertence a este anotador")


def serve_file(root, rel):
    rel_path = Path(rel)
    if rel_path.is_absolute() or ".." in rel_path.parts or not rel_path.parts:
        raise HTTPException(404, "Arquivo nao encontrado")
    target = root / rel_path
    if target.suffix.lower() not in IMAGE_EXTS or not target.is_file():
        raise HTTPException(404, "Arquivo nao encontrado")
    return FileResponse(str(target), headers=IMAGE_CACHE_HEADERS)


app = FastAPI()


@app.get("/")
def root():
    return FileResponse(str(INDEX_HTML))


@app.get("/images/{rel:path}")
def images(rel: str, annotator: str = Depends(current_annotator)):
    return serve_file(DATASET_ROOT, rel)


THUMB_FACE = 256      # lado do recorte do rosto (2x o tamanho da celula no mosaico)
THUMB_FRAME = 480     # largura maxima do frame inteiro (modo F)
THUMB_FACE_PAD = 2.2  # mesmo enquadramento do front
THUMB_HEADERS = {"Cache-Control": "private, max-age=86400"}


@lru_cache(maxsize=512)
def _bboxes_cached(video_dir):
    return load_bboxes(Path(video_dir))


def make_thumb(target, mode):
    from PIL import Image, ImageDraw
    entry = _bboxes_cached(str(target.parent.parent)).get(target.name, {})
    face = target_face(entry)
    bbox = face["bbox"] if face else None
    with Image.open(target) as im:
        ow, oh = im.size
        alvo = THUMB_FACE if mode == "face" else THUMB_FRAME
        im.draft("RGB", (max(1, ow // 4), max(1, oh // 4)) if mode == "frame" else (ow, oh))
        im = im.convert("RGB")
        sx, sy = im.width / ow, im.height / oh
        if mode == "face" and bbox:
            x1, y1, x2, y2 = (bbox[0] * sx, bbox[1] * sy, bbox[2] * sx, bbox[3] * sy)
            lado = max(x2 - x1, y2 - y1, 1) * THUMB_FACE_PAD
            cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
            caixa = (round(cx - lado / 2), round(cy - lado / 2), round(cx + lado / 2), round(cy + lado / 2))
            out = im.crop(caixa).resize((alvo, alvo), Image.BILINEAR)
        else:
            esc = min(1.0, alvo / im.width)
            out = im.resize((max(1, round(im.width * esc)), max(1, round(im.height * esc))), Image.BILINEAR)
            if bbox:
                k = out.width / ow
                lw = max(2, out.width // 200)
                ImageDraw.Draw(out).rectangle([bbox[0] * k, bbox[1] * k, bbox[2] * k, bbox[3] * k],
                                              outline=(255, 210, 0), width=lw)
    buf = io.BytesIO()
    out.save(buf, "JPEG", quality=85)
    return buf.getvalue()


@app.get("/thumb/{rel:path}")
def thumb(rel: str, mode: str = "face", annotator: str = Depends(current_annotator)):
    rel_path = Path(rel)
    if rel_path.is_absolute() or ".." in rel_path.parts or not rel_path.parts:
        raise HTTPException(404, "Arquivo nao encontrado")
    target = DATASET_ROOT / rel_path
    if target.suffix.lower() not in IMAGE_EXTS or not target.is_file():
        raise HTTPException(404, "Arquivo nao encontrado")
    try:
        data = make_thumb(target, "frame" if mode == "frame" else "face")
    except Exception:
        return FileResponse(str(target), headers=IMAGE_CACHE_HEADERS)
    return Response(content=data, media_type="image/jpeg", headers=THUMB_HEADERS)


@app.get("/gallery/{rel:path}")
def gallery(rel: str, annotator: str = Depends(current_annotator)):
    return serve_file(GALLERY_ROOT, rel)


@app.post("/api/login")
def login(payload: LoginIn, response: Response):
    name = payload.annotator.strip().lower()
    ok = check_credentials(name, payload.password)
    log_auth("login", name, ok)
    if not ok:
        raise HTTPException(401, "Usuario ou senha incorretos")
    load_assignments()
    response.set_cookie(
        SESSION_COOKIE,
        make_token(name),
        max_age=SESSION_TTL,
        httponly=True,
        samesite="strict",
    )
    return {"annotator": name}


@app.get("/api/me")
def me(annotator: str = Depends(current_annotator)):
    return {"annotator": annotator}


@app.post("/api/logout")
def logout(request: Request, response: Response):
    name = read_token(request.cookies.get(SESSION_COOKIE))
    if name:
        log_auth("logout", name, True)
    response.delete_cookie(SESSION_COOKIE, httponly=True, samesite="strict")
    return {"ok": True}


@app.get("/api/queue")
def queue(offset: int = 0, limit: int = BATCH_SIZE, annotator: str = Depends(current_annotator)):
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
def stats(annotator: str = Depends(current_annotator)):
    total = len(load_accepted_pids() & set(list_all_pids()))
    annotated = len(list(ANNOTATIONS_DIR.glob("*.json")))
    mine = load_assignments()["assignments"].get(annotator, [])
    return {
        "total": total,
        "annotated": annotated,
        "mine_done": sum(1 for pid in mine if is_done(pid)),
        "mine_total": len(mine),
    }


@app.get("/api/pid/{pid}")
def pid_detail(pid: str, annotator: str = Depends(current_annotator)):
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
def commit(pid: str, payload: CommitIn, annotator: str = Depends(current_annotator)):
    require_owns_pid(annotator, pid)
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
        "annotator": annotator,
        "completed_at": datetime.now().isoformat(timespec="seconds"),
        "errors": errors,
    }
    annotation_path(pid).write_text(json.dumps(record, indent=2, ensure_ascii=False))
    return {"ok": True, "pid": pid, "errors_count": len(errors)}


check_dataset_consistency()

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=8501)