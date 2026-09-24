import json
import random
from pathlib import Path

BASE_DIR = Path(__file__).parent
ASSIGNMENTS_FILE = BASE_DIR / "assignments.json"
PROGRESS_FILE    = BASE_DIR / "progress.json"


def _all_identity_ids(mosaics_dir: Path) -> list[str]:
    if not mosaics_dir.exists():
        return []
    return sorted(d.name for d in mosaics_dir.iterdir() if d.is_dir())


def _interleaved_split(ids: list[str], annotators: list[str], rng: random.Random) -> dict[str, list[str]]:
    shuffled = ids[:]
    rng.shuffle(shuffled)
    n = len(annotators)
    chunks: dict[str, list[str]] = {a: [] for a in annotators}
    for i, identity_id in enumerate(shuffled):
        chunks[annotators[i % n]].append(identity_id)
    for a in chunks:
        chunks[a].sort()
    return chunks


def load_or_create_assignments(mosaics_dir: Path) -> dict[str, list[str]]:
    try:
        from config import ANNOTATORS, RANDOM_SEED
    except ImportError:
        ANNOTATORS = []
        RANDOM_SEED = 42

    if not ANNOTATORS:
        return {}

    all_ids = set(_all_identity_ids(mosaics_dir))
    if not all_ids:
        return {}

    rng = random.Random(RANDOM_SEED)

    if ASSIGNMENTS_FILE.exists():
        try:
            saved = json.loads(ASSIGNMENTS_FILE.read_text())
            existing: dict[str, list[str]] = saved.get("assignments", {})
        except Exception:
            existing = {}
    else:
        existing = {}

    annotators_lower = {a.strip().lower(): a.strip() for a in ANNOTATORS}

    existing_norm: dict[str, list[str]] = {
        k.strip().lower(): v for k, v in existing.items()
    }

    already_assigned: set[str] = set()
    for ids in existing_norm.values():
        already_assigned.update(ids)

    unassigned = sorted(all_ids - already_assigned)

    new_annotators = [
        canonical for lower, canonical in annotators_lower.items()
        if lower not in existing_norm
    ]

    final: dict[str, list[str]] = {}
    for lower, canonical in annotators_lower.items():
        final[canonical] = existing_norm.get(lower, [])

    if unassigned and new_annotators:
        new_chunks = _interleaved_split(unassigned, new_annotators, rng)
        for annotator, ids in new_chunks.items():
            final[annotator] = sorted(set(final.get(annotator, [])) | set(ids))
    elif unassigned and not new_annotators:
        all_current = list(annotators_lower.values())
        new_chunks = _interleaved_split(unassigned, all_current, rng)
        for annotator, ids in new_chunks.items():
            final[annotator] = sorted(set(final.get(annotator, [])) | set(ids))

    data = {
        "seed": RANDOM_SEED,
        "annotators": list(annotators_lower.values()),
        "total_ids": len(all_ids),
        "assignments": final,
    }
    ASSIGNMENTS_FILE.write_text(json.dumps(data, indent=2, ensure_ascii=False))
    return final


def get_annotator_ids(annotator_name: str, mosaics_dir: Path) -> list[str]:
    assignments = load_or_create_assignments(mosaics_dir)
    if not assignments:
        return _all_identity_ids(mosaics_dir)
    name_lower = annotator_name.strip().lower()
    for key, ids in assignments.items():
        if key.strip().lower() == name_lower:
            return ids
    return []


def save_progress(annotator: str, idx: int):
    try:
        data = json.loads(PROGRESS_FILE.read_text()) if PROGRESS_FILE.exists() else {}
    except Exception:
        data = {}
    data[annotator] = idx
    PROGRESS_FILE.write_text(json.dumps(data, indent=2))


def load_progress(annotator: str) -> int:
    try:
        data = json.loads(PROGRESS_FILE.read_text())
        return int(data.get(annotator, 0))
    except Exception:
        return 0


def assignment_summary(mosaics_dir: Path) -> str:
    assignments = load_or_create_assignments(mosaics_dir)
    if not assignments:
        return "No assignments found."
    lines = []
    for annotator, ids in assignments.items():
        lines.append(f"  {annotator}: {len(ids)} identities")
    return "\n".join(lines)
