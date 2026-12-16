import argparse
import json
import os
from collections import Counter
from pathlib import Path

import pandas as pd

TXT_FIELDS = ["BB_X", "BB_Y", "BB_WIDTH", "BB_HEIGHT"]
MANIFEST_COLS = ["PID", "ID_CSV", "VIDEO_ID", "FRAME", "BBOX_IDX"]


def write_text_atomic(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def write_csv_atomic(df, path):
    path = Path(path)
    tmp = path.with_name(path.name + ".tmp")
    df.to_csv(tmp, sep=";", index=False)
    os.replace(tmp, path)


def faces_to_txt(faces):
    lines = [",".join(TXT_FIELDS)]
    for face in faces:
        x1, y1, x2, y2 = face["bbox"]
        lines.append(f"{x1:.2f},{y1:.2f},{x2 - x1:.2f},{y2 - y1:.2f}")
    return "\n".join(lines) + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ledger", required=True)
    ap.add_argument("--v2-root", required=True)
    ap.add_argument("--txt-root", required=True)
    ap.add_argument("--out-manifest", default="v2_topup_manifest.csv")
    ap.add_argument("--out-problems", default="v2_topup_problems.csv")
    args = ap.parse_args()

    ledger = pd.read_csv(args.ledger, sep=";", dtype=str)
    rows, problems = [], []
    stats = Counter()

    for (pid, video), g in ledger.groupby(["PID", "VIDEO_ID"]):
        bboxes_path = Path(args.v2_root) / pid / video / "bboxes.json"
        if not bboxes_path.is_file():
            stats["missing_bboxes_json"] += len(g)
            problems.extend((pid, video, frame, "missing_bboxes_json") for frame in g["FRAME"])
            continue
        bboxes = json.loads(bboxes_path.read_text(encoding="utf-8"))

        for frame in g["FRAME"]:
            entry = bboxes.get(frame)
            if entry is None:
                stats["frame_not_in_bboxes_json"] += 1
                problems.append((pid, video, frame, "frame_not_in_bboxes_json"))
                continue
            faces = entry.get("faces", [])
            targets = [i for i, f in enumerate(faces) if f.get("alvo")]
            if len(targets) != 1:
                stats[f"frames_with_{len(targets)}_targets"] += 1
                problems.append((pid, video, frame, f"{len(targets)}_targets"))
                continue
            txt_path = Path(args.txt_root) / pid / video / f"{Path(frame).stem}.txt"
            write_text_atomic(txt_path, faces_to_txt(faces))
            rows.append((pid, pid, video, frame, targets[0]))
            stats["frames_ok"] += 1
            stats[f"origin_{entry.get('pasta', 'unknown')}"] += 1
            stats["faces_to_blur"] += len(faces) - 1

    manifest = pd.DataFrame(rows, columns=MANIFEST_COLS)
    write_csv_atomic(manifest, args.out_manifest)
    write_csv_atomic(pd.DataFrame(problems, columns=["PID", "VIDEO_ID", "FRAME", "PROBLEM"]), args.out_problems)

    print(f"ledger_frames: {len(ledger)}")
    for k, v in sorted(stats.items()):
        print(f"{k}: {v}")
    print(f"manifest: {args.out_manifest} ({len(manifest)} frames, {manifest['PID'].nunique()} pids)")
    print(f"problems: {args.out_problems} ({len(problems)} frames)")


if __name__ == "__main__":
    main()