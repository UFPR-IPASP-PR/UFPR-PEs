import argparse
import json
import os
import sys
import time
import zlib
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import get_face_app

# The v2 verify (antelopev2 / SCRFD, det_size 640) only kept the bbox in bboxes.json,
# so the v2 frames added to v1 reached the blur with "landmarks": [] and build_query
# drops them as no_landmarks. This re-runs the same detector on the raw frame and
# copies kps/det_score of the face that matches the stored target bbox.


def iou(a, b):
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def write_json_atomic(path, data):
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")
    os.replace(tmp, path)


def main():
    v3 = "/nobackup3/face_rec_pep/UFPR_PEs/dataset_v3"
    ap = argparse.ArgumentParser()
    ap.add_argument("--ledger", default=f"{v3}/v2_added_frames.csv")
    ap.add_argument("--frames-root", default=f"{v3}/dataset_v1")
    ap.add_argument("--annot-root", default=f"{v3}/dataset_v1_BLURRED_FACES")
    ap.add_argument("--det-size", type=int, default=640)
    ap.add_argument("--min-iou", type=float, default=0.5)
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--shard", default="", help="i/n: process only slice i of the videos")
    ap.add_argument("--problems", default="v2_landmarks_problems.csv")
    ap.add_argument("--apply", action="store_true")
    args = ap.parse_args()

    import cv2
    ledger = pd.read_csv(args.ledger, sep=";", dtype=str)
    videos = list(ledger.groupby(["PID", "VIDEO_ID"])["FRAME"])
    if args.shard:
        i, n = map(int, args.shard.split("/"))
        videos = [v for v in videos if zlib.crc32(f"{v[0][0]}/{v[0][1]}".encode()) % n == i]
    print(f"videos: {len(videos)} | frames: {sum(len(f) for _, f in videos)}", flush=True)

    app = get_face_app(args.det_size, gpu_id=args.gpu, modules=("detection",))
    stats, problems = Counter(), []
    t0 = time.time()
    with ThreadPoolExecutor(max_workers=2) as pool:
        for n_vid, ((pid, vid), frames) in enumerate(videos, 1):
            ann_path = Path(args.annot_root) / pid / vid / "annotations.json"
            ann = json.loads(ann_path.read_text(encoding="utf-8"))
            todo = []
            for frame in frames:
                rec = ann["frames"].get(frame)
                target = next((f for f in (rec or {}).get("faces", []) if f.get("role") == "target"), None)
                if target is None:
                    stats["no_target_in_json"] += 1
                    problems.append((pid, vid, frame, "no_target_in_json"))
                elif len(target.get("landmarks") or []) == 5:
                    stats["already_has_landmarks"] += 1
                else:
                    todo.append((frame, target))
            paths = [str(Path(args.frames_root) / pid / vid / f) for f, _ in todo]
            changed = False
            for (frame, target), img in zip(todo, pool.map(cv2.imread, paths)):
                if img is None:
                    stats["unreadable_frame"] += 1
                    problems.append((pid, vid, frame, "unreadable_frame"))
                    continue
                faces = app.get(img)
                best = max(faces, key=lambda f: iou(f.bbox, target["bbox_xyxy"]), default=None)
                score = iou(best.bbox, target["bbox_xyxy"]) if best is not None else 0.0
                if score < args.min_iou:
                    stats["no_matching_face"] += 1
                    problems.append((pid, vid, frame, f"no_matching_face(iou={score:.2f})"))
                    continue
                target["landmarks"] = [[round(float(x), 2), round(float(y), 2)] for x, y in best.kps]
                target["det_score"] = round(float(best.det_score), 4)
                stats["landmarks_added"] += 1
                stats["iou>=0.9"] += score >= 0.9
                changed = True
            if changed and args.apply:
                write_json_atomic(ann_path, ann)
            if n_vid % 200 == 0 or n_vid == len(videos):
                rate = sum(stats.values()) / (time.time() - t0)
                print(f"{n_vid}/{len(videos)} videos | {dict(stats)} | {rate:.1f} frames/s", flush=True)

    pd.DataFrame(problems, columns=["PID", "VIDEO_ID", "FRAME", "PROBLEM"]).to_csv(
        args.problems, sep=";", index=False)
    print(f"done: {dict(stats)} | problems: {len(problems)} -> {args.problems}")
    if not args.apply:
        print("dry-run: annotations.json not written")


if __name__ == "__main__":
    main()
