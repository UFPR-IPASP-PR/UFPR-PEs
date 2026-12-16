import argparse
import json
import os
import shutil
from pathlib import Path

import numpy as np
import pandas as pd

KEYS = ["PID", "VIDEO_ID", "FRAME"]


def allocate(avail, budget):
    # Largest-remainder split of budget proportional to avail (same rule as merge_v2_v1.py).
    total = sum(avail.values())
    if budget >= total:
        return dict(avail)
    raw = {k: a * budget / total for k, a in avail.items()}
    alloc = {k: int(np.floor(v)) for k, v in raw.items()}
    rest = budget - sum(alloc.values())
    for k in sorted(raw, key=lambda k: (alloc[k] - raw[k], k))[:rest]:
        alloc[k] += 1
    return alloc


def pick_frames(ledger, n):
    # Removals are spread proportionally over videos and evenly inside each video.
    # The first frame of every video is never removed, so no identity and no
    # video disappears.
    groups = {k: g["FRAME"].sort_values().tolist() for k, g in ledger.groupby(["PID", "VIDEO_ID"])}
    avail = {k: len(f) - 1 for k, f in groups.items() if len(f) > 1}
    if n > sum(avail.values()):
        raise SystemExit(f"cannot remove {n} frames: only {sum(avail.values())} removable")
    picks = []
    for (pid, vid), k in sorted(allocate(avail, n).items()):
        if k == 0:
            continue
        frames = groups[(pid, vid)]
        idx = np.unique(np.floor(np.linspace(1, len(frames) - 1, k) + 0.5).astype(int))
        picks.extend((pid, vid, frames[i]) for i in idx)
    return pd.DataFrame(picks, columns=KEYS)


def write_json_atomic(path, data):
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")
    os.replace(tmp, path)


def move(src, trash_root, root):
    dst = trash_root / src.relative_to(root.parent)
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.move(str(src), str(dst))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--v1-root", required=True)
    ap.add_argument("--blurred-root", required=True)
    ap.add_argument("--ledger", required=True)
    ap.add_argument("--remove", type=int, default=30)
    ap.add_argument("--trash", required=True,
                    help="removed frames are moved here, not deleted")
    ap.add_argument("--apply", action="store_true")
    args = ap.parse_args()

    v1, blurred, trash = Path(args.v1_root), Path(args.blurred_root), Path(args.trash)
    ledger = pd.read_csv(args.ledger, sep=";", dtype=str)
    picks = pick_frames(ledger, args.remove)

    problems = []
    for (pid, vid), g in picks.groupby(["PID", "VIDEO_ID"]):
        ann_path = blurred / pid / vid / "annotations.json"
        ann = json.loads(ann_path.read_text(encoding="utf-8")) if ann_path.is_file() else {}
        for frame in g["FRAME"]:
            raw = v1 / pid / vid / frame
            png = blurred / pid / vid / (Path(frame).stem + ".png")
            flags = [name for name, ok in (("raw", raw.is_file()), ("png", png.is_file()),
                                           ("ann", frame in ann.get("frames", {}))) if not ok]
            if flags:
                problems.append(f"{pid}/{vid}/{frame} MISSING: {','.join(flags)}")
    for p in problems[:20]:
        print(p)

    print(f"frames picked: {len(picks)} from {picks['PID'].nunique()} PIDs and "
          f"{picks.groupby(['PID', 'VIDEO_ID']).ngroups} videos | with problems: {len(problems)}")
    print(f"ledger: {len(ledger)} -> {len(ledger) - len(picks)} frames, "
          f"{ledger['PID'].nunique()} PIDs kept")
    if not args.apply:
        print("dry-run: nothing moved")
        return
    if problems:
        raise SystemExit("frames with problems; nothing moved")

    trash.mkdir(parents=True, exist_ok=True)
    log = trash / "removed_frames.csv"
    picks.to_csv(log, sep=";", index=False, mode="a", header=not log.exists())
    for (pid, vid), g in picks.groupby(["PID", "VIDEO_ID"]):
        ann_path = blurred / pid / vid / "annotations.json"
        ann = json.loads(ann_path.read_text(encoding="utf-8"))
        for frame in g["FRAME"]:
            move(v1 / pid / vid / frame, trash, v1)
            move(blurred / pid / vid / (Path(frame).stem + ".png"), trash, blurred)
            del ann["frames"][frame]
        write_json_atomic(ann_path, ann)

    kept = ledger.merge(picks, on=KEYS, how="left", indicator=True)
    kept = kept[kept["_merge"] == "left_only"].drop(columns="_merge")
    tmp = Path(args.ledger).with_name(Path(args.ledger).name + ".tmp")
    kept.to_csv(tmp, sep=";", index=False)
    os.replace(tmp, args.ledger)
    print(f"ledger: {len(kept)} frames | removed list appended to {log}")


if __name__ == "__main__":
    main()
