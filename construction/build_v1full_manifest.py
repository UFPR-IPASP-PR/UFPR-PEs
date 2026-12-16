import argparse
import json
import os
from pathlib import Path

import pandas as pd

KEYS = ["PID", "VIDEO_ID", "FRAME"]
COLS = ["PID", "ID_CSV", "VIDEO_ID", "FRAME", "BBOX_IDX", "ORIGINAL_CLASS", "CORRECTION", "ANNOTATOR"]


def v2_validation(annotations, pids):
    # ORIGINAL_CLASS/CORRECTION/ANNOTATOR of the v2 frames, from the frame validator
    # annotations, in the same convention as dataset_v1_manifest_clean.csv.
    fixes, annotator = {}, {}
    for pid in pids:
        path = Path(annotations) / f"{pid}.json"
        if not path.is_file():
            continue
        data = json.loads(path.read_text(encoding="utf-8"))
        annotator[pid] = data.get("annotator", "")
        for err in data.get("errors", []):
            video, folder, name = Path(err["path"]).parts[-3:]
            if folder == "discarded" and err["type"] == "false_negative":
                fixes[(pid, video, name)] = ("discarded", "false_negative")
    return fixes, annotator


def main():
    ap = argparse.ArgumentParser()
    v3 = "/nobackup3/face_rec_pep/UFPR_PEs/dataset_v3"
    ap.add_argument("--base-manifest", default=os.path.expanduser(
        "~/pipelineV2/construction/auxiliary/dataset_v1_manifest_clean.csv"))
    ap.add_argument("--ledger", default=f"{v3}/v2_added_frames.csv")
    ap.add_argument("--topup-manifest", default=f"{v3}/v2_topup_manifest.csv")
    ap.add_argument("--annotations", default=os.path.expanduser(
        "~/pipelineV2/construction/frame_validator/annotations"))
    ap.add_argument("--out", default=f"{v3}/dataset_v1full_manifest.csv")
    args = ap.parse_args()

    base = pd.read_csv(args.base_manifest, sep=";", dtype=str, keep_default_na=False)
    ledger = pd.read_csv(args.ledger, sep=";", dtype=str)
    topup = pd.read_csv(args.topup_manifest, sep=";", dtype=str)

    # The ledger is the source of truth (it already reflects the trimmed frames);
    # the top-up manifest only contributes the target BBOX_IDX.
    v2 = ledger.merge(topup[KEYS + ["BBOX_IDX"]], on=KEYS, how="left", validate="one_to_one")
    missing = v2["BBOX_IDX"].isna().sum()
    if missing:
        raise SystemExit(f"{missing} ledger frames have no BBOX_IDX in the top-up manifest")

    fixes, annotator = v2_validation(args.annotations, v2["PID"].unique())
    keys = list(zip(v2["PID"], v2["VIDEO_ID"], v2["FRAME"]))
    v2["ID_CSV"] = v2["PID"]
    v2["ORIGINAL_CLASS"] = [fixes.get(k, ("selected", ""))[0] for k in keys]
    v2["CORRECTION"] = [fixes.get(k, ("selected", ""))[1] for k in keys]
    v2["ANNOTATOR"] = v2["PID"].map(annotator).fillna("")

    overlap = set(base["PID"]) & set(v2["PID"])
    if overlap:
        raise SystemExit(f"{len(overlap)} PIDs are both in the base v1 and in the v2 top-up")

    full = pd.concat([base[COLS], v2[COLS]], ignore_index=True)
    tmp = args.out + ".tmp"
    full.to_csv(tmp, sep=";", index=False)
    os.replace(tmp, args.out)

    print(f"base v1: {len(base)} rows, {base['PID'].nunique()} PIDs")
    print(f"v2 top-up: {len(v2)} rows, {v2['PID'].nunique()} PIDs, "
          f"{(v2['CORRECTION'] == 'false_negative').sum()} promoted from discarded")
    print(f"{args.out}: {len(full)} rows, {full['PID'].nunique()} PIDs, "
          f"{full.drop_duplicates(KEYS).shape[0]} unique frames")


if __name__ == "__main__":
    main()
