import argparse
import json
import os
import unicodedata

import pandas as pd

V3 = "/nobackup3/face_rec_pep/UFPR_PEs/dataset_v3"
LM_COLS = [f"lm{k}_{a}" for k in range(5) for a in ("x", "y")]
EMPTY = dict.fromkeys(["frame_status", "n_targets", "multi_target", "det_score", "x1", "y1", "x2", "y2"] + LM_COLS)


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--manifest", default=os.path.expanduser("~/pipelineV2/construction/dataset_v1_manifest_clean.csv"))
    p.add_argument("--catalog", default=f"{V3}/csv/politicos_PID_final.csv")
    p.add_argument("--frames-root", default=f"{V3}/dataset_v1")
    p.add_argument("--annot-root", default=f"{V3}/dataset_v1_BLURRED_FACES")
    p.add_argument("--out-dir", default=os.path.expanduser("~/pipelineV2/model-benchmark/data"))
    p.add_argument("--tag", default="v1val")
    return p.parse_args()


def nfc(value):
    if pd.isna(value):
        return value
    return unicodedata.normalize("NFC", str(value)).strip()


def load_json(path):
    if not os.path.isfile(path):
        return None
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def list_frames(path):
    if not os.path.isdir(path):
        return set()
    return set(os.listdir(path))


def atomic_write(df, path):
    tmp = path + ".tmp"
    if path.endswith(".parquet"):
        df.to_parquet(tmp, index=False)
    else:
        df.to_csv(tmp, index=False)
    os.replace(tmp, path)


def resolve(frame_name, bbox_idx, ann, raw_frames):
    rec = dict(EMPTY)
    if ann is None:
        return "no_json", rec
    frame_ann = ann.get("frames", {}).get(frame_name)
    if frame_ann is None:
        return "no_frame_in_json", rec
    rec["frame_status"] = frame_ann.get("status")
    rec["n_targets"] = frame_ann.get("n_targets")
    rec["multi_target"] = frame_ann.get("multi_target")
    face = next((f for f in frame_ann.get("faces", []) if f.get("idx") == bbox_idx), None)
    if face is None:
        return "no_idx", rec
    rec["det_score"] = face.get("det_score")
    rec["x1"], rec["y1"], rec["x2"], rec["y2"] = face["bbox_xyxy"]
    landmarks = face.get("landmarks") or []
    for k, (x, y) in enumerate(landmarks[:5]):
        rec[f"lm{k}_x"] = x
        rec[f"lm{k}_y"] = y
    if face.get("role") != "target":
        return "idx_not_target", rec
    if len(landmarks) != 5:
        return "no_landmarks", rec
    if frame_name not in raw_frames:
        return "no_raw_frame", rec
    return "ok", rec


def json_only_targets(pid, vid, ann, manifest_keys):
    rows = []
    for frame_name, frame_ann in ann.get("frames", {}).items():
        for f in frame_ann.get("faces", []):
            if f.get("role") == "target" and (frame_name, f.get("idx")) not in manifest_keys:
                rows.append({"PID": pid, "VIDEO_ID": vid, "FRAME": frame_name, "idx": f.get("idx")})
    return rows


def main():
    args = parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    m = pd.read_csv(args.manifest, sep=";", dtype=str)
    m["BBOX_IDX"] = m["BBOX_IDX"].astype(int)
    m["SOURCE"] = m["CORRECTION"].fillna(m["ORIGINAL_CLASS"])

    records = []
    extra = []
    groups = m.groupby(["PID", "VIDEO_ID"], sort=False)
    total = groups.ngroups
    for i, ((pid, vid), g) in enumerate(groups, 1):
        ann = load_json(os.path.join(args.annot_root, pid, vid, "annotations.json"))
        raw_frames = list_frames(os.path.join(args.frames_root, pid, vid))
        keys = set(zip(g["FRAME"], g["BBOX_IDX"]))
        for row in g.itertuples(index=False):
            status, rec = resolve(row.FRAME, row.BBOX_IDX, ann, raw_frames)
            records.append({
                "PID": row.PID, "ID_CSV": row.ID_CSV, "VIDEO_ID": row.VIDEO_ID, "FRAME": row.FRAME,
                "BBOX_IDX": row.BBOX_IDX, "SOURCE": row.SOURCE, "ANNOTATOR": row.ANNOTATOR,
                "status": status, **rec,
            })
        if ann is not None:
            extra.extend(json_only_targets(pid, vid, ann, keys))
        if i % 500 == 0 or i == total:
            print(f"{i}/{total} videos", flush=True)

    q = pd.DataFrame(records)
    c = pd.read_csv(args.catalog, sep=None, engine="python", dtype=str)
    c = c[["PID", "ANO_ELEICAO", "DS_GENERO", "DS_COR_RACA", "DT_NASCIMENTO"]].copy()
    for col in ["DS_GENERO", "DS_COR_RACA"]:
        c[col] = c[col].map(nfc)
    q = q.merge(c, on="PID", how="left", validate="many_to_one")

    atomic_write(q, os.path.join(args.out_dir, f"queries_{args.tag}_index.parquet"))
    atomic_write(q[q["status"] != "ok"], os.path.join(args.out_dir, f"queries_{args.tag}_errors.csv"))
    atomic_write(pd.DataFrame(extra, columns=["PID", "VIDEO_ID", "FRAME", "idx"]),
                 os.path.join(args.out_dir, f"queries_{args.tag}_json_only_targets.csv"))

    ok = q[q["status"] == "ok"]
    print("\nmanifest rows:", len(q))
    print(q["status"].value_counts().to_string())
    print("\nok frames:", len(ok), "| PIDs:", ok["PID"].nunique(), "| videos:", ok["VIDEO_ID"].nunique())
    print("ok frames in multi_target frames:", int(ok["multi_target"].eq(True).sum()))
    print("json-only targets:", len(extra))
    print("\nidentities by race/color (ok only):")
    print(ok.drop_duplicates("PID")["DS_COR_RACA"].value_counts().to_string())


if __name__ == "__main__":
    main()