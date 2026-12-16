import os
import json
import shutil
import time
import pandas as pd

BASE = ("/experiments/adsouza/raw_frames_pre_selected_DETECTED_FACES_RETINAFACE_"
        "scales=[0.5]_thresh=0.5_nms=0.4")
CROPS = os.path.join(BASE, "imgs_112x112_SELECTED_DISCARDED_FACES_SELECTION_2_"
                           "thresh-to-gallery=0.2_thresh-to-selected=0.25")
RAW = "/experiments/adsouza/raw_frames"
ANNOTATIONS = "/home/adsouza/nobackup3/face_rec_pep/UFPR_PEs/frame_validator/annotations"
OUTPUT = "/nobackup3/face_rec_pep/UFPR_PEs/dataset_v3/dataset_v1"
ID_MAP = "../analysis/fix_gallery/mapa_idcsv_pid.csv"
MANIFEST = "dataset_v1_manifest.csv"
APPLY = True

IMAGE_EXTS = (".png", ".jpg", ".jpeg")

id_map = pd.read_csv(ID_MAP, dtype=str)
id_map = id_map[id_map["PID"].notna()]
to_pid = dict(zip(id_map["ID_CSV"].str.strip(), id_map["PID"].str.strip()))

records = []
unmapped = set()
malformed = 0

files = sorted(f for f in os.listdir(ANNOTATIONS) if f.endswith(".json"))
print(f"annotations: {len(files)}")

for n, filename in enumerate(files, 1):
    data = json.load(open(os.path.join(ANNOTATIONS, filename)))
    old_id = data["pid"]
    pid = to_pid.get(old_id)
    if not pid:
        unmapped.add(old_id)
        continue

    fixes = {e["path"]: e["type"] for e in data.get("errors", [])}
    root = os.path.join(CROPS, old_id)
    if not os.path.isdir(root):
        continue

    for video in sorted(os.listdir(root)):
        for folder in ("selected", "discarded"):
            path = os.path.join(root, video, folder)
            if not os.path.isdir(path):
                continue
            for name in sorted(os.listdir(path)):
                if not name.lower().endswith(IMAGE_EXTS):
                    continue
                rel = f"{old_id}/{video}/{folder}/{name}"
                fix = fixes.get(rel, "")
                verdict = ("discarded" if fix == "false_positive"
                           else "selected" if fix == "false_negative" else folder)
                if verdict != "selected":
                    continue

                parts = name.split("_")
                if len(parts) < 2 or not parts[1].startswith("bbox"):
                    malformed += 1
                    continue

                index = parts[0]
                source = os.path.join(RAW, old_id, video, f"{index}.jpg")
                if not os.path.exists(source):
                    continue

                records.append({
                    "PID": pid, "ID_CSV": old_id, "VIDEO_ID": video,
                    "FRAME": f"{index}.jpg", "BBOX_IDX": int(parts[1][4:]),
                    "ORIGINAL_CLASS": folder, "CORRECTION": fix,
                    "ANNOTATOR": data.get("annotator", ""),
                    "SOURCE": source,
                })

    if n % 2000 == 0:
        print(f"  {n}/{len(files)} | {len(records)} records")

df = pd.DataFrame(records)
unique = df.drop_duplicates(subset=["PID", "VIDEO_ID", "FRAME"])

print(f"\nrecords (crops): {len(df)}")
print(f"unique frames to copy: {len(unique)}")
print(f"identities: {df['PID'].nunique()} | videos: {df.groupby(['PID','VIDEO_ID']).ngroups}")
print(f"promoted from discarded: {(df['CORRECTION'] == 'false_negative').sum()}")
print(f"unmapped id_csv: {len(unmapped)} | malformed names: {malformed}")

df.drop(columns=["SOURCE"]).to_csv(MANIFEST, index=False, sep=";", encoding="utf-8")
print(f"{MANIFEST} written")

if not APPLY:
    print("\nDRY RUN")
    raise SystemExit

start = time.time()
copied = skipped = 0
for i, row in enumerate(unique.itertuples(index=False), 1):
    folder = os.path.join(OUTPUT, row.PID, row.VIDEO_ID)
    target = os.path.join(folder, row.FRAME)
    if os.path.exists(target):
        skipped += 1
        continue
    os.makedirs(folder, exist_ok=True)
    tmp = target + ".tmp"
    shutil.copyfile(row.SOURCE, tmp)
    os.replace(tmp, target)
    copied += 1
    if i % 5000 == 0:
        rate = i / (time.time() - start)
        print(f"{i}/{len(unique)} | {rate:.0f} f/s | eta {(len(unique)-i)/rate/60:.0f} min")

print(f"copied: {copied} | already present: {skipped}")