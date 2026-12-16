import argparse
import csv
import os
import re
import zipfile
from pathlib import Path

IMAGE_RE = re.compile(r"\.(jpe?g|png)$", re.IGNORECASE)
DIGITS_RE = re.compile(r"\d+")


def load_sq_to_pid(path, sep):
    with open(path, encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f, delimiter=sep)
        for col in ("PID", "SQ_CANDIDATO"):
            if col not in (reader.fieldnames or []):
                raise SystemExit(f"column {col} missing in {path}. Columns: {reader.fieldnames}")
        return {r["SQ_CANDIDATO"].strip(): r["PID"].strip() for r in reader if r["SQ_CANDIDATO"].strip()}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--new-catalog", default="politicos_PID_2020_new.csv")
    p.add_argument("--sep", default=";")
    p.add_argument("--zips", nargs="+", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--name-pattern", default="{PID}.jpg")
    p.add_argument("--missing-out", default="missing_photos_2020.csv")
    args = p.parse_args()

    sq_to_pid = load_sq_to_pid(args.new_catalog, args.sep)
    out = Path(args.out).expanduser()
    out.mkdir(parents=True, exist_ok=True)
    print(f"New PIDs to look for: {len(sq_to_pid)}")

    done, written, skipped = set(), 0, 0
    for zpath in args.zips:
        n_zip = 0
        with zipfile.ZipFile(zpath) as zf:
            for info in zf.infolist():
                if info.is_dir():
                    continue
                name = Path(info.filename).name
                if not IMAGE_RE.search(name):
                    continue
                sq = next((d for d in DIGITS_RE.findall(name) if d in sq_to_pid), None)
                if sq is None or sq in done:
                    continue
                target = out / args.name_pattern.format(PID=sq_to_pid[sq], SQ=sq)
                done.add(sq)
                if target.exists():
                    skipped += 1
                    continue
                tmp = target.with_name(f"{target.name}.tmp{os.getpid()}")
                with zf.open(info) as src, open(tmp, "wb") as dst:
                    dst.write(src.read())
                os.replace(tmp, target)
                written += 1
                n_zip += 1
        print(f"  {os.path.basename(zpath)}: {n_zip} photos written")

    missing = sorted(sq for sq in sq_to_pid if sq not in done)
    with open(args.missing_out, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["PID", "SQ_CANDIDATO"])
        w.writerows([sq_to_pid[sq], sq] for sq in missing)
    print(f"Written: {written}, already present: {skipped}, missing: {len(missing)} -> {args.missing_out}")


if __name__ == "__main__":
    main()