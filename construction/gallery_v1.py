import argparse
import json
import os
from pathlib import Path


def main():
    # Rebuilds the paper's 70,861-image gallery from the ITA run of 11/08/2026,
    # which predates the 2020 catalog extension. Hard links, so nothing is copied
    # or removed from the full gallery.
    ap = argparse.ArgumentParser()
    ap.add_argument("--gallery", required=True)
    ap.add_argument("--reference", default=os.path.expanduser(
        "~/pipelineV2/attributes/ITA/output/ita_gallery.jsonl"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--expected", type=int, default=70861)
    ap.add_argument("--apply", action="store_true")
    args = ap.parse_args()

    with open(args.reference, encoding="utf-8") as f:
        files = sorted({json.loads(line)["file"] for line in f if line.strip()})
    gallery, out = Path(args.gallery), Path(args.out)
    missing = [name for name in files if not (gallery / name).is_file()]
    print(f"reference: {len(files)} | missing in gallery: {len(missing)} | "
          f"gallery now: {sum(1 for _ in os.scandir(gallery))}")
    if len(files) != args.expected or missing:
        raise SystemExit(f"expected {args.expected} files, all present; aborting")
    if not args.apply:
        print("dry-run: nothing linked")
        return

    out.mkdir(parents=True, exist_ok=True)
    for name in files:
        dst = out / name
        if not dst.exists():
            os.link(gallery / name, dst)
    print(f"{out}: {sum(1 for _ in os.scandir(out))} files")


if __name__ == "__main__":
    main()
