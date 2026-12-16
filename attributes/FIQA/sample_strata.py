import argparse
import csv
import random
from pathlib import Path

from PIL import Image, ImageDraw

HERE = Path(__file__).resolve().parent
STRATA = ["hard", "medium", "easy"]
TILE = 112
LABEL_H = 13
HEADER_H = 26
PAD = 3
BG = (18, 20, 24)
FG = (232, 236, 241)
MUTED = (138, 147, 160)


def read_strata(path, wanted):
    rows = {name: [] for name in wanted}
    with open(path, newline="", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            stratum = row.get("stratum")
            if stratum in rows:
                rows[stratum].append(row)
    return rows


def pick(rows, n, seed):
    if len(rows) <= n:
        chosen = list(rows)
    else:
        chosen = random.Random(seed).sample(rows, n)
    chosen.sort(key=lambda r: float(r["quality_score"]))
    return chosen


def load_tile(root, rel):
    try:
        img = Image.open(root / rel).convert("RGB")
    except (OSError, ValueError):
        return None
    if img.size != (TILE, TILE):
        img = img.resize((TILE, TILE), Image.BICUBIC)
    return img


def build_sheet(root, samples, cols, title):
    blocks = []
    for stratum, rows in samples:
        n = len(rows)
        lines = max(1, (n + cols - 1) // cols)
        blocks.append((stratum, rows, lines))

    cell_w = TILE + PAD
    cell_h = TILE + LABEL_H + PAD
    width = cols * cell_w + PAD
    height = PAD + sum(HEADER_H + b[2] * cell_h for b in blocks)

    sheet = Image.new("RGB", (width, height), BG)
    draw = ImageDraw.Draw(sheet)
    y = PAD
    missing = 0

    for stratum, rows, lines in blocks:
        scores = [float(r["quality_score"]) for r in rows]
        head = (f"{stratum.upper()}   n={len(rows)}   "
                f"score {min(scores):.3f} a {max(scores):.3f}")
        draw.text((PAD, y + 7), head, fill=FG)
        y += HEADER_H
        for i, row in enumerate(rows):
            cx = PAD + (i % cols) * cell_w
            cy = y + (i // cols) * cell_h
            tile = load_tile(root, row["path"])
            if tile is None:
                missing += 1
                draw.rectangle([cx, cy, cx + TILE, cy + TILE], outline=MUTED)
            else:
                sheet.paste(tile, (cx, cy))
            draw.text((cx + 1, cy + TILE + 1),
                      f"{float(row['quality_score']):.3f}", fill=MUTED)
        y += lines * cell_h

    return sheet, missing


def main():
    parser = argparse.ArgumentParser(
        description="Monta folha de contato com amostra de cada estrato FIQA")
    parser.add_argument("--strata", default=str(HERE / "output" / "fiqa_strata.csv"))
    parser.add_argument("--root", required=True)
    parser.add_argument("--n", type=int, default=40,
                        help="amostras por estrato")
    parser.add_argument("--cols", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--stratum", choices=STRATA,
                        help="so um estrato, em vez dos tres")
    parser.add_argument("--output", default=str(HERE / "output" / "fiqa_sample.png"))
    args = parser.parse_args()

    wanted = [args.stratum] if args.stratum else STRATA
    rows = read_strata(args.strata, wanted)
    samples = []
    for name in wanted:
        if not rows[name]:
            print(f"estrato {name} sem linhas no CSV")
            continue
        samples.append((name, pick(rows[name], args.n, args.seed)))
    if not samples:
        return

    root = Path(args.root).resolve()
    sheet, missing = build_sheet(root, samples, args.cols, args.output)
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out)

    for name, chosen in samples:
        total = len(rows[name])
        print(f"{name:<7} {len(chosen)} de {total:,} frames")
    if missing:
        print(f"{missing} arquivo(s) nao abriram (moldura vazia na folha)")
    print(f"gravado em {out}  ({sheet.width}x{sheet.height})")


if __name__ == "__main__":
    main()
