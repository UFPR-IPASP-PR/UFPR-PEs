import argparse
import json
from pathlib import Path

FAIXAS = ["easy", "medium", "hard"]
INSTRUMENTO = "arcface"

# Numbers presented in the SIBGRAPI 2026 paper/talk (UFPR-PEs, arXiv 2608.30688).
# Only what the paper reports; None = not reported. Rounded as published.
PAPER = {
    "n": {"easy": 240085, "medium": 280008, "hard": 27426},
    "auc": {
        "arcface": {"easy": 1.0, "medium": 0.999, "hard": 0.440},
        "adaface": {"hard": 0.991},
        "kprpe": {"hard": 0.980},
        "lvface": {"hard": 0.943},
    },
    "rank_1": {"arcface": {"hard": 0.19}},
}


def load(run, model, pattern):
    path = Path(run) / pattern.format(model=model)
    return json.loads(path.read_text()) if path.is_file() else None


def fmt(x, nd=4):
    return "—" if x is None else f"{x:.{nd}f}"


def ic(b):
    lo, hi = b.get("rank_1_ic95") or (None, None)
    return "" if lo is None else f" [{lo:.3f}, {hi:.3f}]"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True, help="output dir of the evaluation (e.g. output_v1full)")
    ap.add_argument("--pattern", default="report_cs_{model}.json")
    ap.add_argument("--models", nargs="+", default=["arcface", "adaface", "lvface", "kprpe"])
    ap.add_argument("--ref", default="", help="older run to put side by side (e.g. output)")
    ap.add_argument("--ref-pattern", default="report_similaridade_{model}.json")
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    reports = {m: load(args.run, m, args.pattern) for m in args.models}
    missing = [m for m, r in reports.items() if r is None]
    reports = {m: r for m, r in reports.items() if r is not None}
    if not reports:
        raise SystemExit(f"no report found in {args.run}")
    refs = {m: load(args.ref, m, args.ref_pattern) for m in args.models} if args.ref else {}
    any_r = next(iter(reports.values()))
    strata = any_r["estratos_de"]

    L = [f"# Resultados — {Path(args.run).name}", ""]
    L += ["## Configuração", "",
          f"- Queries avaliadas: **{any_r['n_frames']:,}** | identidades: **{any_r['n_identidades']:,}** | "
          f"galeria: **{any_r['n_galeria']:,}** embeddings",
          f"- Estratos por {strata.get('eixo')}: easy ≥ {strata.get('easy')}, hard ≤ {strata.get('hard')}, "
          f"definidos pelo {strata.get('baseline')} (`{strata.get('weights')}`)",
          f"- Impostores por query: {any_r.get('impostores_por_frame')}"]
    if missing:
        L.append(f"- Sem relatório (não avaliados): {', '.join(missing)}")
    L += ["", "Queries por estrato:", "", "| estrato | este run | paper |", "|---|---|---|"]
    for f in FAIXAS:
        n = any_r["por_estrato"][f]["total"]["n_frames"]
        L.append(f"| {f} | {n:,} | {PAPER['n'][f]:,} |")

    L += ["", "## Métricas por modelo e estrato", ""]
    head = "| modelo | estrato | n | AUC | EER | rank-1 [IC95] | rank-5 | AUC paper | rank-1 paper |"
    if refs:
        head += " AUC ref | rank-1 ref |"
    L += [head, "|" + "---|" * (head.count("|") - 1)]
    for m, r in reports.items():
        label = f"{m} ⚠️" if m == INSTRUMENTO else m
        for f in FAIXAS:
            b = r["por_estrato"][f]["total"]
            if b is None:
                continue
            row = (f"| {label} | {f} | {b['n_frames']:,} | {fmt(b['auc'])} | {fmt(b['eer'])} | "
                   f"{fmt(b['cmc']['rank_1'])}{ic(b)} | {fmt(b['cmc']['rank_5'])} | "
                   f"{fmt(PAPER['auc'].get(m, {}).get(f), 3)} | {fmt(PAPER['rank_1'].get(m, {}).get(f), 2)} |")
            if refs:
                rb = (refs.get(m) or {}).get("por_estrato", {}).get(f, {}).get("total")
                row += f" {fmt(rb and rb['auc'])} | {fmt(rb and rb['cmc']['rank_1'])} |"
            L.append(row)
    L += ["", f"⚠️ **{INSTRUMENTO}** definiu os estratos (e foi usado na construção do dataset): "
          "suas métricas dentro de cada estrato são circulares por construção. "
          "Servem só para comparar com o paper, não para comparar com os outros modelos."]

    for f in FAIXAS:
        grupos = sorted(any_r["por_estrato"][f]["grupos"])
        if not grupos:
            continue
        L += ["", f"## Rank-1 por raça/cor — {f}", "",
              "| modelo | " + " | ".join(grupos) + " |", "|---" * (len(grupos) + 1) + "|"]
        for m, r in reports.items():
            cells = []
            for g in grupos:
                gb = r["por_estrato"][f]["grupos"].get(g)
                cells.append(f"{gb['cmc']['rank_1']:.4f}{ic(gb)}" if gb else "—")
            L.append(f"| {m} | " + " | ".join(cells) + " |")
        ids = " | ".join(str(any_r["por_estrato"][f]["grupos"][g]["n_identidades"]) for g in grupos)
        L.append(f"| *identidades* | {ids} |")

    hard = any_r["por_estrato"]["hard"]["grupos"]
    L += ["", "## FPIR mínimo resolvível por grupo — hard", "",
          "Abaixo deste FPIR a curva DET do grupo é artefato do tamanho da amostra.", "",
          "| grupo | identidades | FPIR mínimo |", "|---|---|---|"]
    L += [f"| {g} | {hard[g]['n_identidades']} | {hard[g]['fpir_minimo_resolvivel']:.2e} |" for g in sorted(hard)]

    text = "\n".join(L) + "\n"
    out = Path(args.out or Path(args.run) / "RESULTADOS.md")
    out.write_text(text, encoding="utf-8")
    print(text)
    print(f">>> {out}")


if __name__ == "__main__":
    main()
