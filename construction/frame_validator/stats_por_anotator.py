import json
from collections import Counter
from pathlib import Path

ANNOTATIONS_DIR = Path("./annotations")
ASSIGNMENTS_FILE = Path("./assignments.json")


def main():
    files = sorted(ANNOTATIONS_DIR.glob("*.json"))
    por_anotador = Counter()
    com_erro = Counter()
    feitos = {}
    for f in files:
        data = json.loads(f.read_text())
        ann = data.get("annotator", "?")
        por_anotador[ann] += 1
        if data.get("errors"):
            com_erro[ann] += 1
        feitos[f.stem] = bool(data.get("errors"))

    # rodada atual: PIDs do assignments.json ja anotados / atribuidos
    rodada = {}
    criado = "?"
    if ASSIGNMENTS_FILE.exists():
        dados = json.loads(ASSIGNMENTS_FILE.read_text())
        criado = dados.get("created_at", "?")
        for ann, pids in dados.get("assignments", {}).items():
            feitos_r = [p for p in pids if p in feitos]
            rodada[ann] = (len(feitos_r), len(pids), sum(feitos[p] for p in feitos_r))

    nomes = set(por_anotador) | set(rodada)
    ordem = sorted(nomes, key=lambda a: (-por_anotador[a], a))
    cab = ("ANOTADOR", "ANOTADOS", "C/ ERRO", "RODADA ATUAL", "C/ ERRO RODADA")
    linhas = [(a, str(por_anotador[a]), str(com_erro[a]),
               "{}/{}".format(*rodada[a][:2]) if a in rodada else "-",
               str(rodada[a][2]) if a in rodada else "-") for a in ordem]
    rf = sum(v[0] for v in rodada.values())
    rt = sum(v[1] for v in rodada.values())
    re_ = sum(v[2] for v in rodada.values())
    total = ("TOTAL", str(sum(por_anotador.values())), str(sum(com_erro.values())), f"{rf}/{rt}", str(re_))
    larg = [max(len(r[i]) for r in [cab, total] + linhas) for i in range(5)]

    def fmt(r):
        return "  ".join([r[0].ljust(larg[0])] + [r[i].rjust(larg[i]) for i in range(1, 5)])

    sep = "-" * len(fmt(cab))
    print(fmt(cab))
    print(sep)
    for r in linhas:
        print(fmt(r))
    print(sep)
    print(fmt(total))
    print()
    print("ANOTADOS: PIDs anotados no total (todas as rodadas)")
    print("C/ ERRO: PIDs com pelo menos um frame marcado como erro")
    print(f"RODADA ATUAL: PIDs anotados / atribuidos no {ASSIGNMENTS_FILE.name} (criado em {criado})")
    print("C/ ERRO RODADA: PIDs da rodada atual com pelo menos um frame marcado como erro")


if __name__ == "__main__":
    main()
