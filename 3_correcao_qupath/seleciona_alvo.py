"""
seleciona_alvo.py — escolhe o conjunto de patches que soma um numero-alvo de
nucleos para anotar.

O problema que resolve: anotar patches quase vazios custa o mesmo tempo de
abrir, olhar e navegar, e rende quase nada. Selecionar so os densos resolveria
o rendimento mas enviesaria o conjunto para campos de detrito cristalino, que
em 9L sao os mais "cheios" e os piores. A solucao e sortear ao acaso dentro de
uma FAIXA de produtividade, o que mantem a amostragem nao-enviesada dentro da
faixa e e defensavel de escrever na metodologia.

Uso:
    python seleciona_alvo.py --medidas pool_anot/medidas.csv \
        --patches <dir dos patches> --geojson pool_anot/geojson \
        --alvo 2050 --out-patches sel_2050 --out-geojson anot_2050/geojson
"""

import argparse
import csv
import shutil
from collections import Counter
from pathlib import Path

import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--medidas", required=True)
    ap.add_argument("--patches", required=True, help="pasta com os PNG originais")
    ap.add_argument("--geojson", required=True, help="pasta com os geojson da pre-anotacao")
    ap.add_argument("--alvo", type=int, default=2050)
    ap.add_argument("--min-nuc", type=int, default=4,
                    help="piso de nucleos por patch: abaixo disso o custo fixo de "
                         "abrir e navegar nao se paga")
    ap.add_argument("--max-nuc", type=int, default=25,
                    help="teto: em 9L os patches muito cheios sao campos de "
                         "material cristalino, cheios de falso positivo")
    ap.add_argument("--out-patches", default="sel_alvo")
    ap.add_argument("--out-geojson", default="anot_alvo/geojson")
    ap.add_argument("--semente", type=int, default=42)
    args = ap.parse_args()

    cont = Counter()
    with open(args.medidas, encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            cont[r["patch"]] += 1

    todos = np.array(sorted(cont.values()))
    print(f"{len(cont)} patches com ao menos 1 nucleo, {todos.sum()} nucleos no total")
    print(f"  por patch: mediana={int(np.median(todos))}  p90={int(np.percentile(todos,90))}"
          f"  max={todos.max()}")

    elegiveis = [(p, n) for p, n in cont.items() if args.min_nuc <= n <= args.max_nuc]
    soma_el = sum(n for _, n in elegiveis)
    print(f"\nfaixa {args.min_nuc}-{args.max_nuc} nucleos: {len(elegiveis)} patches, "
          f"{soma_el} nucleos disponiveis")
    if soma_el < args.alvo:
        raise SystemExit(f"a faixa so oferece {soma_el} nucleos, menos que o alvo "
                         f"{args.alvo}. Alargue --max-nuc ou baixe --min-nuc.")

    rng = np.random.default_rng(args.semente)
    idx = rng.permutation(len(elegiveis))
    sel, total = [], 0
    for i in idx:
        p, n = elegiveis[i]
        sel.append((p, n))
        total += n
        if total >= args.alvo:
            break

    ns = np.array([n for _, n in sel])
    print(f"\nSELECIONADOS: {len(sel)} patches somando {total} nucleos")
    print(f"  por patch: min={ns.min()} mediana={int(np.median(ns))} max={ns.max()}")
    print(f"  rendimento: {total/len(sel):.1f} nucleos por patch "
          f"(contra 3.0 da selecao anterior)")

    dp, dg = Path(args.out_patches), Path(args.out_geojson)
    dp.mkdir(parents=True, exist_ok=True)
    dg.mkdir(parents=True, exist_ok=True)
    src_p, src_g = Path(args.patches), Path(args.geojson)
    faltando = 0
    for p, _ in sel:
        a, b = src_p / f"{p}.png", src_g / f"{p}.geojson"
        if not a.exists() or not b.exists():
            faltando += 1
            continue
        shutil.copy2(a, dp / a.name)
        shutil.copy2(b, dg / b.name)
    print(f"\ncopiado para {dp}/ e {dg}/" + (f"  ({faltando} faltando)" if faltando else ""))
    Path("selecao_alvo.txt").write_text(
        "\n".join(f"{p}\t{n}" for p, n in sorted(sel)), encoding="utf-8")
    print("lista em selecao_alvo.txt")


if __name__ == "__main__":
    main()
