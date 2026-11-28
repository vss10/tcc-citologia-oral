"""
06b_consolidar_bmcyt.py — junta os CSV devolvidos pela revisora (lotes do
05c_lotes_bmcyt.py) aos gabaritos e gera a tabela de rotulos por nucleo.

O CSV de resposta so tem (lote, item); quem diz a que nucleo cada item se
refere e o gabarito_XX.json, que ficou com voce. Este script faz essa ligacao
e confere tudo antes: lote completo, item repetido ou faltando, nucleo que
nao existe mais no geojson.

Uso:
    python 06b_consolidar_bmcyt.py --lotes revisao/revisao_9L \\
        --respostas revisao/revisao_9L/respostas/Avaliadora_A \\
        --dataset dados/dataset_9L/patches_9L --lamina 9L --out rotulos_9L.csv

Aceita respostas_lote_XX.csv e respostas_<LAMINA>_lote_XX.csv. Se houver
parcial (..._parcial_N.csv) e completo do mesmo lote, vale o completo. Mais
de uma revisora no mesmo lote vira mais de uma linha por nucleo (coluna
revisor).

--respostas pode apontar para a pasta com uma subpasta por avaliadora
(respostas/Avaliadora_A, respostas/Avaliadora_B, ...): os CSV das subpastas tambem sao lidos.
"""

import argparse
import csv
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

PADRAO = re.compile(r"respostas_(?:[^_]+_)?lote_(\d+)(?:_parcial_(\d+))?\.csv$")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lotes", required=True, help="pasta com gabarito_XX.json")
    ap.add_argument("--respostas", required=True, help="pasta com os CSV devolvidos")
    ap.add_argument("--dataset", required=True, help="pasta com pares png+geojson")
    ap.add_argument("--lamina", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    # ---- 1. escolhe um arquivo por (lote, revisor): completo vence parcial ----
    escolhido = {}
    for f in sorted(Path(args.respostas).rglob("*.csv")):   # uma subpasta por avaliadora
        m = PADRAO.search(f.name)
        if not m:
            print(f"ignorado (nome fora do padrao): {f.name}")
            continue
        linhas = list(csv.DictReader(open(f, encoding="utf-8-sig")))
        if not linhas:
            continue
        lote = int(m.group(1))
        for rev in {r["revisor"] for r in linhas}:
            meu = [r for r in linhas if r["revisor"] == rev]
            atual = escolhido.get((lote, rev))
            if atual is None or len(meu) > len(atual[1]):
                escolhido[(lote, rev)] = (f.name, meu)

    # ---- 2. liga cada resposta ao nucleo pelo gabarito ----
    feats = {}
    saida, problemas = [], []
    for (lote, rev), (nome_arq, linhas) in sorted(escolhido.items()):
        gab_f = Path(args.lotes) / f"gabarito_{lote:02d}.json"
        if not gab_f.exists():
            problemas.append(f"{nome_arq}: nao existe {gab_f.name}")
            continue
        gab = {g["item"]: g for g in json.load(open(gab_f, encoding="utf-8"))}
        vistos = Counter(int(r["item"]) for r in linhas)
        rep = sorted(k for k, v in vistos.items() if v > 1)
        falta = sorted(set(gab) - set(vistos))
        if rep:
            problemas.append(f"lote {lote:02d} ({rev}): itens repetidos {rep[:10]}")
        if falta:
            problemas.append(f"lote {lote:02d} ({rev}): {len(falta)} itens sem resposta")
        ultimo = {int(r["item"]): r for r in linhas}     # repetido: vale a ultima
        for item, r in sorted(ultimo.items()):
            g = gab.get(item)
            if g is None:
                problemas.append(f"lote {lote:02d}: item {item} nao esta no gabarito")
                continue
            if g["patch"] not in feats:
                p = Path(args.dataset) / f"{g['patch']}.geojson"
                feats[g["patch"]] = (json.load(open(p, encoding="utf-8"))["features"]
                                     if p.exists() else None)
            fs = feats[g["patch"]]
            if fs is None or g["indice_no_geojson"] >= len(fs):
                problemas.append(f"lote {lote:02d} item {item}: nucleo "
                                 f"{g['patch']}[{g['indice_no_geojson']}] nao existe")
                continue
            saida.append({
                "lamina": args.lamina, "patch": g["patch"],
                "indice_no_geojson": g["indice_no_geojson"],
                "nucleo": fs[g["indice_no_geojson"]].get("properties", {}).get("name", ""),
                "classe": r["codigo"], "classe_nome": r["classe"],
                "observacao": r["observacao"], "revisor": rev,
                "lote": f"{lote:02d}", "item": item, "tempo_ms": r["ms"]})

    with open(args.out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(saida[0]))
        w.writeheader()
        w.writerows(saida)

    # ---- 3. resumo ----
    print(f"{len(escolhido)} arquivos de resposta, {len(saida)} rotulos -> {args.out}")
    print("\nproblemas:" if problemas else "\nnenhum problema: todos os lotes completos")
    for p in problemas:
        print("  " + p)
    por_rev = defaultdict(list)
    for s in saida:
        por_rev[s["revisor"]].append(s)
    for rev, ss in por_rev.items():
        c = Counter(s["classe"] for s in ss)
        validos = len(ss) - c.get("NA", 0)
        print(f"\n{rev}: {len(ss)} nucleos, {len({s['lote'] for s in ss})} lotes")
        for cod, n in c.most_common():
            print(f"  {cod:3s} {n:5d}  {100 * n / len(ss):5.1f}%")
        print(f"  analisaveis (tudo menos NA): {validos}")
        obs = Counter(s["observacao"] for s in ss if s["observacao"])
        if obs:
            print("  observacoes: " + ", ".join(f"{k} ({v})" for k, v in obs.most_common(10)))


if __name__ == "__main__":
    main()
