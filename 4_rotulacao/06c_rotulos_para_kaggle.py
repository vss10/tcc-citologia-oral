"""06c_rotulos_para_kaggle.py — junta os rotulos consolidados das laminas em um pacote unico
(pasta dados/rotulos_para_kaggle; o nome ficou do envio para a maquina de treino).

Le revisao/revisao_<L>/rotulos_<L>.csv (saida do 06b, uma linha por nucleo) e grava em
dados/rotulos_para_kaggle/ um CSV por lamina, com as mesmas colunas, e um LEIAME.

Unica alteracao nos dados: na 9L a cariolise nao era opcao nos lotes, e a revisora a registrou
como OA com "CL" na observacao. Esses nucleos passam para classe CL ("Cariólise"); a observacao
original fica preservada.

Uso:
    python 06c_rotulos_para_kaggle.py --raiz <pasta de trabalho>
"""
import csv
from collections import Counter
from pathlib import Path

TCC = None    # pasta de trabalho, definida por --raiz em main()
SAIDA = None
LAMINAS = ("9L", "13NF", "5L")
NOMES = {"MN": "Micronúcleo", "BR": "Broto nuclear", "PN": "Picnose", "CR": "Cariorrexe",
         "BN": "Binucleada", "OA": "Outras / normal", "NA": "Não analisar", "CL": "Cariólise"}


def main():
    global TCC, SAIDA
    import argparse
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--raiz", required=True,
                    help="pasta de trabalho com revisao/revisao_<L>/rotulos_<L>.csv; "
                         "a saida vai para <raiz>/dados/rotulos_para_kaggle")
    TCC = Path(ap.parse_args().raiz).resolve()
    SAIDA = TCC / "dados" / "rotulos_para_kaggle"
    SAIDA.mkdir(parents=True, exist_ok=True)
    resumo = []
    for lam in LAMINAS:
        src = TCC / "revisao" / f"revisao_{lam}" / f"rotulos_{lam}.csv"
        rows = list(csv.DictReader(open(src, encoding="utf-8-sig")))
        chaves = [(r["patch"], r["indice_no_geojson"]) for r in rows]
        assert len(chaves) == len(set(chaves)), f"{lam}: nucleo com mais de um rotulo"
        convertidos = 0
        for r in rows:
            if lam == "9L" and r["classe"] == "OA" and r["observacao"].strip().upper() == "CL":
                r["classe"], r["classe_nome"] = "CL", NOMES["CL"]
                convertidos += 1
            assert r["classe"] in NOMES, (lam, r["classe"])
        with open(SAIDA / f"rotulos_{lam}.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
        c = Counter(r["classe"] for r in rows)
        revs = Counter(r["revisor"] for r in rows)
        resumo.append((lam, len(rows), c, revs, convertidos))
        print(f"{lam}: {len(rows)} nucleos | " + " ".join(f"{k} {v}" for k, v in c.most_common())
              + (f" | {convertidos} OA+obs CL -> CL" if convertidos else ""))

    linhas = [
        "ROTULOS DE CLASSE DOS NUCLEOS — laminas 9L, 13NF e 5L",
        "=" * 54,
        "",
        "Um CSV por lamina, uma linha por nucleo anotado. Cada nucleo tem UMA classe, dada por uma",
        "avaliadora. Criterios: ensaio de micronucleo em celulas bucais (Bolognesi et al., 2013),",
        "na forma operacional definida pelo laboratorio que fez a rotulacao.",
        "",
        "Colunas",
        "-------",
        "lamina, patch, indice_no_geojson  identificam o nucleo: posicao dele na lista \"features\" de",
        "                                  patches_<L>/<patch>.geojson (comeca em 0)",
        "nucleo                            nome do objeto no geojson",
        "classe, classe_nome               rotulo (codigos abaixo)",
        "observacao                        texto livre da avaliadora",
        "revisor, lote, item               quem rotulou e onde o nucleo estava nos lotes HTML",
        "tempo_ms                          tempo gasto no item (inclui pausas)",
        "",
        "Codigos",
        "-------",
    ] + [f"  {k}  {v}" for k, v in NOMES.items()] + [
        "",
        "NA = nao analisar (celula sobreposta ou deformada, nucleo cortado na borda, desfocado, ou",
        "objeto que nao e nucleo). Fica fora da frequencia das anomalias; no treino e uma classe",
        "prevista (docs/DESENHO.md). O contorno continua valendo para a segmentacao.",
        "",
        "Na 9L a cariolise nao era opcao nos lotes; a avaliadora a registrou como OA com \"CL\" na",
        "observacao. Esses nucleos ja estao com classe CL aqui.",
        "",
        "Contagens",
        "---------",
    ]
    for lam, n, c, revs, conv in resumo:
        linhas.append(f"{lam}: {n} nucleos | " + "  ".join(f"{k} {v}" for k, v in c.most_common()))
        linhas.append("      avaliadoras: " + ", ".join(f"{k} ({v})" for k, v in revs.most_common()))
    (SAIDA / "LEIAME_rotulos.txt").write_text("\n".join(linhas) + "\n", encoding="utf-8")
    print("->", SAIDA)


if __name__ == "__main__":
    main()
