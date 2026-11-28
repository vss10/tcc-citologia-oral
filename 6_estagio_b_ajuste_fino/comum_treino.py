"""
comum_treino.py — funcoes usadas por mais de um script de treino/avaliacao.

    classes()        le comum/classes.json (fonte unica das classes, configuracoes e mpp)
    ler_feats()      le um geojson (FeatureCollection ou lista), igual ao 09
    rasterizar_09()  mesma rasterizacao do 09_avaliar_segmentacao.py (np.round, o ultimo
                     poligono vence, buraco = 0), devolvendo tambem qual feature virou
                     cada rotulo do mapa
    achar_lamina()   acha a pasta de patches e o CSV de rotulos de uma lamina
    ler_rotulos()    {(patch, indice_no_geojson): codigo da classe}

Nada aqui depende do repositorio do CellViT/NuLite.
"""

import csv
import json
from pathlib import Path

import cv2
import numpy as np

RAIZ_REPO = Path(__file__).resolve().parents[1]
CLASSES_JSON = RAIZ_REPO / "comum" / "classes.json"

# contagens da tabela de docs/DESENHO.md (campos, nucleos, lado do png)
ESPERADO = {"9L": (1050, 2009, 2048), "13NF": (323, 2176, 2048), "5L": (183, 2580, 1120)}

# nome do tipo de tecido unico (o ramo de tecido do CellViT exige pelo menos um)
TECIDO = "MucosaOral"


def classes(path=None):
    """dict com: ids {id: codigo}, codigos {codigo: id}, nomes, anomalias, configuracoes,
    mpp_modelo, mpp_laminas, validacao e o bloco 'classes' cru (para o meta.json)."""
    d = json.loads(Path(path or CLASSES_JSON).read_text(encoding="utf-8"))
    ids = {int(k): v["codigo"] for k, v in d["classes"].items()}
    return dict(
        ids=ids,
        codigos={v: k for k, v in ids.items()},
        nomes={int(k): v["nome"] for k, v in d["classes"].items()},
        anomalias=list(d["anomalias"]),
        configuracoes=d["configuracoes"],
        mpp_modelo=float(d["mpp_modelo"]),
        mpp_laminas={k: float(v) for k, v in d["mpp_laminas"].items()},
        validacao=d["validacao"],
        bruto=d["classes"],
    )


def ler_feats(path):
    """lista de Features (igual ao ler_feats do 09)"""
    data = json.loads(Path(path).read_text("utf-8"))
    if isinstance(data, dict):
        data = data.get("features", [data] if data.get("type") == "Feature" else [])
    return data


def rasterizar_09(feats, shape, escala=None):
    """Igual ao rasterizar do 09 (mesmo desenho, mesma ordem). Devolve (lbl, origem):
    lbl int32 com rotulos 1..n e origem[n] = indice da Feature que gerou o rotulo n."""
    lbl = np.zeros(shape, np.int32)
    origem = {}
    n = 0
    for idx, f in enumerate(feats):
        g = f.get("geometry")
        if not g or g["type"] not in ("Polygon", "MultiPolygon"):
            continue
        n += 1
        origem[n] = idx
        polys = [g["coordinates"]] if g["type"] == "Polygon" else g["coordinates"]
        for rings in polys:
            for i, r in enumerate(rings):
                xy = np.asarray(r, np.float64)[:, :2]
                if escala:
                    xy = (xy + 0.5) * escala - 0.5
                cv2.fillPoly(lbl, [np.round(xy).astype(np.int32)], n if i == 0 else 0)
    return lbl, origem


def achar_lamina(dados, lamina, patches=None, rotulos=None):
    """(pasta de patches, csv de rotulos). Aceita o layout do notebook
    (dados/dataset_9L/patches_9L, dados/rotulos_para_kaggle/rotulos_9L.csv) e o layout
    simplificado (dados/patches_9L, dados/rotulos/rotulos_9L.csv)."""
    dados = Path(dados)
    if patches is None:
        for c in (dados / f"patches_{lamina}", dados / f"dataset_{lamina}" / f"patches_{lamina}"):
            if c.is_dir():
                patches = c
                break
    if rotulos is None:
        for c in (dados / "rotulos_para_kaggle" / f"rotulos_{lamina}.csv",
                  dados / "rotulos" / f"rotulos_{lamina}.csv",
                  dados / f"rotulos_{lamina}.csv"):
            if c.is_file():
                rotulos = c
                break
    if patches is None or not Path(patches).is_dir():
        raise SystemExit(f"PARE: nao achei a pasta de patches da {lamina} em {dados} "
                         f"(procurei patches_{lamina} e dataset_{lamina}/patches_{lamina}); "
                         f"passe --patches {lamina}=<pasta>")
    if rotulos is None or not Path(rotulos).is_file():
        raise SystemExit(f"PARE: nao achei rotulos_{lamina}.csv em {dados} "
                         f"(procurei rotulos_para_kaggle/, rotulos/ e a raiz); "
                         f"passe --rotulos {lamina}=<csv>")
    return Path(patches), Path(rotulos)


def ler_rotulos(csv_path):
    """{(patch, indice_no_geojson): codigo}; para se houver nucleo com dois rotulos"""
    out = {}
    with open(csv_path, encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            k = (r["patch"], int(r["indice_no_geojson"]))
            if k in out:
                raise SystemExit(f"PARE: {csv_path}: nucleo {k} com mais de um rotulo")
            out[k] = r["classe"].strip()
    return out


def pares_chave_valor(lista, nome):
    """['9L=C:/x', ...] -> {'9L': 'C:/x'}"""
    out = {}
    for s in lista or []:
        k, sep, v = s.partition("=")
        if not sep:
            raise SystemExit(f"PARE: {nome} tem que ser LAMINA=caminho, veio {s!r}")
        out[k] = v
    return out
