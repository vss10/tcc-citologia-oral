"""
11_sobreposicoes.py — desenha verdade (verde) e previsao (vermelho) sobre o
patch original de 2048 px, para conferir a olho escala e contorno.

A previsao passa pela mesma conversao do 09_avaliar_segmentacao.py
(--escala-pred): x_orig = (x + 0.5) * escala - 0.5. Se a escala estiver
errada, o vermelho sai deslocado ou encolhido em relacao ao verde.

Uso:
    python 11_sobreposicoes.py --gt dados/patches_9L \\
        --pred resultados/zero_shot/cellvit/geojson_0p25 --escala-pred 2048/1122 \\
        --lista listas/zero_shot_9L_500.txt --max 5 \\
        --out resultados/zero_shot/cellvit/sobreposicoes
"""

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

VERDE, VERMELHO = (0, 200, 0), (0, 0, 255)      # BGR


def ler_feats(path):
    data = json.loads(Path(path).read_text("utf-8"))
    if isinstance(data, dict):
        data = data.get("features", [data] if data.get("type") == "Feature" else [])
    return data


def aneis(feats, escala=None):
    for f in feats:
        g = f.get("geometry")
        if not g or g["type"] not in ("Polygon", "MultiPolygon"):
            continue
        polys = [g["coordinates"]] if g["type"] == "Polygon" else g["coordinates"]
        for rings in polys:
            for r in rings:
                xy = np.asarray(r, np.float64)[:, :2]
                if escala:
                    xy = (xy + 0.5) * escala - 0.5
                yield np.round(xy).astype(np.int32)


def fracao(s):
    a, _, b = s.partition("/")
    return float(a) / float(b) if b else float(a)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gt", required=True, help="pasta com os pares png+geojson")
    ap.add_argument("--pred", required=True, help="pasta de geojson previstos")
    ap.add_argument("--out", required=True)
    ap.add_argument("--escala-pred", type=fracao, default=None)
    ap.add_argument("--lista", help="txt com um patch por linha")
    ap.add_argument("--patches", nargs="*", default=[], help="nomes avulsos")
    ap.add_argument("--max", type=int, help="so os N primeiros da lista")
    ap.add_argument("--espessura", type=int, default=2)
    args = ap.parse_args()

    nomes = list(args.patches)
    if args.lista:
        nomes += Path(args.lista).read_text("utf-8").split()[:args.max]
    if not nomes:
        sys.exit("PARE: passe --lista ou --patches")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    for nome in nomes:
        png = Path(args.gt) / f"{nome}.png"
        pred = Path(args.pred) / f"{nome}.geojson"
        if not pred.exists():
            print(f"  {nome}: sem previsao, pulei")
            continue
        im = cv2.imread(str(png), cv2.IMREAD_COLOR)
        gt = ler_feats(png.with_suffix(".geojson"))
        pr = ler_feats(pred)
        cv2.polylines(im, list(aneis(gt)), True, VERDE, args.espessura, cv2.LINE_AA)
        cv2.polylines(im, list(aneis(pr, args.escala_pred)), True, VERMELHO, args.espessura, cv2.LINE_AA)
        texto = f"{nome}  GT {len(gt)}  previsto {len(pr)}"
        cv2.putText(im, texto, (20, 60), cv2.FONT_HERSHEY_SIMPLEX, 1.6, (0, 0, 0), 6, cv2.LINE_AA)
        cv2.putText(im, texto, (20, 60), cv2.FONT_HERSHEY_SIMPLEX, 1.6, (255, 255, 255), 2, cv2.LINE_AA)
        cv2.imwrite(str(out / f"{nome}.png"), im)
        print(f"  {nome}: GT {len(gt)}, previsto {len(pr)}")
    print(f"em {out}")


if __name__ == "__main__":
    main()
