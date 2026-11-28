"""
08_preparar_zero_shot.py — reamostra os patches para a resolucao em que os
modelos de PanNuke foram treinados, para o teste zero-shot.

Os patches estao na resolucao nativa do scanner (0.136905 um/px). CellViT, NuLite
e HoVer-Net foram treinados no PanNuke a ~0.25 um/px (40x). Sem reamostrar, o
modelo ve cada nucleo ~1.8x maior do que aprendeu e o teste mede a escala errada,
nao o modelo. Todos os modelos leem a MESMA pasta gerada aqui.

    2048 px * 0.136905 / 0.25 = 1121.5  ->  1122 px  (0.2499 um/px)

INTER_AREA: a interpolacao certa para reduzir (media da area, sem serrilhado).

Volta ao patch original (centro de pixel com centro de pixel, como o cv2.resize):
    x_orig = (x + 0.5) * 2048/1122 - 0.5
Caminho testado: salvar o contorno (cv2.findContours) no quadro de 1122 como saiu
do modelo e passar --escala-pred 2048/1122 ao 09_avaliar_segmentacao.py, que
aplica a formula acima. Fica gravado em escala.json.

Teto medido na 13NF (verdade reduzida a 1122 e devolvida, modelo "perfeito"):
SQ 0.957. Com cv2.INTER_NEAREST no lugar de INTER_NEAREST_EXACT o teto cai para
0.87-0.91: o INTER_NEAREST do OpenCV desloca meio pixel a cada resize. Nunca use
INTER_NEAREST para redimensionar mascara aqui.

Uso:
    python 08_preparar_zero_shot.py --gt dados/patches_9L \\
        --lista listas/zero_shot_9L_500.txt --out dados/zero_shot_0p25
"""

import argparse
import json
import sys
from pathlib import Path

import cv2


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gt", action="append", required=True,
                    help="pasta com os pares png+geojson (repita para cada lamina)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--lista", help="txt com um patch por linha; sem ela, todos")
    ap.add_argument("--mpp-origem", type=float, default=0.136905)
    ap.add_argument("--mpp-alvo", type=float, default=0.25)
    args = ap.parse_args()

    pngs = sorted(p for d in args.gt for p in Path(d).glob("*.png"))
    if args.lista:
        nomes = Path(args.lista).read_text("utf-8").split()
        faltam = set(nomes) - {p.stem for p in pngs}
        if faltam:
            sys.exit(f"PARE: {len(faltam)} patches da lista nao estao nas pastas --gt, "
                     f"ex.: {sorted(faltam)[:3]}")
        pngs = [p for p in pngs if p.stem in set(nomes)]
    if not pngs:
        sys.exit("PARE: nenhum png nas pastas --gt")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    tamanhos, feitos, pulados = set(), 0, 0
    for i, p in enumerate(pngs, 1):
        im = cv2.imread(str(p), cv2.IMREAD_COLOR)
        if im is None:
            sys.exit(f"PARE: nao consegui ler {p}")
        h, w = im.shape[:2]
        tamanhos.add((w, h))
        if len(tamanhos) > 1:
            sys.exit(f"PARE: patches de tamanhos diferentes {sorted(tamanhos)}; "
                     f"o fator de volta deixaria de ser um so")
        destino = out / p.name
        if destino.exists():
            pulados += 1
            continue
        nw = round(w * args.mpp_origem / args.mpp_alvo)
        nh = round(h * args.mpp_origem / args.mpp_alvo)
        cv2.imwrite(str(destino), cv2.resize(im, (nw, nh), interpolation=cv2.INTER_AREA))
        feitos += 1
        if i % 200 == 0:
            print(f"  {i}/{len(pngs)}")

    (w, h), = tamanhos
    nw = round(w * args.mpp_origem / args.mpp_alvo)
    nh = round(h * args.mpp_origem / args.mpp_alvo)
    escala = {
        "mpp_origem": args.mpp_origem,
        "mpp_alvo_pedido": args.mpp_alvo,
        "tamanho_origem": [w, h],
        "tamanho_alvo": [nw, nh],
        "mpp_alvo_real": round(args.mpp_origem * w / nw, 5),
        "volta_x": f"x_orig = (x + 0.5) * {w}/{nw} - 0.5",
        "volta_y": f"y_orig = (y + 0.5) * {h}/{nh} - 0.5",
        "escala_pred": f"{w}/{nw}",
    }
    (out / "escala.json").write_text(json.dumps(escala, indent=2), encoding="utf-8")
    print(f"{len(pngs)} patches: {feitos} reamostrados, {pulados} ja existiam")
    print(f"{w}x{h} -> {nw}x{nh}  ({escala['mpp_alvo_real']} um/px)  em {out}")


if __name__ == "__main__":
    main()
