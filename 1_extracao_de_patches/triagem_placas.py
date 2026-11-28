"""triagem_placas.py — acha as placas de células de uma lâmina e mede cada patch da grade.

Placa é um aglomerado de muitas células juntas. As avaliadoras não conseguem classificar
núcleos amontoados, e deixar a placa sem anotar dentro de um patch ensinaria o modelo de
segmentação que aqueles núcleos são fundo. Por isso o patch inteiro que toca uma placa sai
da anotação.

A análise é feita num nível de baixa resolução da lâmina (nível 2 do .svs; 4 µm/pixel na 5L):

    massa celular  = OD_R > --t-massa (citoplasma corado); fechamento de 1 px; buracos preenchidos
    placa          = componente conexo de massa com área > --a-placa µm²
    célula solta   = componente com área entre --a-min e --a-placa µm²
    sinal nuclear  = OD_G - 0,25 OD_R > 0,15

(OD = densidade óptica, -log10(RGB/255), por canal.)

Para cada patch da grade de extração (--patch pixels no nível 0, sem sobreposição, a mesma
grade do preprocessing_cytology) grava: área de placa, número de células soltas com centro
no patch e área de sinal nuclear fora de placa.

Com --n-permitidos N grava também a lista de patches a pré-anotar: os patches sem placa,
ordenados por células soltas e depois por sinal nuclear fora de placa, os N primeiros; dessa
lista saem os patches de borda incompleta (última linha/coluna da grade, completados com
branco na extração). É a lista que o 02b_preanotar_unet.py recebe em --lista (ou o
inferencia_continua.sh em permitidos.txt) e o 04b_montar_anotacao.py em --permitidos.

Usado na 5L com os valores padrão (T_MASSA 0,20; A_PLACA 6000 µm², pois 15000 deixou passar
placa média; A_MIN 300 µm²) e --n-permitidos 1500: 1496 patches.

Uso:
    python triagem_placas.py --wsi 5L.svs --nome 5L --mpp 0.2505 --patch 1120 \\
        --saida triagem_5L --n-permitidos 1500

Grave a saída fora da pasta da extração (que recusa uma pasta de lâmina já existente).

Saídas em --saida: placas_<nome>.csv, placas_<nome>.jpg (miniatura com as placas em vermelho,
só para conferência) e, com --n-permitidos, permitidos_<nome>.txt (um "<patch>.png" por linha).
"""
import argparse
import csv
from pathlib import Path

import numpy as np
import openslide
from PIL import Image
from scipy import ndimage as ndi


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--wsi", required=True, help="arquivo da lâmina (.svs)")
    ap.add_argument("--nome", help="prefixo dos patches (padrão: nome do arquivo sem extensão)")
    ap.add_argument("--mpp", type=float,
                    help="µm/pixel do nível 0 (padrão: o registrado no arquivo)")
    ap.add_argument("--patch", type=int, required=True,
                    help="lado do patch em pixels do nível 0 (5L: 1120; 9L e 13NF: 2048)")
    ap.add_argument("--nivel", type=int, default=2, help="nível da pirâmide analisado")
    ap.add_argument("--t-massa", type=float, default=0.20)
    ap.add_argument("--a-placa", type=float, default=6000.0, help="µm²")
    ap.add_argument("--a-min", type=float, default=300.0, help="µm²")
    ap.add_argument("--saida", required=True)
    ap.add_argument("--n-permitidos", type=int, default=0)
    args = ap.parse_args()

    saida = Path(args.saida)
    saida.mkdir(parents=True, exist_ok=True)
    nome = args.nome or Path(args.wsi).stem
    sl = openslide.OpenSlide(args.wsi)
    mpp = args.mpp or float(sl.properties[openslide.PROPERTY_NAME_MPP_X])
    ds = sl.level_downsamples[args.nivel]
    um_px = mpp * ds
    rgb = np.asarray(sl.read_region((0, 0), args.nivel, sl.level_dimensions[args.nivel])
                     .convert("RGB"))
    od = -np.log10(np.clip(rgb.astype(np.float32) / 255.0, 1e-3, 1.0))
    massa = od[..., 0] > args.t_massa
    massa = ndi.binary_fill_holes(ndi.binary_closing(massa, iterations=1))
    lbl, n = ndi.label(massa, structure=np.ones((3, 3)))
    area = np.bincount(lbl.ravel()) * um_px ** 2
    area[0] = 0
    placa_id = area > args.a_placa
    placa = placa_id[lbl]
    solto = (area > args.a_min) & ~placa_id
    sinal = (od[..., 1] - 0.25 * od[..., 0]) > 0.15

    coms = ndi.center_of_mass(np.ones_like(lbl), lbl, np.arange(1, n + 1))
    b = args.patch / ds
    larg0, alt0 = sl.dimensions
    nl, nc = int(np.ceil(alt0 / args.patch)), int(np.ceil(larg0 / args.patch))
    cel = np.zeros((nl, nc), int)
    for i, (cy, cx) in enumerate(coms, 1):
        if solto[i]:
            cel[min(int(cy // b), nl - 1), min(int(cx // b), nc - 1)] += 1

    linhas = []
    for r in range(nl):
        for c in range(nc):
            y0, y1, x0, x1 = int(r * b), int((r + 1) * b), int(c * b), int((c + 1) * b)
            p = placa[y0:y1, x0:x1]
            s = sinal[y0:y1, x0:x1] & ~p
            linhas.append(dict(patch=f"{nome}_{r}_{c}", row=r, col=c,
                               placa_um2=round(float(p.sum() * um_px ** 2)),
                               celulas_soltas=int(cel[r, c]),
                               sinal_fora_placa_um2=round(float(s.sum() * um_px ** 2))))
    with open(saida / f"placas_{nome}.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, list(linhas[0]))
        w.writeheader()
        w.writerows(linhas)

    tem_placa = np.array([l["placa_um2"] > 0 for l in linhas])
    print(f"T_MASSA {args.t_massa}  A_PLACA {args.a_placa:.0f} um2: {placa_id.sum()} placas, "
          f"{tem_placa.sum()} de {len(linhas)} patches tocam placa")
    a = area[1:][area[1:] > args.a_min]
    print("area dos componentes (um2): p50 %.0f p90 %.0f p99 %.0f max %.0f"
          % tuple(np.percentile(a, [50, 90, 99, 100])))
    cs = np.array([l["celulas_soltas"] for l in linhas])
    livres = ~tem_placa
    print(f"patches sem placa: {livres.sum()}; celulas soltas neles: p50 {np.median(cs[livres]):.0f} "
          f"p90 {np.percentile(cs[livres], 90):.0f}; com >= 10: {(cs[livres] >= 10).sum()}")

    if args.n_permitidos:
        sem_placa = [l for l in linhas if l["placa_um2"] == 0]
        sem_placa.sort(key=lambda l: (l["celulas_soltas"], l["sinal_fora_placa_um2"]), reverse=True)
        topo = sem_placa[:args.n_permitidos]
        # patch de borda incompleta: passa do fim da lâmina (a extração completa com branco)
        borda = [l for l in topo if (l["row"] + 1) * args.patch > alt0
                 or (l["col"] + 1) * args.patch > larg0]
        final = [l for l in topo if l not in borda]
        (saida / f"permitidos_{nome}.txt").write_text(
            "".join(f"{l['patch']}.png\n" for l in final), encoding="utf-8")
        print(f"permitidos: {len(final)} patches ({len(borda)} de borda incompleta retirados "
              f"dos {len(topo)} primeiros)")

    vis = rgb.copy()
    vis[placa] = (vis[placa] * 0.4 + np.array([255, 0, 0]) * 0.6).astype(np.uint8)
    im = Image.fromarray(vis)
    im.thumbnail((2400, 2400))
    im.save(saida / f"placas_{nome}.jpg", quality=85)


if __name__ == "__main__":
    main()
