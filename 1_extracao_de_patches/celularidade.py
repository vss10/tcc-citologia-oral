"""celularidade.py — indicador de celularidade de uma lâmina, para decidir se vale extraí-la.

Mede, num nível de baixa resolução da lâmina (nível 2 do .svs; cerca de 2,2 µm/pixel nas
lâminas de 0,136905 µm/pixel), a área dos pixels com cor de núcleo:

    sinal nuclear = OD_G - 0,25 OD_R > 0,15,    OD = -log10(RGB/255), por canal

e a devolve em mm². Leva poucos segundos por lâmina e evita uma noite de extração e
pré-anotação numa lâmina pobre. É um indicador aproximado, não calibrado contra contagens, e
não mede qualidade: uma lâmina rica pode ter foco ou coloração ruins. Antes de extrair, abra
alguns patches em resolução plena.

A área fora da região digitalizada (transparente no OpenSlide) é tratada como fundo branco.

Uso:
    python celularidade.py lamina1.svs lamina2.svs ...  [--nivel 2]
"""
import argparse
from pathlib import Path

import numpy as np
import openslide


def sinal_nuclear_mm2(caminho, nivel=2, faixa=2048):
    sl = openslide.OpenSlide(str(caminho))
    mpp = float(sl.properties[openslide.PROPERTY_NAME_MPP_X])
    ds = sl.level_downsamples[nivel]
    larg, alt = sl.level_dimensions[nivel]
    px = 0
    for y in range(0, alt, faixa):
        h = min(faixa, alt - y)
        rgba = np.asarray(sl.read_region((0, int(y * ds)), nivel, (larg, h)), dtype=np.float32)
        alfa = rgba[..., 3:4] / 255.0
        rgb = rgba[..., :3] * alfa + 255.0 * (1.0 - alfa)        # transparente -> branco
        od = -np.log10(np.clip(rgb / 255.0, 1e-3, 1.0))
        px += int(((od[..., 1] - 0.25 * od[..., 0]) > 0.15).sum())
    um_px = mpp * ds
    return px * um_px ** 2 / 1e6, um_px


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("laminas", nargs="+")
    ap.add_argument("--nivel", type=int, default=2)
    args = ap.parse_args()
    for p in args.laminas:
        mm2, um_px = sinal_nuclear_mm2(p, args.nivel)
        print(f"{Path(p).stem:>8}  {mm2:6.2f} mm2   (nivel {args.nivel}, {um_px:.2f} um/pixel)")


if __name__ == "__main__":
    main()
