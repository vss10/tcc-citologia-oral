"""
verificar_mpp.py — descobre o MPP EFETIVO dos seus patches.

O MPP da WSI (nivel 0) so vale para os patches se voce extraiu no nivel 0 sem
redimensionar. Qualquer resize no meio do caminho muda a escala, e o erro entra
AO QUADRADO nas areas em um2 — sem que nada de errado apareca no pipeline.

Este script reconstroi o patch a partir da WSI com varias hipoteses de extracao
e reporta qual bate.

Uso:
    python verificar_mpp.py --wsi 9L.svs --patch patches/9L_0_23.png

Requer: openslide-python  (pip install openslide-python; no Linux tambem
        precisa da lib do sistema: apt install libopenslide0)
"""

import argparse
import re
from pathlib import Path

import cv2
import numpy as np


def indices_do_nome(nome: str):
    """Extrai os dois ultimos numeros do nome do arquivo (ex: 9L_0_23 -> 0, 23)."""
    nums = re.findall(r"\d+", Path(nome).stem)
    if len(nums) < 2:
        raise SystemExit(f"nao consegui achar dois indices em '{nome}'")
    return int(nums[-2]), int(nums[-1])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--wsi", required=True)
    ap.add_argument("--patch", required=True)
    ap.add_argument("--indices", nargs=2, type=int, default=None,
                    help="sobrescreve os indices lidos do nome")
    args = ap.parse_args()

    import openslide

    s = openslide.OpenSlide(args.wsi)
    mpp0 = float(s.properties.get("openslide.mpp-x", 0)) or None
    down = s.level_downsamples
    print(f"mpp nivel 0: {mpp0}")
    print(f"downsamples: {tuple(round(d, 3) for d in down)}\n")

    meu = cv2.cvtColor(cv2.imread(args.patch), cv2.COLOR_BGR2RGB)
    P = meu.shape[0]
    if meu.shape[0] != meu.shape[1]:
        print(f"aviso: patch nao e quadrado ({meu.shape[:2]})")
    i, j = args.indices if args.indices else indices_do_nome(args.patch)
    print(f"patch {P}x{P}, indices lidos: {i}, {j}\n")

    # (nivel, tamanho lido nesse nivel). O patch final tem P px, entao
    # o fator de reducao aplicado foi read/P.
    candidatos = [
        (0, P), (0, 2 * P), (0, 4 * P),
        (1, P), (1, 2 * P),
        (2, P),
    ]

    print(f"{'nivel':>5} {'lido':>6} {'ordem':>6} {'mpp efetivo':>12} {'erro medio':>11}")
    print("-" * 46)

    res = []
    for nivel, read in candidatos:
        if nivel >= len(down):
            continue
        d = down[nivel]
        mpp_ef = mpp0 * d * (read / P) if mpp0 else None
        for ordem, (a, b) in (("i,j", (i, j)), ("j,i", (j, i))):
            # read_region: location SEMPRE em coordenadas do nivel 0
            loc = (int(a * read * d), int(b * read * d))
            try:
                reg = s.read_region(loc, nivel, (read, read)).convert("RGB")
            except Exception:
                continue
            reg = np.array(reg)
            if reg.shape[0] != P:
                reg = cv2.resize(reg, (P, P), interpolation=cv2.INTER_AREA)
            erro = float(np.abs(reg.astype(np.int16) - meu.astype(np.int16)).mean())
            res.append((erro, nivel, read, ordem, mpp_ef))
            m = f"{mpp_ef:.5f}" if mpp_ef else "?"
            print(f"{nivel:>5} {read:>6} {ordem:>6} {m:>12} {erro:>11.2f}")

    if not res:
        raise SystemExit("nenhuma leitura funcionou — confira o caminho da WSI")

    res.sort()
    erro, nivel, read, ordem, mpp_ef = res[0]
    print()
    if erro < 3:
        print(f"CONFIRMADO: nivel {nivel}, regiao {read}px, ordem {ordem}")
        print(f"  --mpp {mpp_ef:.5f}")
        if mpp_ef and mpp0:
            f = mpp_ef / mpp0
            if f > 1.01:
                print(f"  (os patches estao {f:.1f}x reduzidos em relacao ao nivel 0;")
                print(f"   usar {mpp0} daria areas {f**2:.0f}x menores que o real)")
    elif erro < 25:
        print(f"MELHOR PALPITE: nivel {nivel}, regiao {read}px, ordem {ordem}, "
              f"erro {erro:.1f}")
        print("  Erro moderado pode ser recompressao JPEG do patch salvo.")
        print("  Confira visualmente antes de confiar (--salvar abaixo).")
    else:
        print(f"NENHUMA HIPOTESE BATEU (menor erro: {erro:.1f})")
        print("  Provaveis causas: os indices no nome nao sao de tile, ha")
        print("  sobreposicao entre patches, ou houve um offset inicial.")
        print("  Caminho mais curto: abra o script que gerou os patches e")
        print("  procure por 'resize', 'level=' ou o tamanho da regiao lida.")

    # salva o par para conferencia visual
    d = down[nivel]
    a, b = (i, j) if ordem == "i,j" else (j, i)
    reg = np.array(
        s.read_region((int(a * read * d), int(b * read * d)), nivel, (read, read))
        .convert("RGB")
    )
    if reg.shape[0] != P:
        reg = cv2.resize(reg, (P, P), interpolation=cv2.INTER_AREA)
    lado = np.hstack([meu, np.full((P, 8, 3), 255, np.uint8), reg])
    cv2.imwrite("comparacao_mpp.jpg", cv2.cvtColor(lado, cv2.COLOR_RGB2BGR))
    print("\ncomparacao_mpp.jpg: seu patch a esquerda, reconstruido a direita")


if __name__ == "__main__":
    main()