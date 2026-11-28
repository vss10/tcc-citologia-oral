"""Grade de campos da lâmina e triagem: fundo e placas de células.

Tudo é feito numa miniatura de ~4 µm/pixel. A densidade óptica (DO) é medida em
relação à cor do fundo da própria lâmina, estimada na miniatura, e não em relação ao
branco: o critério do pré-processamento (saturação >= 12 e algum canal < 245) marcava
como corado todo o fundo azulado do scanner da 5L e manteve 9.960 de 9.960 campos.
"""

import math

import cv2
import numpy as np
from scipy import ndimage as ndi


def estimar_fundo(mini):
    """Cor do fundo (R, G, B): mediana dos pixels da cor mais frequente da miniatura.

    Num esfregaço o vidro sem células ocupa a maior parte da área, então a moda é o
    fundo. Só entram pixels claros, para que uma região escura fora da área
    digitalizada não seja tomada por fundo.
    """
    px = mini.reshape(-1, 3)
    if len(px) > 2_000_000:
        px = px[:: len(px) // 2_000_000]
    px = px[px.mean(axis=1) > 120]
    if not len(px):
        return np.array([255.0, 255.0, 255.0])
    q = (px // 4).astype(np.int64)
    chave = q[:, 0] * 4096 + q[:, 1] * 64 + q[:, 2]
    moda = np.bincount(chave).argmax()
    centro = np.array([moda // 4096, (moda // 64) % 64, moda % 64]) * 4 + 2
    perto = px[np.abs(px.astype(int) - centro).max(axis=1) <= 8]
    return np.median(perto, axis=0)


def mais_escuro(canal, ref, limiar_od):
    """Pixels cuja DO relativa ao fundo passa do limiar: log10(ref / pixel) > limiar,
    isto é, pixel < ref * 10^-limiar. Comparação em inteiros, sem criar matriz float."""
    return canal < ref * 10 ** (-limiar_od)


def _soma_por_campo(mascara, grade, fator):
    """Soma de `mascara` dentro de cada campo da grade (imagem integral)."""
    integral = cv2.integral(mascara.astype(np.uint8))
    H, W = mascara.shape
    passo = grade.campo_px / fator
    ys = np.minimum(H, np.round(np.arange(grade.linhas + 1) * passo).astype(int))
    xs = np.minimum(W, np.round(np.arange(grade.colunas + 1) * passo).astype(int))
    return (integral[ys[1:]][:, xs[1:]] - integral[ys[:-1]][:, xs[1:]]
            - integral[ys[1:]][:, xs[:-1]] + integral[ys[:-1]][:, xs[:-1]])


class Grade:
    """Campos de `campo_px` x `campo_px` no nível 0. O campo (l, c) começa em
    (c * campo_px, l * campo_px)."""

    def __init__(self, largura, altura, mpp, campo_um, margem_um):
        self.campo_px = max(1, round(campo_um / mpp))
        self.margem_px = max(0, round(margem_um / mpp))
        self.linhas = math.ceil(altura / self.campo_px)
        self.colunas = math.ceil(largura / self.campo_px)

    def origem(self, linha, coluna):
        return coluna * self.campo_px, linha * self.campo_px


def triar(mini, fator, mpp, grade, cfg_fundo, cfg_placas, excluir_placas):
    """Classifica cada campo como fundo, placa ou analisável.

    mini: miniatura RGB reduzida por `fator` em relação ao nível 0.
    Devolve dict com matrizes (linhas x colunas) `corado_um2`, `placa` e `manter`,
    a máscara de placas na miniatura e a cor do fundo.
    """
    um_px = mpp * fator                                 # µm por pixel da miniatura
    fundo = estimar_fundo(mini)

    corado = np.zeros(mini.shape[:2], bool)             # DO relativa > limiar em algum canal
    for k in range(3):
        corado |= mais_escuro(mini[..., k], fundo[k], cfg_fundo["limiar_od"])
    massa = mais_escuro(mini[..., 0], fundo[0], cfg_placas["limiar_od_vermelho"])
    massa = ndi.binary_fill_holes(ndi.binary_closing(massa, iterations=1))
    rotulos, _ = ndi.label(massa, structure=np.ones((3, 3)))
    area = np.bincount(rotulos.ravel()) * um_px ** 2
    area[0] = 0
    placa = (area > cfg_placas["area_min_um2"])[rotulos]

    corado_um2 = _soma_por_campo(corado, grade, fator) * um_px ** 2
    tem_placa = _soma_por_campo(placa, grade, fator) > 0
    com_material = corado_um2 >= cfg_fundo["area_min_um2"]
    manter = com_material & ~(tem_placa if excluir_placas else False)
    return dict(corado_um2=corado_um2, com_material=com_material, placa=tem_placa & com_material,
                manter=manter, mascara_placas=placa, fundo_rgb=[round(float(v), 1) for v in fundo])
