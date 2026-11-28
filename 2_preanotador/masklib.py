"""
masklib.py — utilidades para pipeline de máscaras em citologia bucal.

Dependencias: numpy, opencv-python, scikit-image, tifffile
(Nao usa shapely/rasterio de proposito: menos atrito de instalacao.)

Convencoes do projeto
---------------------
* Label map = uint16, 0 = fundo, 1..N = instancias.
* Para cada patch existem DOIS label maps alinhados:
      <stem>_cyt.png   citoplasma / celula inteira
      <stem>_nuc.png   nucleo
  IDs iguais nos dois arquivos = mesma celula.
  Nucleos sem citoplasma (nucleos desnudos) recebem IDs a partir de
  NAKED_OFFSET e nao existem no _cyt.
* GeoJSON = formato de intercambio com o QuPath.
"""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np

NAKED_OFFSET = 10000  # IDs >= isto sao nucleos desnudos (sem citoplasma)


# --------------------------------------------------------------------------
# 1. Preparo de canais para o Cellpose
# --------------------------------------------------------------------------
def rgb_to_od(rgb: np.ndarray) -> np.ndarray:
    """Converte RGB uint8 para densidade optica (Beer-Lambert)."""
    x = np.clip(rgb.astype(np.float32) / 255.0, 1e-3, 1.0)
    return -np.log10(x)


def stretch(
    x: np.ndarray, mask: np.ndarray | None = None, hi: float = 99.0
) -> np.ndarray:
    """
    Normaliza para 0-255 uint8.

    `mask` restringe o calculo do percentil aos pixels corados. Isso importa:
    um patch de citologia e ~95% fundo, entao percentil sobre a imagem inteira
    cai dentro do fundo e satura todo o material corado.
    """
    ref = x[mask] if mask is not None and mask.any() else x
    b = np.percentile(ref, hi)
    if b < 1e-6:
        return np.zeros(x.shape, np.uint8)
    return np.clip(x / b * 255, 0, 255).astype(np.uint8)


# Coeficiente de unmixing: quanto da absorcao no vermelho subtrair do verde
# para cancelar o citoplasma. Calibrado no patch de referencia:
#     nucleo      OD_R=0.70 OD_G=0.37  -> 0.37 - 0.25*0.70 = +0.20
#     citoplasma  OD_R=0.47 OD_G=0.09  -> 0.09 - 0.25*0.47 = -0.03
#     cito denso  OD_R=0.62 OD_G=0.14  -> 0.14 - 0.25*0.62 = -0.02
# Ou seja: nucleo positivo, citoplasma (fino OU denso) negativo.
K_UNMIX = 0.25


def make_channels(rgb: np.ndarray, k: float = K_UNMIX) -> np.ndarray:
    """
    Constroi uma imagem 3-canais desenhada para o Cellpose:

        canal R = todo material corado          -> sinal de CITOPLASMA
        canal G = verde menos k*vermelho        -> sinal de NUCLEO
        canal B = 0

    Racional (coloracao tipo Papanicolaou em tom ciano): o citoplasma ciano
    absorve forte no vermelho e pouco no verde; o nucleo azul escuro absorve
    nos dois. Usar OD_G puro NAO basta — citoplasma denso tambem escurece o
    verde. Subtrair uma fracao de OD_R cancela essa contribuicao, que e
    exatamente um unmixing linear de duas cores.

    Se a sua coloracao ou scanner diferirem, recalibre `k` com
    `estimar_k()` em 3-4 patches antes de rodar em lote.
    """
    od = rgb_to_od(rgb)
    stained = od[..., 0] > 0.15  # material corado, exclui fundo

    cyto_signal = od[..., 0]
    nuc_signal = np.clip(od[..., 1] - k * od[..., 0], 0, None)

    out = np.zeros(rgb.shape[:2] + (3,), np.uint8)
    out[..., 0] = stretch(cyto_signal, stained)
    out[..., 1] = stretch(nuc_signal, stained)
    return out


def estimar_k(rgb: np.ndarray, pts_nucleo, pts_cito, r: int = 4) -> float:
    """
    Estima o coeficiente de unmixing a partir de pontos clicados.

    pts_nucleo / pts_cito = listas de (y, x) em regioes inequivocas.
    Retorna o k que anula o citoplasma preservando o nucleo.
    """
    od = rgb_to_od(rgb)

    def med(pts):
        vals = [od[y - r:y + r, x - r:x + r].reshape(-1, 3) for y, x in pts]
        return np.median(np.vstack(vals), axis=0)

    n, c = med(pts_nucleo), med(pts_cito)
    k = c[1] / c[0]                      # anula o citoplasma
    margem = (n[1] - k * n[0]) / max(n[1], 1e-6)
    print(f"k estimado = {k:.3f}  (sinal nuclear preservado: {margem:.0%})")
    if margem < 0.3:
        print("  AVISO: margem baixa. Nucleo e citoplasma mal separados nesta "
              "coloracao — considere segmentar nucleo por modelo treinado em "
              "vez de confiar no canal.")
    return float(k)


def tissue_fraction(rgb: np.ndarray, sat_thr: int = 40) -> float:
    """Fracao de pixels corados. Util para triagem/QC."""
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    return float((hsv[..., 1] > sat_thr).mean())


# --------------------------------------------------------------------------
# 2. Acoplamento nucleo <-> citoplasma
# --------------------------------------------------------------------------
def couple(nuc: np.ndarray, cyt: np.ndarray):
    """
    Renumera os nucleos para herdar o ID do citoplasma que mais os contem.

    Retorna (nuc_out, cyt_out, stats) onde stats e uma lista de dicts, um por
    celula, com contagem de nucleos (binucleadas!) e areas.

    NAO forca 1 nucleo por celula: binucleacao e micronucleo sao justamente o
    desfecho de interesse em citologia bucal. Celulas com 2+ nucleos sao
    mantidas e sinalizadas.
    """
    nuc_out = np.zeros_like(nuc)
    cyt_out = cyt.copy()

    per_cell: dict[int, list[int]] = {}
    naked = 0

    # Cada componente conexo conta como um nucleo. Um mesmo ID do Cellpose
    # pode conter fragmentos separados; sem isso, celula binucleada seria
    # contada como mononucleada.
    components = []
    for nid in np.unique(nuc):
        if nid == 0:
            continue
        n_cc, cc = cv2.connectedComponents(
            (nuc == nid).astype(np.uint8), connectivity=8
        )
        for k in range(1, n_cc):
            components.append(cc == k)

    for m in components:
        vals, counts = np.unique(cyt[m], return_counts=True)
        keep = vals != 0
        if keep.sum() == 0:
            naked += 1
            new_id = NAKED_OFFSET + naked
        else:
            new_id = int(vals[keep][np.argmax(counts[keep])])
        nuc_out[m] = new_id
        per_cell.setdefault(new_id, []).append(int(m.sum()))

    stats = []
    for cid in sorted(set(np.unique(cyt_out)) - {0}):
        areas = per_cell.get(cid, [])
        cyt_area = int((cyt_out == cid).sum())
        stats.append(
            dict(
                id=int(cid),
                naked=False,
                n_nuclei=len(areas),
                cyt_area_px=cyt_area,
                nuc_area_px=int(sum(areas)),
                nc_ratio=(sum(areas) / cyt_area) if cyt_area else None,
            )
        )
    for cid in sorted(i for i in np.unique(nuc_out) if i >= NAKED_OFFSET):
        stats.append(
            dict(
                id=int(cid),
                naked=True,
                n_nuclei=1,
                cyt_area_px=0,
                nuc_area_px=int((nuc_out == cid).sum()),
                nc_ratio=None,
            )
        )
    return nuc_out, cyt_out, stats


def drop_border(lbl: np.ndarray, margin: int = 0) -> np.ndarray:
    """Remove instancias que tocam a borda do patch."""
    out = lbl.copy()
    h, w = lbl.shape
    edge = np.concatenate(
        [
            lbl[margin, :], lbl[h - 1 - margin, :],
            lbl[:, margin], lbl[:, w - 1 - margin],
        ]
    )
    for v in np.unique(edge):
        if v:
            out[out == v] = 0
    return out


# --------------------------------------------------------------------------
# 3. label map  ->  GeoJSON (para importar no QuPath)
# --------------------------------------------------------------------------
def _contours_of(mask_u8: np.ndarray, simplify: float = 0.5):
    """
    Retorna lista de poligonos; cada poligono e uma lista de aneis
    [exterior, buraco1, buraco2, ...], em coordenadas de pixel.

    Uma instancia pode ter varios componentes desconexos (celula partida por
    dobra, nucleo fragmentado). Todos sao preservados -> MultiPolygon.
    """
    cnts, hier = cv2.findContours(
        mask_u8, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE
    )
    if not cnts or hier is None:
        return None
    hier = hier[0]

    def ring(c):
        c = cv2.approxPolyDP(c, simplify, True).reshape(-1, 2)
        if len(c) < 3:
            return None
        c = c.astype(float)
        return np.vstack([c, c[:1]]).tolist()  # fecha o anel

    polys = []
    for i in range(len(cnts)):
        if hier[i][3] != -1:  # nao e externo
            continue
        r = ring(cnts[i])
        if r is None:
            continue
        rings = [r]
        for j in range(len(cnts)):
            if hier[j][3] == i and cv2.contourArea(cnts[j]) > 4:
                rh = ring(cnts[j])
                if rh is not None:
                    rings.append(rh)
        polys.append(rings)
    return polys or None


def labels_to_geojson(
    cyt: np.ndarray,
    nuc: np.ndarray | None = None,
    offset=(0, 0),
    classification: str | None = None,
    simplify: float = 0.5,
) -> list[dict]:
    """
    Converte label maps em Features GeoJSON no dialeto do QuPath.

    Se `nuc` for fornecido, gera objetos do tipo "cell" com nucleusGeometry,
    que e o que permite ao QuPath calcular relacao nucleo/citoplasma nativa.
    Nucleos desnudos (ID >= NAKED_OFFSET) viram objetos "detection".

    offset = (x0, y0) do patch dentro da WSI, para reprojetar coordenadas.
    """
    x0, y0 = offset
    feats: list[dict] = []

    def geom(polys):
        shifted = [
            [[[p[0] + x0, p[1] + y0] for p in r] for r in rings]
            for rings in polys
        ]
        if len(shifted) == 1:
            return {"type": "Polygon", "coordinates": shifted[0]}
        return {"type": "MultiPolygon", "coordinates": shifted}

    cell_ids = [i for i in np.unique(cyt) if i != 0]
    for cid in cell_ids:
        rings = _contours_of((cyt == cid).astype(np.uint8) * 255, simplify)
        if rings is None:
            continue
        props: dict = {"objectType": "cell", "name": f"cell_{int(cid)}"}
        if classification:
            props["classification"] = {"name": classification}
        feat = {
            "type": "Feature",
            "id": f"cell_{int(cid)}",
            "geometry": geom(rings),
            "properties": props,
        }
        if nuc is not None:
            nrings = _contours_of((nuc == cid).astype(np.uint8) * 255, simplify)
            if nrings is not None:
                feat["nucleusGeometry"] = geom(nrings)
        feats.append(feat)

    if nuc is not None:
        for nid in [i for i in np.unique(nuc) if i >= NAKED_OFFSET]:
            rings = _contours_of((nuc == nid).astype(np.uint8) * 255, simplify)
            if rings is None:
                continue
            feats.append(
                {
                    "type": "Feature",
                    "id": f"naked_{int(nid)}",
                    "geometry": geom(rings),
                    "properties": {
                        "objectType": "detection",
                        "name": f"naked_{int(nid)}",
                        "classification": {"name": "NucleoDesnudo"},
                    },
                }
            )
    return feats


def write_geojson(
    feats: list[dict], path: str | Path, as_list: bool = False
) -> None:
    """
    as_list=False -> FeatureCollection (menu File > Object data > Import).
    as_list=True  -> array puro, exigido pelo import em lote via Groovy
                     (GsonTools + TypeToken<List<PathObject>>).
    """
    payload = feats if as_list else {"type": "FeatureCollection", "features": feats}
    Path(path).write_text(json.dumps(payload), "utf-8")


# --------------------------------------------------------------------------
# 4. GeoJSON (corrigido no QuPath)  ->  label map (para treinar)
# --------------------------------------------------------------------------
def _rasterize(rings, shape, value, canvas, offset=(0, 0)):
    x0, y0 = offset
    outer = np.array(rings[0], np.float64)
    outer[:, 0] -= x0
    outer[:, 1] -= y0
    cv2.fillPoly(canvas, [np.round(outer).astype(np.int32)], int(value))
    for hole in rings[1:]:
        h = np.array(hole, np.float64)
        h[:, 0] -= x0
        h[:, 1] -= y0
        cv2.fillPoly(canvas, [np.round(h).astype(np.int32)], 0)


def geojson_to_labels(
    path: str | Path, shape: tuple[int, int], offset=(0, 0)
):
    """
    Le GeoJSON exportado pelo QuPath e devolve (cyt, nuc, classes).

    `classes` = {id: nome_da_classe} para quem for treinar classificacao
    alem de segmentacao.
    """
    data = json.loads(Path(path).read_text("utf-8"))
    feats = data["features"] if isinstance(data, dict) else data

    cyt = np.zeros(shape, np.uint16)
    nuc = np.zeros(shape, np.uint16)
    classes: dict[int, str] = {}

    next_id, next_naked = 1, NAKED_OFFSET + 1
    for f in feats:
        props = f.get("properties", {})
        cls = (props.get("classification") or {}).get("name")
        g = f.get("geometry")
        if not g:
            continue
        polys = (
            [g["coordinates"]]
            if g["type"] == "Polygon"
            else g["coordinates"]  # MultiPolygon
        )
        ng = f.get("nucleusGeometry")

        if props.get("objectType") == "detection" and ng is None:
            cid = next_naked
            next_naked += 1
            for p in polys:
                _rasterize(p, shape, cid, nuc, offset)
        else:
            cid = next_id
            next_id += 1
            for p in polys:
                _rasterize(p, shape, cid, cyt, offset)
            if ng:
                npolys = (
                    [ng["coordinates"]]
                    if ng["type"] == "Polygon"
                    else ng["coordinates"]
                )
                for p in npolys:
                    _rasterize(p, shape, cid, nuc, offset)
        if cls:
            classes[cid] = cls
    return cyt, nuc, classes


# --------------------------------------------------------------------------
# 4b. Modo SOMENTE NUCLEO
# --------------------------------------------------------------------------
def nuclei_to_geojson(
    nuc: np.ndarray,
    offset=(0, 0),
    classification: str | None = None,
    simplify: float = 0.5,
) -> list[dict]:
    """
    Converte um label map de nucleos em deteccoes GeoJSON para o QuPath.

    Sem citoplasma nao existe objeto "cell": cada nucleo vira uma deteccao
    independente. Mais leve que cell objects e evita que o QuPath tente
    calcular medidas citoplasmaticas que nao existem.
    """
    x0, y0 = offset
    feats = []
    for nid in [i for i in np.unique(nuc) if i]:
        polys = _contours_of((nuc == nid).astype(np.uint8) * 255, simplify)
        if polys is None:
            continue
        shifted = [
            [[[p[0] + x0, p[1] + y0] for p in r] for r in rings] for rings in polys
        ]
        geo = (
            {"type": "Polygon", "coordinates": shifted[0]}
            if len(shifted) == 1
            else {"type": "MultiPolygon", "coordinates": shifted}
        )
        props: dict = {"objectType": "detection", "name": f"nuc_{int(nid)}"}
        if classification:
            props["classification"] = {"name": classification}
        feats.append(
            {
                "type": "Feature",
                "id": f"nuc_{int(nid)}",
                "geometry": geo,
                "properties": props,
            }
        )
    return feats


def nucleus_morphometry(rgb: np.ndarray, nuc: np.ndarray, mpp: float | None = None):
    """
    Morfometria por nucleo. Sem citoplasma nao ha relacao N/C, entao o peso
    diagnostico recai sobre forma, tamanho e cromatina.

    Retorna lista de dicts com:
      area, perimetro, diametro equivalente  -> tamanho (cariomegalia)
      circularidade, alongamento             -> irregularidade de contorno
      od_media, od_integrada, od_desvio      -> hipercromasia e textura de
                                                cromatina. od_integrada e o
                                                analogo optico do conteudo de
                                                DNA (tipo Feulgen); so e
                                                comparavel entre laminas com
                                                a MESMA coloracao e scanner.
    """
    od = rgb_to_od(rgb)[..., 0]  # absorcao total no vermelho
    out = []
    for nid in [i for i in np.unique(nuc) if i]:
        m = nuc == nid
        area = int(m.sum())
        if area < 4:
            continue
        mu8 = m.astype(np.uint8)
        cnts, _ = cv2.findContours(mu8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        if not cnts:
            continue
        c = max(cnts, key=cv2.contourArea)
        per = float(cv2.arcLength(c, True))
        circ = float(4 * np.pi * area / (per ** 2)) if per > 0 else 0.0

        along = None
        if len(c) >= 5:
            (_, _), (ea, eb), _ = cv2.fitEllipse(c)
            maior, menor = max(ea, eb), min(ea, eb)
            along = float(maior / menor) if menor > 1e-6 else None

        vals = od[m]
        d = dict(
            id=int(nid),
            area_px=area,
            perimetro_px=round(per, 2),
            diam_equiv_px=round(float(2 * np.sqrt(area / np.pi)), 2),
            circularidade=round(min(circ, 1.0), 4),
            alongamento=round(along, 3) if along else "",
            od_media=round(float(vals.mean()), 4),
            od_integrada=round(float(vals.sum()), 2),
            od_desvio=round(float(vals.std()), 4),
        )
        if mpp:
            d["area_um2"] = round(area * mpp ** 2, 2)
            d["diam_equiv_um"] = round(d["diam_equiv_px"] * mpp, 2)
        out.append(d)
    return out


# --------------------------------------------------------------------------
# 5. QC visual
# --------------------------------------------------------------------------
def overlay(rgb: np.ndarray, cyt: np.ndarray, nuc: np.ndarray) -> np.ndarray:
    """Desenha contornos: citoplasma em magenta, nucleo em amarelo."""
    out = rgb.copy()
    for lbl, color in ((cyt, (255, 0, 255)), (nuc, (255, 200, 0))):
        if lbl is None:
            continue
        for v in np.unique(lbl):
            if v == 0:
                continue
            m = (lbl == v).astype(np.uint8) * 255
            cnts, _ = cv2.findContours(
                m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
            )
            cv2.drawContours(out, cnts, -1, color, 2)
    return out
