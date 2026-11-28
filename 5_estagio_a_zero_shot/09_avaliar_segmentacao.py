"""
09_avaliar_segmentacao.py — compara a segmentacao de um ou mais modelos com a
anotacao manual, patch a patch.

Rasteriza a verdade (geojson corrigido no QuPath) e cada previsao e mede:

    deteccao    TP/FP/FN pareando instancias com IoU > 0.5 (acima de 0.5 o par
                e unico), precisao, revocacao, F1
    PQ          DQ x SQ, com DQ = F1 e SQ = IoU medio dos pares (Kirillov 2019)
    Dice        binario, pixel a pixel
    AJI         Kumar 2017: cada nucleo verdadeiro pega a previsao de maior IoU;
                previsoes nao usadas entram so no denominador
    negativos   patches sem nucleo na verdade que receberam alguma previsao
                (falso positivo em cristal, bolha, detrito)

Tudo agregado no conjunto (soma de TP, FP, FN, intersecoes e unioes de todos os
patches). A 9L tem ~2 nucleos por patch: na media por patch, cada patch de 1
nucleo vale 0 ou ~0.8 e domina o numero. Sai tambem o PQ medio por patch (bPQ,
a forma dos artigos de PanNuke), so nos patches com nucleo, para comparar com a
literatura.

Previsao: um geojson por patch, mesmo nome do png, coordenadas em pixel do patch
ORIGINAL (2048 x 2048). Lista de Features ou FeatureCollection; Polygon ou
MultiPolygon. Patch sem deteccao = []. Arquivo faltando = erro: quase sempre e
inferencia que caiu no meio. Se a previsao estiver no quadro reamostrado do
08_preparar_zero_shot.py, passe --escala-pred 2048/1122.

Uso:
    python 09_avaliar_segmentacao.py \\
        --gt dados/patches_9L --lista listas/zero_shot_9L_500.txt \\
        --pred CellViT=resultados/zero_shot/cellvit/geojson_0p25 \\
        --pred NuLite=resultados/zero_shot/nulite/geojson_0p25 \\
        --pred HoVerNet=resultados/zero_shot/hovernet/geojson_0p25 \\
        --escala-pred 2048/1122 --out resultados/zero_shot/avaliacao
"""

import argparse
import csv
import json
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

LIMIAR_IOU = 0.5
SOMAS = ("n_gt", "n_pred", "tp", "fp", "fn", "soma_iou", "dice_int", "dice_den",
         "aji_c", "aji_u")


def ler_feats(path):
    data = json.loads(Path(path).read_text("utf-8"))
    if isinstance(data, dict):
        data = data.get("features", [data] if data.get("type") == "Feature" else [])
    return data


def tipo_de(f):
    p = f.get("properties") or {}
    return str(p.get("tipo") or (p.get("classification") or {}).get("name") or "").lower()


def rasterizar(feats, shape, escala=None):
    """label map int32; onde dois poligonos se sobrepoem, o ultimo vence"""
    lbl = np.zeros(shape, np.int32)
    n = 0
    for f in feats:
        g = f.get("geometry")
        if not g or g["type"] not in ("Polygon", "MultiPolygon"):
            continue
        n += 1
        polys = [g["coordinates"]] if g["type"] == "Polygon" else g["coordinates"]
        for rings in polys:
            for i, r in enumerate(rings):
                xy = np.asarray(r, np.float64)[:, :2]
                if escala:
                    xy = (xy + 0.5) * escala - 0.5
                cv2.fillPoly(lbl, [np.round(xy).astype(np.int32)], n if i == 0 else 0)
    return lbl


def comparar(gt, pr):
    ag = np.bincount(gt.ravel())
    ap = np.bincount(pr.ravel())
    ids_g = np.flatnonzero(ag[1:]) + 1          # poligono todo encoberto nao conta
    ids_p = np.flatnonzero(ap[1:]) + 1
    m = (gt > 0) & (pr > 0)
    base = len(ap)
    cod, inter = np.unique(gt[m].astype(np.int64) * base + pr[m], return_counts=True)
    g, p = cod // base, cod % base
    iou = inter / (ag[g] + ap[p] - inter)
    par = iou > LIMIAR_IOU
    tp = int(par.sum())

    # AJI: para cada nucleo verdadeiro, a previsao de maior IoU
    ordem = np.lexsort((-iou, g))
    _, prim = np.unique(g[ordem], return_index=True)
    melhor = {int(g[ordem[k]]): ordem[k] for k in prim}
    c = u = 0
    usados = set()
    for gi in ids_g:
        k = melhor.get(int(gi))
        if k is None:
            u += ag[gi]
        else:
            c += inter[k]
            u += ag[gi] + ap[p[k]] - inter[k]
            usados.add(int(p[k]))
    u += sum(int(ap[pi]) for pi in ids_p if int(pi) not in usados)

    return dict(n_gt=len(ids_g), n_pred=len(ids_p), tp=tp,
                fp=len(ids_p) - tp, fn=len(ids_g) - tp,
                soma_iou=float(iou[par].sum()),
                dice_int=int(m.sum()), dice_den=int((gt > 0).sum() + (pr > 0).sum()),
                aji_c=int(c), aji_u=int(u))


def div(a, b):
    return a / b if b else float("nan")


def resumir(linhas):
    s = {k: sum(l[k] for l in linhas) for k in SOMAS}
    tp, fp, fn = s["tp"], s["fp"], s["fn"]
    f1 = div(tp, tp + 0.5 * fp + 0.5 * fn)
    sq = div(s["soma_iou"], tp)
    pq_patch = [div(l["tp"], l["tp"] + 0.5 * l["fp"] + 0.5 * l["fn"]) *
                (l["soma_iou"] / l["tp"] if l["tp"] else 0.0)
                for l in linhas if l["n_gt"] > 0]
    neg = [l for l in linhas if l["n_gt"] == 0]
    return dict(
        patches=len(linhas), negativos=len(neg),
        nucleos_gt=s["n_gt"], previstos=s["n_pred"], tp=tp, fp=fp, fn=fn,
        precisao=div(tp, tp + fp), revocacao=div(tp, tp + fn), f1=f1,
        sq=sq, pq=f1 * sq if tp else 0.0,
        pq_medio_patch=float(np.mean(pq_patch)) if pq_patch else float("nan"),
        dice=div(2 * s["dice_int"], s["dice_den"]), aji=div(s["aji_c"], s["aji_u"]),
        neg_com_fp=sum(l["n_pred"] > 0 for l in neg),
        fp_por_neg=div(sum(l["n_pred"] for l in neg), len(neg)),
    )


def fracao(s):
    a, _, b = s.partition("/")
    return float(a) / float(b) if b else float(a)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gt", action="append", required=True,
                    help="pasta com os pares png+geojson (repita para cada lamina)")
    ap.add_argument("--pred", action="append", required=True,
                    help="nome=pasta_de_geojson (repita para cada modelo)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--lista", help="txt com um patch por linha; sem ela, todos")
    ap.add_argument("--escala-pred", type=fracao, default=None,
                    help="ex.: 2048/1122 se a previsao estiver no quadro reamostrado")
    ap.add_argument("--ignorar-tipo", action="append", default=[],
                    help="descarta previsoes com properties.tipo igual a isto")
    args = ap.parse_args()

    modelos = []
    for s in args.pred:
        nome, sep, pasta = s.partition("=")
        if not sep:
            sys.exit(f"PARE: --pred tem que ser nome=pasta, veio {s!r}")
        modelos.append((nome, Path(pasta)))
    ignorar = {t.lower() for t in args.ignorar_tipo}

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
    sem_gt = [p.stem for p in pngs if not p.with_suffix(".geojson").exists()]
    if sem_gt:
        sys.exit(f"PARE: {len(sem_gt)} png sem geojson de verdade, ex.: {sem_gt[:3]}")
    for nome, pasta in modelos:
        faltam = [p.stem for p in pngs if not (pasta / f"{p.stem}.geojson").exists()]
        if faltam:
            sys.exit(f"PARE: {nome} sem previsao para {len(faltam)} de {len(pngs)} "
                     f"patches, ex.: {faltam[:3]}")

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    linhas = {nome: [] for nome, _ in modelos}
    descartadas = {nome: 0 for nome, _ in modelos}
    for i, png in enumerate(pngs, 1):
        with Image.open(png) as im:
            w, h = im.size
        gt = rasterizar(ler_feats(png.with_suffix(".geojson")), (h, w))
        lamina = png.stem.split("_")[0]
        for nome, pasta in modelos:
            feats = ler_feats(pasta / f"{png.stem}.geojson")
            if ignorar:
                fica = [f for f in feats if tipo_de(f) not in ignorar]
                descartadas[nome] += len(feats) - len(fica)
                feats = fica
            r = comparar(gt, rasterizar(feats, (h, w), args.escala_pred))
            linhas[nome].append(dict(modelo=nome, lamina=lamina, patch=png.stem, **r))
        if i % 200 == 0:
            print(f"  {i}/{len(pngs)}")

    with open(out / "por_patch.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["modelo", "lamina", "patch", *SOMAS])
        w.writeheader()
        for nome, _ in modelos:
            w.writerows(linhas[nome])

    resumo = []
    for nome, _ in modelos:
        grupos = {}
        for l in linhas[nome]:
            grupos.setdefault(l["lamina"], []).append(l)
        if len(grupos) > 1:
            grupos["TOTAL"] = linhas[nome]
        for lamina, ls in grupos.items():
            resumo.append(dict(modelo=nome, lamina=lamina, **resumir(ls)))
    with open(out / "resumo.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(resumo[0]))
        w.writeheader()
        for r in resumo:
            w.writerow({k: round(v, 4) if isinstance(v, float) else v for k, v in r.items()})

    print(f"\n{len(pngs)} patches"
          + (f"; ignorando tipo {sorted(ignorar)}: {descartadas}" if ignorar else ""))
    print(f"{'modelo':<12}{'lamina':<7}{'GT':>6}{'prev':>7}{'prec':>7}{'rev':>7}{'F1':>7}"
          f"{'SQ':>7}{'PQ':>7}{'bPQ':>7}{'Dice':>7}{'AJI':>7}{'neg c/FP':>11}")
    for r in resumo:
        print(f"{r['modelo']:<12}{r['lamina']:<7}{r['nucleos_gt']:>6}{r['previstos']:>7}"
              + "".join(f"{r[k]:>7.3f}" for k in ("precisao", "revocacao", "f1", "sq", "pq",
                                                   "pq_medio_patch", "dice", "aji"))
              + f"{r['neg_com_fp']:>6}/{r['negativos']:<4}")
    print(f"\n{out / 'resumo.csv'}  e  {out / 'por_patch.csv'}")


if __name__ == "__main__":
    main()
