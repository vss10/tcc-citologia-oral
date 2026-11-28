"""Arquivos de saída: nucleos.csv, nucleos_excel.csv, contornos.geojson, campos.geojson,
miniatura.jpg, exemplos.jpg, galeria.html (+ galeria_itens.json) e resumo.html."""

import base64
import csv
import html
import json
import random
import uuid
from pathlib import Path

import cv2
import numpy as np

from . import apresentacao as A

PASTA_HTML = Path(__file__).resolve().parent / "html"

# cor de cada categoria (RGB): contornos no QuPath, miniatura, mosaico, galeria e PDF
CORES = A.CORES
BRANCO = (255, 255, 255)
NOME_QUPATH_SEM_CLASSE = "Núcleo"


def cor(classe):
    return A.cor_rgb(classe)


def _jpeg_b64(rgb, qualidade=85):
    ok, buf = cv2.imencode(".jpg", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, qualidade])
    return base64.b64encode(buf).decode("ascii")


def _gravar_jpeg(caminho, rgb, qualidade=85):
    ok, buf = cv2.imencode(".jpg", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, qualidade])
    Path(caminho).write_bytes(buf.tobytes())


def contorno_com_halo(img, pts, cor_rgb, esp):
    """Contorno na cor da categoria sobre um traço branco mais largo (legível em qualquer coloração)."""
    cv2.polylines(img, [pts], True, BRANCO, esp + 2, cv2.LINE_AA)
    cv2.polylines(img, [pts], True, cor_rgb, esp, cv2.LINE_AA)


# ------------------------------------------------------------------ tabela e contornos
COLUNAS = ["id", "campo_linha", "campo_coluna", "x_px", "y_px", "x_um", "y_um", "area_um2",
           "circularidade", "od_media", "classe", "classe_nome", "classe_id", "prob"]
ROTULOS_EXCEL = {"id": "Núcleo", "campo_linha": "Região (linha)", "campo_coluna": "Região (coluna)",
                 "x_px": "x (pixel)", "y_px": "y (pixel)", "x_um": "x (µm)", "y_um": "y (µm)",
                 "area_um2": "Área (µm²)", "circularidade": "Circularidade", "od_media": "Densidade óptica média",
                 "classe": "Sigla", "classe_nome": "Categoria", "classe_id": "Número da categoria",
                 "prob": "Pontuação do modelo"}


def _colunas(nucleos):
    return COLUNAS + ([k for k in nucleos[0] if k.startswith("p_")] if nucleos else [])


def gravar_csv(caminho, nucleos):
    """Tabela para pesquisa (R, Python): vírgula como separador e ponto decimal."""
    with open(caminho, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, _colunas(nucleos), extrasaction="ignore")
        w.writeheader()
        w.writerows(nucleos)


def gravar_csv_excel(caminho, nucleos):
    """A mesma tabela para o Excel em português: ";" como separador, vírgula decimal, UTF-8 com BOM."""
    colunas = _colunas(nucleos)
    rot = [ROTULOS_EXCEL.get(c) or (f"Pontuação {c[2:]}" if c.startswith("p_") else c) for c in colunas]

    def val(v):
        if isinstance(v, float):
            return repr(round(v, 6)).replace(".", ",")
        return "" if v is None else v
    with open(caminho, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f, delimiter=";")
        w.writerow(rot)
        for r in nucleos:
            w.writerow([val(r.get(c, "")) for c in colunas])


def _anel(contorno):
    pts = [[round(float(x), 1), round(float(y), 1)] for x, y in contorno]
    return pts + [pts[0]]


def gravar_geojson(caminho, nucleos):
    """FeatureCollection para File > Import objects do QuPath, em coordenadas do nível 0.

    Cada núcleo é uma detecção ("objectType": "detection") com nome, categoria e cor
    ("classification") e medidas ("measurements").
    """
    feats = []
    for r in nucleos:
        nome_cls = r["classe"] if r["classe"] != "sem classe" else NOME_QUPATH_SEM_CLASSE
        med = {"Área µm²": r["area_um2"], "Circularidade": r["circularidade"],
               "Densidade óptica média": r["od_media"]}
        if r["prob"] != "":
            med["Pontuação"] = r["prob"]
        feats.append({
            "type": "Feature",
            "id": str(uuid.uuid5(uuid.NAMESPACE_OID, f"{caminho}:{r['id']}")),
            "geometry": {"type": "Polygon", "coordinates": [_anel(r["_contorno"])]},
            "properties": {"objectType": "detection", "name": r["id"],
                           "classification": {"name": nome_cls, "color": list(cor(r["classe"]))},
                           "measurements": med},
        })
    Path(caminho).write_text(json.dumps({"type": "FeatureCollection", "features": feats}, ensure_ascii=False),
                             encoding="utf-8")


def gravar_campos_geojson(caminho, grade, triagem, lista):
    """Regiões analisadas e regiões excluídas por aglomerado, como anotações do QuPath."""
    feats = []

    def quadrado(l, c, classe, cor_rgb):
        x0, y0 = grade.origem(l, c)
        x1, y1 = x0 + grade.campo_px, y0 + grade.campo_px
        feats.append({"type": "Feature", "id": str(uuid.uuid4()),
                      "geometry": {"type": "Polygon",
                                   "coordinates": [[[x0, y0], [x1, y0], [x1, y1], [x0, y1], [x0, y0]]]},
                      "properties": {"objectType": "annotation", "name": f"região {l}-{c}", "isLocked": True,
                                     "classification": {"name": classe, "color": list(cor_rgb)}}})
    for l, c in lista:
        quadrado(int(l), int(c), "Região analisada", A.COR_REGIAO)
    for l, c in np.argwhere(triagem["placa"]):
        quadrado(int(l), int(c), "Região excluída (aglomerado)", A.COR_AGLOMERADO)
    Path(caminho).write_text(json.dumps({"type": "FeatureCollection", "features": feats}, ensure_ascii=False),
                             encoding="utf-8")


# ------------------------------------------------------------------ imagens de conferência
def gravar_miniatura(caminho, fonte, mini, fator, grade, triagem, lista, nucleos, lado_max=1800):
    """Lâmina reduzida: regiões analisadas em petróleo, aglomerados acinzentados, núcleos como
    pontos na cor da categoria com anel branco. Imagem isolada: a própria imagem com os
    contornos (com halo branco)."""
    if mini is None:
        fator = max(1.0, max(fonte.largura, fonte.altura) / lado_max)
        img = np.ascontiguousarray(fonte.miniatura(fator))
        esp = max(1, round(2 / fator))
        for r in nucleos:
            contorno_com_halo(img, np.round(r["_contorno"] / fator).astype(np.int32), cor(r["classe"]), esp)
        _gravar_jpeg(caminho, img)
        return
    red = min(1.0, lado_max / max(mini.shape[:2]))
    img = cv2.resize(mini, None, fx=red, fy=red, interpolation=cv2.INTER_AREA)
    f = red / fator                                     # nível 0 -> miniatura reduzida
    sobre = img.copy()
    placa = cv2.resize(triagem["mascara_placas"].astype(np.uint8), (img.shape[1], img.shape[0]),
                       interpolation=cv2.INTER_NEAREST) > 0
    sobre[placa] = A.COR_AGLOMERADO
    img = cv2.addWeighted(sobre, 0.45, img, 0.55, 0)
    for l, c in lista:
        x0, y0 = grade.origem(l, c)
        cv2.rectangle(img, (int(x0 * f), int(y0 * f)),
                      (int((x0 + grade.campo_px) * f), int((y0 + grade.campo_px) * f)), A.COR_REGIAO, 2)
    for r in nucleos:
        centro = (int(r["x_px"] * f), int(r["y_px"] * f))
        cv2.circle(img, centro, 3, BRANCO, -1, cv2.LINE_AA)
        cv2.circle(img, centro, 2, cor(r["classe"]), -1, cv2.LINE_AA)
    _gravar_jpeg(caminho, img)


def _rotulo(largura, texto, altura=28):
    """Faixa com texto acentuado (PIL + DejaVu), no lugar do putText do OpenCV, que não tem acentos."""
    from PIL import Image, ImageDraw, ImageFont
    faixa = Image.new("RGB", (largura, altura), (244, 246, 248))
    d = ImageDraw.Draw(faixa)
    caminho = A.fonte_ttf()
    try:
        fonte = ImageFont.truetype(caminho, 15) if caminho else ImageFont.load_default()
    except OSError:
        fonte = ImageFont.load_default()
    d.text((8, altura // 2), texto, fill=(71, 84, 103), font=fonte, anchor="lm")
    return np.asarray(faixa)


def gravar_exemplos(caminho, exemplos, lado=420, colunas=3):
    """Mosaico das regiões da lâmina com mais núcleos, com os contornos desenhados."""
    blocos = []
    for campo, rgb, ox, oy, margem, lado_campo, achados in exemplos[:6]:
        img = np.ascontiguousarray(rgb.copy())
        esp = max(1, round(img.shape[0] / lado / 1.2))
        for r in achados:
            pts = np.round(r["_contorno"] - [ox, oy]).astype(np.int32)
            contorno_com_halo(img, pts, cor(r["classe"]), esp)
        if lado_campo:
            img = img[margem:margem + lado_campo, margem:margem + lado_campo]
        h, w = img.shape[:2]
        esc = lado / max(h, w)
        img = cv2.resize(img, (max(1, round(w * esc)), max(1, round(h * esc))), interpolation=cv2.INTER_AREA)
        faixa = _rotulo(lado, f"região {campo[0]}-{campo[1]} · {len(achados)} núcleo" + ("s" if len(achados) != 1 else ""))
        tela = np.full((lado + faixa.shape[0], lado, 3), 255, np.uint8)
        tela[:faixa.shape[0]] = faixa
        tela[faixa.shape[0]:faixa.shape[0] + img.shape[0], :img.shape[1]] = img
        blocos.append(tela)
    colunas = min(colunas, len(blocos))
    while len(blocos) % colunas:
        blocos.append(np.full_like(blocos[0], 255))
    linhas = [np.hstack(blocos[i:i + colunas]) for i in range(0, len(blocos), colunas)]
    _gravar_jpeg(caminho, np.vstack(linhas))


# ------------------------------------------------------------------ galeria de revisão
def gravar_galeria(caminho, fonte, nucleos, classes, ref_classes, cfg, resumo):
    """galeria.html autocontida: recortes dos núcleos previstos como anomalia (maior pontuação
    primeiro), uma amostra de "Não analisar" e, em modelo sem classe, uma amostra de núcleos.
    Grava também galeria_itens.json, para o PDF poder ser refeito sem reler a lâmina."""
    g = cfg["galeria"]
    sorteio = random.Random(0)
    escolhidos = []
    if classes:
        for cod in ref_classes["anomalias"]:
            da_classe = sorted((r for r in nucleos if r["classe"] == cod), key=lambda r: -r["prob"])
            escolhidos += da_classe[:g["max_por_classe"]]
        na = [r for r in nucleos if r["classe"] == "NA"]
        escolhidos += sorteio.sample(na, min(len(na), g["amostra_na"]))
    else:
        escolhidos = sorteio.sample(nucleos, min(len(nucleos), g["amostra_sem_classe"]))

    mpp = fonte.mpp
    jan = max(8, round(g["janela_um"] / mpp))
    lado = int(g["lado_px"])
    itens = []
    for r in escolhidos:
        x0, y0 = int(round(r["x_px"])) - jan // 2, int(round(r["y_px"])) - jan // 2
        interp = cv2.INTER_AREA if jan >= lado else cv2.INTER_CUBIC
        crop = cv2.resize(fonte.ler(x0, y0, jan, jan), (lado, lado), interpolation=interp)
        esc = lado / jan
        pol = [[round((x - x0) * esc, 1), round((y - y0) * esc, 1)] for x, y in r["_contorno"]]
        itens.append({"id": r["id"], "cls": r["classe"],
                      "p": r["prob"] if r["prob"] != "" else None,
                      "x": r["x_px"], "y": r["y_px"], "xu": r["x_um"], "yu": r["y_um"],
                      "a": r["area_um2"], "c": r["circularidade"], "od": r["od_media"],
                      "img": _jpeg_b64(crop, 84), "pol": pol})

    pasta = Path(caminho).parent
    gal = {"janela_um": g["janela_um"], "lado": lado, "classifica": bool(classes),
           "max_por_classe": g["max_por_classe"], "itens": itens}
    (pasta / "galeria_itens.json").write_text(json.dumps(gal, ensure_ascii=False), encoding="utf-8")
    escrever_galeria(caminho, resumo, gal)
    return len(itens)


def escrever_galeria(caminho, resumo, gal):
    """Página da galeria a partir dos itens (galeria_itens.json) e do resumo."""
    pasta = Path(caminho).parent
    dados = {"itens": gal["itens"], "cores": {cod: A.cor_hex(cod) for cod in CORES},
             "nomes": {cod: A.nome_categoria(cod) for cod in CORES},
             "ordem": A.ordem_anomalias() + ["OA", "NA", "sem classe"],
             "classifica": bool(gal["classifica"]), "chave": pasta.name, "lado": gal["lado"],
             "janela_um": gal["janela_um"], "arquivo": A.nome_arquivo(resumo), "titulo": A.titulo_analise(resumo),
             "modelo": resumo["modelo"].get("nome_exibicao") or resumo["modelo"]["nome"],
             "candidatos": {k["codigo"]: k["n"] for k in resumo["nucleos"]["por_classe"]},
             "aviso": resumo.get("aviso") or A.AVISO}
    modelo_html = (PASTA_HTML / "galeria.html").read_text(encoding="utf-8")
    pagina = (modelo_html
              .replace("__ESTILO__", A.estilo())
              .replace("__ICONES__", A.sprite())
              .replace("__TITULO__", html.escape(A.titulo_analise(resumo)))
              .replace("__JANELA__", str(gal["janela_um"]))
              .replace("__DADOS__", json.dumps(dados, ensure_ascii=False).replace("</", "<\\/")))
    Path(caminho).write_text(pagina, encoding="utf-8")


def refazer_paginas(pasta):
    """Refaz galeria.html e resumo.html só com os arquivos da pasta (sem reler a lâmina),
    por exemplo depois de uma revisão ou de uma atualização da ferramenta."""
    from . import revisao as RV
    pasta = Path(pasta)
    r = json.loads((pasta / "resumo.json").read_text(encoding="utf-8"))
    itens = []
    if (pasta / RV.ITENS).is_file():
        gal = json.loads((pasta / RV.ITENS).read_text(encoding="utf-8"))
        escrever_galeria(pasta / "galeria.html", r, gal)
        itens = gal["itens"]
    rv = RV.resumir(r, itens, RV.carregar(pasta), A.limiares(r)[0])
    gravar_resumo_html(pasta / "resumo.html", r, rv)


# ------------------------------------------------------------------ resumo.html
def gravar_resumo_html(caminho, resumo, revisao_resumida=None):
    """resumo.html: o mesmo resultado da página, autocontido (estilo, ícones e imagens
    embutidos) e pronto para imprimir."""
    if revisao_resumida is None:
        from . import revisao as RV
        pasta = Path(caminho).parent
        revisao_resumida = RV.resumir(resumo, RV.carregar_itens(pasta), RV.carregar(pasta), A.limiares(resumo)[0])
    Path(caminho).write_text(A.pagina_resumo(resumo, revisao_resumida, pasta=Path(caminho).parent),
                             encoding="utf-8")
