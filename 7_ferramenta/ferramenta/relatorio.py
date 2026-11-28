"""Relatório da análise em PDF (A4, uma ou duas páginas), feito só a partir da pasta da
análise: resumo.json, miniatura.jpg, galeria_itens.json e, se houver, revisao.json.

    python -m ferramenta.cli --relatorio PASTA [--revisao revisao.csv]

É gerado ao fim de toda análise e refeito quando a revisão da galeria é concluída.
"""

import base64
import io
import json
from datetime import datetime
from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.enums import TA_RIGHT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import mm
from reportlab.lib.utils import ImageReader
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen import canvas
from reportlab.platypus import (BaseDocTemplate, Frame, Image, KeepTogether, PageTemplate, Paragraph, Spacer,
                                Table, TableStyle)

from . import __version__
from . import apresentacao as A
from . import revisao as RV

TINTA = colors.HexColor("#0F1B2D")
CINZA = colors.HexColor("#475467")
CINZA_CLARO = colors.HexColor("#667085")
LINHA = colors.HexColor("#E4E7EC")
LINHA_FORTE = colors.HexColor("#D0D5DD")
FUNDO = colors.HexColor("#FAFBFC")
DESTAQUE = colors.HexColor("#0E6F84")
ALERTA_FUNDO, ALERTA_BORDA = colors.HexColor("#FFFAEB"), colors.HexColor("#FEDF89")
ERRO_FUNDO, ERRO_BORDA = colors.HexColor("#FEF3F2"), colors.HexColor("#FDA29B")

SUBTITULO = ("Contagem automatizada de núcleos em citologia oral esfoliativa (Feulgen + Fast Green), nas "
             "categorias do ensaio de micronúcleo em células da mucosa oral")
CAIXA_FIXA = ("Este relatório apresenta contagens estimadas por um programa de análise de imagens, sem "
              "interpretação diagnóstica. As categorias seguem os critérios de Bolognesi et al. (2013). Os "
              "resultados precisam ser conferidos por especialista.")
COMO_LER = [
    "A contagem é por núcleo, não por célula: em uma célula binucleada cada núcleo pode ser contado como BN, e "
    "cada micronúcleo é contado como um objeto. As frequências não são, por isso, diretamente comparáveis às do "
    "ensaio, expressas por 1.000 células diferenciadas; a base desta ferramenta inclui também núcleos de "
    "células basais.",
    "Categorias marcadas com “poucos exemplos na validação do modelo” não puderam ser avaliadas; seus números "
    "são os menos confiáveis e dependem da revisão.",
    "Regiões (quadrados de 240 µm) que tocam aglomerados de células são excluídas por inteiro, inclusive as "
    "células soltas que contenham.",
    "A pontuação do modelo (0 a 1) indica o quanto o modelo favorece a categoria; não é probabilidade de "
    "diagnóstico.",
]


# ------------------------------------------------------------------ fontes e estilos
def _fontes():
    normal, negrito = A.fonte_ttf(False), A.fonte_ttf(True)
    if "Sans" not in pdfmetrics.getRegisteredFontNames():
        if normal and negrito:
            pdfmetrics.registerFont(TTFont("Sans", normal))
            pdfmetrics.registerFont(TTFont("Sans-Bold", negrito))
            from reportlab.pdfbase.pdfmetrics import registerFontFamily
            registerFontFamily("Sans", normal="Sans", bold="Sans-Bold", italic="Sans", boldItalic="Sans-Bold")
        else:                                 # sem TTF: Helvetica (acentos latinos funcionam)
            return "Helvetica", "Helvetica-Bold"
    return "Sans", "Sans-Bold"


def _estilos():
    f, fb = _fontes()
    base = dict(fontName=f, fontSize=9, leading=11.5, textColor=TINTA)
    return {
        "f": f, "fb": fb,
        "titulo": ParagraphStyle("titulo", fontName=fb, fontSize=15, leading=18, textColor=TINTA),
        "sub": ParagraphStyle("sub", fontName=f, fontSize=8.5, leading=11, textColor=CINZA),
        "id": ParagraphStyle("id", fontName=f, fontSize=7, leading=9, textColor=CINZA, alignment=TA_RIGHT),
        "h": ParagraphStyle("h", fontName=fb, fontSize=11, leading=14, textColor=TINTA, spaceBefore=7, spaceAfter=3),
        "p": ParagraphStyle("p", **base),
        "pc": ParagraphStyle("pc", **{**base, "textColor": CINZA}),
        "nota": ParagraphStyle("nota", **{**base, "fontSize": 7.5, "leading": 9.5, "textColor": CINZA}),
        "cel": ParagraphStyle("cel", **{**base, "fontSize": 8.5, "leading": 10.5}),
        "celb": ParagraphStyle("celb", **{**base, "fontName": fb, "fontSize": 8.5, "leading": 10.5}),
        "celn": ParagraphStyle("celn", **{**base, "fontSize": 8.5, "leading": 10.5, "alignment": TA_RIGHT}),
        "celnb": ParagraphStyle("celnb", **{**base, "fontName": fb, "fontSize": 8.5, "leading": 10.5,
                                            "alignment": TA_RIGHT}),
        "obs": ParagraphStyle("obs", **{**base, "fontSize": 7.5, "leading": 9, "textColor": CINZA}),
        "k": ParagraphStyle("k", **{**base, "fontSize": 8, "leading": 10, "textColor": CINZA}),
        "rot": ParagraphStyle("rot", **{**base, "fontName": fb, "fontSize": 8, "leading": 10}),
        "leg": ParagraphStyle("leg", **{**base, "fontSize": 6.5, "leading": 8, "textColor": CINZA}),
        "item": ParagraphStyle("item", **{**base, "fontSize": 7.5, "leading": 9.4, "leftIndent": 9,
                                          "bulletIndent": 0}),
    }


def _x(t):
    """Texto para Paragraph (escapa &, <, >)."""
    return (str(t).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;"))


def _chip(cod, com_nome=False):
    nome = f" {_x(A.nome_categoria(cod))}" if com_nome else ""
    return f'<font color="{A.cor_hex(cod)}">■</font> {_x(cod)}{nome}'


# ------------------------------------------------------------------ rodapé com "Página n de m"
class _Canvas(canvas.Canvas):
    rodape = ("", "")

    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self._paginas = []

    def showPage(self):
        self._paginas.append(dict(self.__dict__))
        self._startPage()

    def save(self):
        total = len(self._paginas)
        for estado in self._paginas:
            self.__dict__.update(estado)
            self._rodape(total)
            canvas.Canvas.showPage(self)
        canvas.Canvas.save(self)

    def _rodape(self, total):
        f = "Sans" if "Sans" in pdfmetrics.getRegisteredFontNames() else "Helvetica"
        larg = A4[0] - 30 * mm
        self.setStrokeColor(LINHA)
        self.setLineWidth(0.5)
        self.line(15 * mm, 15 * mm, 15 * mm + larg, 15 * mm)
        self.setFillColor(CINZA_CLARO)
        self.setFont(f, 6.5)
        l1, l2 = self.rodape
        while pdfmetrics.stringWidth(l1, f, 6.5) > larg and len(l1) > 20:
            l1 = l1[:-2].rstrip() + "…"
        self.drawString(15 * mm, 11.5 * mm, l1)
        self.drawString(15 * mm, 8.5 * mm, l2)
        self.drawRightString(15 * mm + larg, 8.5 * mm, f"Página {self._pageNumber} de {total}")


# ------------------------------------------------------------------ peças
def _tabela(dados, larguras, estilo_extra=(), cabecalho=True):
    t = Table(dados, colWidths=larguras, repeatRows=1 if cabecalho else 0)
    est = [("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
           ("TOPPADDING", (0, 0), (-1, -1), 2.2), ("BOTTOMPADDING", (0, 0), (-1, -1), 2.2),
           ("LEFTPADDING", (0, 0), (-1, -1), 3), ("RIGHTPADDING", (0, 0), (-1, -1), 3),
           ("LINEBELOW", (0, 0), (-1, -1), 0.4, LINHA)]
    if cabecalho:
        est += [("LINEBELOW", (0, 0), (-1, 0), 0.8, LINHA_FORTE)]
    t.setStyle(TableStyle(est + list(estilo_extra)))
    return t


def _caixa(conteudo, fundo, borda, largura):
    t = Table([[c] for c in conteudo], colWidths=[largura])
    t.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, -1), fundo), ("BOX", (0, 0), (-1, -1), 0.6, borda),
                           ("LEFTPADDING", (0, 0), (-1, -1), 6), ("RIGHTPADDING", (0, 0), (-1, -1), 6),
                           ("TOPPADDING", (0, 0), (-1, -1), 3), ("BOTTOMPADDING", (0, 0), (-1, -1), 3)]))
    return t


def _recorte(item, lado_px, tamanho_mm=20):
    """Recorte da galeria com o contorno na cor da categoria e halo branco."""
    from PIL import Image as PImage, ImageDraw
    img = PImage.open(io.BytesIO(base64.b64decode(item["img"]))).convert("RGB")
    esc = img.width / float(lado_px)
    pts = [(x * esc, y * esc) for x, y in item["pol"]]
    if len(pts) >= 3:
        d = ImageDraw.Draw(img)
        fator = img.width / 320.0
        d.line(pts + [pts[0]], fill=(255, 255, 255), width=max(3, round(6 * fator)), joint="curve")
        d.line(pts + [pts[0]], fill=A.cor_rgb(item["cls"]), width=max(2, round(3 * fator)), joint="curve")
    buf = io.BytesIO()
    img.save(buf, "JPEG", quality=88)
    buf.seek(0)
    return Image(buf, width=tamanho_mm * mm, height=tamanho_mm * mm)


def _imagem(caminho, larg_max, alt_max):
    ir = ImageReader(str(caminho))
    w, h = ir.getSize()
    esc = min(larg_max / w, alt_max / h)
    return Image(str(caminho), width=w * esc, height=h * esc)


# ------------------------------------------------------------------ seções
def _secao_resultado(r, E, larg):
    t = A.tabela_categorias(r)
    if not t["classifica"]:
        tab = _tabela([[Paragraph("Total de núcleos detectados", E["celb"]),
                        Paragraph(A.fmt_int(t["total"]), E["celnb"])]], [larg * 0.7, larg * 0.3], cabecalho=False)
        return [tab, Spacer(1, 2), Paragraph("Este modelo só localiza e conta os núcleos; não atribui categorias.",
                                             E["nota"])]
    cab = [Paragraph("Categoria", E["k"]), Paragraph("Sigla", E["k"]), Paragraph("Núcleos", E["k"]),
           Paragraph(t["rotulo_freq_longo"], E["k"]), Paragraph("Observação", E["k"])]
    linhas, extra = [cab], []
    for a in t["anomalias"]:
        freq = A.fmt_dec(a["por_mil"], 1) if a["por_mil"] is not None else "—"
        linhas.append([Paragraph(_x(a["nome"]), E["cel"]), Paragraph(_chip(a["codigo"]), E["cel"]),
                       Paragraph(A.fmt_int(a["n"]), E["celn"]), Paragraph(freq, E["celnb"]),
                       Paragraph(_x("; ".join(a["obs"])), E["obs"])])
    if t["oa"]:
        linhas.append([Paragraph(_x(t["oa"]["nome"]), E["cel"]), Paragraph(_chip("OA"), E["cel"]),
                       Paragraph(A.fmt_int(t["oa"]["n"]), E["celn"]), "", ""])
    if t["sem_na"]:
        linhas.append([Paragraph("Total de núcleos detectados (base do cálculo)", E["celb"]), "",
                       Paragraph(A.fmt_int(t["total"]), E["celnb"]), "", ""])
        extra.append(("LINEABOVE", (0, len(linhas) - 1), (-1, len(linhas) - 1), 0.8, LINHA_FORTE))
    else:
        linhas.append([Paragraph("Núcleos analisáveis (base do cálculo)", E["celb"]), "",
                       Paragraph(A.fmt_int(t["analisaveis"]), E["celnb"]), "", ""])
        extra.append(("LINEABOVE", (0, len(linhas) - 1), (-1, len(linhas) - 1), 0.8, LINHA_FORTE))
        if t["na"]:
            linhas.append([Paragraph(_x(t["na"]["nome"]), E["cel"]), Paragraph(_chip("NA"), E["cel"]),
                           Paragraph(A.fmt_int(t["na"]["n"]), E["celn"]), "", ""])
        linhas.append([Paragraph("Total de núcleos detectados", E["cel"]), "",
                       Paragraph(A.fmt_int(t["total"]), E["celn"]), "", ""])
    tab = _tabela(linhas, [larg * 0.25, larg * 0.08, larg * 0.11, larg * 0.17, larg * 0.39], extra)
    notas = [A.nota_frequencia(t)]
    if t["situacao"] == "indicativo":
        notas.append(f"Valores só indicativos: menos de {A.fmt_int(A.limiares(r)[1])} núcleos na base.")
    elif t["situacao"] in ("insuficiente", "sem_base"):
        notas.append(f"Frequências não calculadas: menos de {A.fmt_int(A.limiares(r)[0])} núcleos na base.")
    if t["sem_metricas"]:
        notas.append("O desempenho deste modelo por categoria não foi registrado.")
    return [tab, Spacer(1, 2), Paragraph(_x(" ".join(notas)), E["nota"])]


def _secao_visao(r, pasta, E, larg, compacto=False):
    mini = pasta / "miniatura.jpg"
    out = []
    alt = 46 if compacto else (62 if A.e_lamina(r) else 58)
    img = _imagem(mini, larg, alt * mm) if mini.is_file() else None
    t = A.tabela_categorias(r)
    pres = ([c for c in ("OA", "NA") if any(k["codigo"] == c and k["n"] for k in r["nucleos"]["por_classe"])]
            + [a["codigo"] for a in t["anomalias"] if a["n"]]) if t["classifica"] else []
    leg = "   ".join(_chip(c) for c in pres)
    if A.e_lamina(r):
        txt = (f'<font color="#0E6F84">□</font> região analisada   <font color="#667085">■</font> aglomerado '
               f'excluído   {leg}<br/>Quadrados: regiões analisadas. Áreas acinzentadas: aglomerados excluídos. '
               "Pontos: núcleos, na cor da categoria.")
    else:
        txt = (leg + "<br/>" if leg else "") + "Contorno de cada núcleo na cor da categoria."
    if img is not None and not A.e_lamina(r) and not compacto:      # imagem quadrada: legenda ao lado
        t2 = Table([[img, Paragraph(txt, E["nota"])]], colWidths=[img.drawWidth + 5 * mm, larg - img.drawWidth - 5 * mm])
        t2.setStyle(TableStyle([("VALIGN", (0, 0), (-1, -1), "BOTTOM"), ("LEFTPADDING", (0, 0), (-1, -1), 0)]))
        return [t2]
    if img is not None:
        out.append(img)
    out += [Spacer(1, 2), Paragraph(txt, E["nota"])]
    return out


def _escolher_exemplos(itens, cod, marcas, n=4):
    da_cat = [it for it in itens if it["cls"] == cod]
    da_cat.sort(key=lambda it: -(it.get("p") or 0))
    if marcas:
        sim = [it for it in da_cat if marcas.get(it["id"]) == "sim"]
        resto = [it for it in da_cat if marcas.get(it["id"]) != "sim"]
        return (sim + resto)[:n]
    return da_cat[:n]


def _secao_exemplos(r, itens, lado, rev, E, larg):
    marcas = (rev or {}).get("marcas") or {}
    t = A.tabela_categorias(r)
    celulas, vazias = [], []
    larg_cel = larg / 2 - 3 * mm
    for a in t["anomalias"]:
        cod = a["codigo"]
        esc = _escolher_exemplos(itens, cod, marcas)
        rot = Paragraph(f'{_chip(cod, True)} · {A.fmt_int(len(esc))} de {A.fmt_int(a["n"])} candidatos', E["rot"])
        if not esc:
            vazias.append(cod)
            continue
        imgs = [_recorte(it, lado, 17) for it in esc]
        legs = []
        for it in esc:
            m = marcas.get(it["id"])
            selo = " · confirmado" if m == "sim" else " · não confirmado" if m == "nao" else ""
            legs.append(Paragraph(f'{it["id"]}<br/>{A.fmt_dec(it.get("p"), 2)}{selo}', E["leg"]))
        while len(imgs) < 4:
            imgs.append("")
            legs.append("")
        fotos = Table([imgs, legs], colWidths=[larg_cel / 4] * 4)
        fotos.setStyle(TableStyle([("LEFTPADDING", (0, 0), (-1, -1), 0), ("RIGHTPADDING", (0, 0), (-1, -1), 1),
                                   ("TOPPADDING", (0, 0), (-1, -1), 1), ("BOTTOMPADDING", (0, 0), (-1, -1), 0),
                                   ("VALIGN", (0, 0), (-1, -1), "TOP")]))
        cel = Table([[rot], [fotos]], colWidths=[larg_cel])
        cel.setStyle(TableStyle([("LEFTPADDING", (0, 0), (-1, -1), 0), ("RIGHTPADDING", (0, 0), (-1, -1), 0),
                                 ("TOPPADDING", (0, 0), (-1, -1), 1), ("BOTTOMPADDING", (0, 0), (-1, -1), 1)]))
        celulas.append(cel)
    out = []
    if celulas:
        if len(celulas) % 2:
            celulas.append("")
        grade = Table([celulas[i:i + 2] for i in range(0, len(celulas), 2)], colWidths=[larg / 2] * 2)
        grade.setStyle(TableStyle([("VALIGN", (0, 0), (-1, -1), "TOP"), ("LEFTPADDING", (0, 0), (-1, -1), 0),
                                   ("RIGHTPADDING", (0, 0), (-1, -1), 3 * mm), ("BOTTOMPADDING", (0, 0), (-1, -1), 3)]))
        out.append(grade)
    nota = ("Recortes de 80 µm em volta de cada núcleo; abaixo, o identificador e a pontuação do modelo (0 a 1). "
            + ("Primeiro os confirmados na revisão." if marcas else "Maiores pontuações; não revisados."))
    if vazias:
        nota = "Nenhum candidato em: " + ", ".join(f"{c} ({A.nome_categoria(c)})" for c in vazias) + ". " + nota
    return out + [Paragraph(_x(nota), E["nota"])]


def _secao_revisao(r, rv, E, larg, max_por_classe=None):
    if not rv or not rv["existe"]:
        return [Paragraph("Revisão da galeria: não realizada ou não incluída. Os números acima são estimativas "
                          "automáticas sem conferência.", E["p"])]
    if not rv["concluida"]:
        return [Paragraph(f"Revisão da galeria em andamento, não concluída: {A.fmt_int(rv['n_revisados'])} de "
                          f"{A.fmt_int(rv['n_itens'])} imagens revisadas"
                          + (f" por {_x(rv['revisor'])}" if rv["revisor"] else "")
                          + ". Os números acima são estimativas automáticas sem conferência.", E["p"])]
    out = [Paragraph(f"Revisada por <b>{_x(rv['revisor'] or '—')}</b> em {A.fmt_data(rv['data'])}.", E["p"]),
           Spacer(1, 3)]
    if rv["categorias"]:
        cab = [Paragraph(x, E["k"]) for x in ("Categoria", "Candidatos", "Exibidos na galeria", "Revisados",
                                              "Confirmados", "Não confirmados", "Por 1.000 após revisão")]
        linhas = [cab]
        for k in rv["categorias"]:
            pm = (A.fmt_dec(k["por_mil"], 1) if k["por_mil"] is not None else
                  ("—" if k["completa"] else "revisão incompleta"))
            linhas.append([Paragraph(_chip(k["codigo"], True), E["cel"])] +
                          [Paragraph(A.fmt_int(v), E["celn"]) for v in
                           (k["candidatos"], k["exibidos"], k["revisados"], k["confirmados"], k["nao_confirmados"])]
                          + [Paragraph(pm, E["celn"])])
        out.append(_tabela(linhas, [larg * w for w in (0.22, 0.11, 0.12, 0.11, 0.13, 0.13, 0.18)]))
        if rv["na"]:
            out.append(Spacer(1, 2))
            out.append(Paragraph(f"Amostra de “Não analisar”: {A.fmt_int(rv['na']['exibidos'])} exibidos; "
                                 f"{A.fmt_int(rv['na']['confirmados'])} confirmados como não analisáveis; "
                                 f"{A.fmt_int(rv['na']['nao_confirmados'])} não confirmados.", E["cel"]))
        out.append(Spacer(1, 2))
        out.append(Paragraph("A revisão confirma ou descarta os candidatos apontados pelo modelo; não recupera "
                             "anomalias que ele deixou de apontar. A base (núcleos analisáveis) continua sendo a "
                             "estimada pelo modelo."
                             + (f" A galeria exibe no máximo {A.fmt_int(max_por_classe)} candidatos por "
                                "categoria, os de maior pontuação." if max_por_classe else ""), E["nota"]))
    elif rv["sem_classe"]:
        s = rv["sem_classe"]
        out.append(Paragraph(f"Contornos conferidos: {A.fmt_int(s['revisados'])} de {A.fmt_int(s['exibidos'])} "
                             f"(corretos: {A.fmt_int(s['corretos'])}; incorretos: {A.fmt_int(s['incorretos'])}).",
                             E["p"]))
    return out


def _secao_modelo(r, E, larg):
    im = A.info_modelo(r)
    out = [Paragraph(f"<b>{_x(im['nome'])}</b> ({_x(im['tecnico'])}). {_x(im['descricao'])}", E["p"])]
    extra = []
    if im["treino"] and im["treino"] not in im["nome"] + im["descricao"]:
        extra.append(f"Treinado com as lâminas {_x(im['treino'])}.")
    if im["ajustado"]:
        extra.append("Ajustado para coloração Feulgen + Fast Green.")
    if im["na"]:
        extra.append(f"Categoria “Não analisar”: {_x(im['na'])}.")
    if extra:
        out.append(Paragraph(" ".join(extra), E["pc"]))
    if im["metricas"]:
        out.append(Paragraph("Desempenho na validação: " + "; ".join(f"{_x(k)}: <b>{v}</b>" for k, v in im["metricas"])
                             + ".", E["cel"]))
        out.append(Paragraph(_x(A.TEXTO_VALIDACAO), E["nota"]))
    elif im["ajustado"] or r["modelo"].get("classifica"):
        out.append(Paragraph("Desempenho de validação não registrado para este modelo.", E["nota"]))
    return out


def _secao_assinatura(E, larg):
    linha = "_" * 34
    dados = [[Paragraph(f"Revisado por: {linha}", E["p"]), Paragraph("Registro profissional: ______________", E["p"])],
             [Paragraph("Data: ____/____/________", E["p"]), Paragraph(f"Assinatura: {linha}", E["p"])],
             [Paragraph("Observações:", E["p"]), ""]]
    t = Table(dados, colWidths=[larg / 2, larg / 2], rowHeights=[7.5 * mm, 7.5 * mm, 6 * mm])
    t.setStyle(TableStyle([("VALIGN", (0, 0), (-1, -1), "BOTTOM"), ("LEFTPADDING", (0, 0), (-1, -1), 0)]))
    obs = Table([[""], [""]], colWidths=[larg], rowHeights=[6 * mm] * 2)
    obs.setStyle(TableStyle([("LINEBELOW", (0, 0), (-1, -1), 0.5, LINHA_FORTE)]))
    return [t, obs]


# ------------------------------------------------------------------ montagem
def gerar(pasta, destino=None):
    """Gera (ou refaz) o PDF da análise em `pasta`. Devolve o caminho do arquivo."""
    pasta = Path(pasta)
    r = json.loads((pasta / "resumo.json").read_text(encoding="utf-8"))
    dados_gal = {}
    if (pasta / RV.ITENS).is_file():
        dados_gal = json.loads((pasta / RV.ITENS).read_text(encoding="utf-8"))
    itens = dados_gal.get("itens", [])
    rev = RV.carregar(pasta)
    rv = RV.resumir(r, itens, rev, A.limiares(r)[0])
    E = _estilos()
    revisado = bool(rev and rev.get("concluida"))
    destino = Path(destino) if destino else pasta / A.nome_pdf(r, revisado)
    larg = A4[0] - 30 * mm
    im = A.info_modelo(r)

    doc = BaseDocTemplate(str(destino), pagesize=A4, leftMargin=15 * mm, rightMargin=15 * mm, topMargin=14 * mm,
                          bottomMargin=19 * mm, title=f"Relatório da análise · {A.titulo_analise(r)}",
                          author="Ferramenta de apoio à contagem de núcleos em citologia oral",
                          subject=SUBTITULO, creator=f"ferramenta {__version__}")
    doc.addPageTemplates([PageTemplate(id="pagina", frames=[Frame(doc.leftMargin, doc.bottomMargin, doc.width,
                                                                    doc.height, id="f", leftPadding=0,
                                                                    rightPadding=0, topPadding=0,
                                                                    bottomPadding=0)])])
    h = []
    num = [0]

    def secao(titulo):
        num[0] += 1
        return Paragraph(f"{num[0]}. {_x(titulo)}", E["h"])

    # cabeçalho e caixa fixa
    cab = Table([[[Paragraph("Relatório da análise", E["titulo"]), Spacer(1, 2), Paragraph(SUBTITULO, E["sub"])],
                  Paragraph(f"Análise<br/>{_x(pasta.name)}", E["id"])]], colWidths=[larg * 0.72, larg * 0.28])
    cab.setStyle(TableStyle([("VALIGN", (0, 0), (-1, -1), "TOP"), ("LEFTPADDING", (0, 0), (-1, -1), 0),
                             ("RIGHTPADDING", (0, 0), (-1, -1), 0), ("LINEBELOW", (0, 0), (-1, 0), 1.2, DESTAQUE),
                             ("BOTTOMPADDING", (0, 0), (-1, -1), 5)]))
    h += [cab, Spacer(1, 5), _caixa([Paragraph(_x(CAIXA_FIXA), E["pc"])], FUNDO, LINHA_FORTE, larg)]

    # 1. identificação
    cod = A.codigo_amostra(r)
    ident = [("Amostra (arquivo)", A.nome_arquivo(r)), ("Código da amostra", cod or "____________________"),
             ("Tipo", A.tipo_entrada(r)), ("Tamanho do pixel", A.texto_pixel(r)),
             ("Data da análise", A.fmt_data(r["tempo"]["inicio"])), ("Modelo", im["nome"])]
    linhas = []
    for i in range(0, len(ident), 2):
        linha = []
        for k, v in ident[i:i + 2]:
            linha += [Paragraph(_x(k), E["k"]), Paragraph(_x(v), E["cel"])]
        linhas.append(linha)
    h += [secao("Identificação"), _tabela(linhas, [larg * 0.19, larg * 0.31, larg * 0.17, larg * 0.33],
                                          cabecalho=False)]

    # alertas condicionais
    als = A.alertas(r)
    if als:
        erro = any(a["nivel"] == "erro" for a in als)
        h += [Spacer(1, 6), _caixa([Paragraph(f"<b>{_x(a['titulo'])}.</b> {_x(a['texto'])}", E["cel"]) for a in als],
                                   ERRO_FUNDO if erro else ALERTA_FUNDO, ERRO_BORDA if erro else ALERTA_BORDA, larg)]

    # 2. resultado
    h += [secao("Resultado")] + _secao_resultado(r, E, larg)
    # 3. regiões e 4. visão geral
    sec3 = [secao("Regiões analisadas" if A.e_lamina(r) else "Imagem analisada"),
            Paragraph(_x(A.texto_regioes(r)), E["p"])]
    if r["modelo"].get("classifica"):
        h += [KeepTogether(sec3), KeepTogether([secao("Visão geral")] + _secao_visao(r, pasta, E, larg))]
    else:                      # só contagem: lado a lado, para o relatório caber numa página
        sec4 = [secao("Visão geral")] + _secao_visao(r, pasta, E, larg / 2 - 2 * mm, compacto=True)
        lado = Table([[sec3, sec4]], colWidths=[larg / 2, larg / 2])
        lado.setStyle(TableStyle([("VALIGN", (0, 0), (-1, -1), "TOP"), ("LEFTPADDING", (0, 0), (-1, -1), 0),
                                  ("RIGHTPADDING", (0, 0), (0, -1), 4 * mm), ("RIGHTPADDING", (1, 0), (1, -1), 0),
                                  ("TOPPADDING", (0, 0), (-1, -1), 0)]))
        h += [lado]
    # 5. exemplos
    if r["modelo"].get("classifica") and itens:
        h += [KeepTogether([secao("Exemplos de candidatos por categoria")]
                           + _secao_exemplos(r, itens, dados_gal.get("lado", 320), rev, E, larg))]
    # 6. revisão
    h += [KeepTogether([secao("Revisão da galeria")]
                       + _secao_revisao(r, rv, E, larg, dados_gal.get("max_por_classe")))]
    # 7. modelo
    h += [KeepTogether([secao("Sobre o modelo")] + _secao_modelo(r, E, larg))]
    # 8. como ler
    if r["modelo"].get("classifica"):
        itens_ler = (([] if r["parametros"].get("sem_na") else [A.TEXTO_ANALISAVEL]) + [COMO_LER[0]]
                     + ([COMO_LER[1]] if A.bandeiras(r) else []) + ([COMO_LER[2]] if A.e_lamina(r) else [])
                     + [COMO_LER[3]])
        if A.e_parcial(r):
            itens_ler.append(next(a["texto"] for a in als if a["chave"] == "parcial"))
    else:   # só contagem: o que importa já está nos alertas e na seção das regiões
        itens_ler = []
    if itens_ler:
        h += [KeepTogether([secao("Como ler este relatório")]
                           + [Paragraph(_x(t), E["item"], bulletText="•") for t in itens_ler])]
    # 9. conferência
    h += [KeepTogether([secao("Conferência por especialista")] + _secao_assinatura(E, larg))]

    gerado = A.fmt_data(datetime.now())
    l1 = (f"Ferramenta de apoio à contagem de núcleos em citologia oral · versão {__version__} · modelo: "
          f"{im['nome']} ({im['tecnico']})")
    l2 = f"Gerado em {gerado} · Documento gerado automaticamente; resultados sujeitos à confirmação por especialista."

    class C(_Canvas):
        rodape = (l1, l2)
    tmp = destino.with_name(destino.stem + ".tmp.pdf")
    doc.filename = str(tmp)
    try:
        doc.build(h, canvasmaker=C)
        # o nome final pode estar aberto (e bloqueado) num leitor de PDF: tenta _2, _3...
        for k in range(1, 10):
            alvo = destino if k == 1 else destino.with_name(f"{destino.stem}_{k}.pdf")
            try:
                tmp.replace(alvo)
                return alvo
            except PermissionError:
                continue
        raise PermissionError(f"{destino.name} e as alternativas estão abertos em outro programa")
    finally:
        if tmp.exists():
            try:
                tmp.unlink()
            except OSError:
                pass


# ------------------------------------------------------------------ relatório da contagem pela especialista
SUBTITULO_CONTAGEM = ("Contagem de núcleos por especialista, assistida por computador, em citologia oral esfoliativa "
                      "(Feulgen + Fast Green), nas categorias do ensaio de micronúcleo em células da mucosa oral")
CAIXA_CONTAGEM = ("Nesta contagem o programa apenas localizou e contornou os núcleos. A categoria de cada núcleo "
                  "foi atribuída pela especialista identificada abaixo, segundo os critérios de Bolognesi et al. "
                  "(2013), sem ver a categoria sugerida pelo modelo.")


def _construir(doc, h, destino, rodape):
    class C(_Canvas):
        pass
    C.rodape = rodape
    tmp = destino.with_name(destino.stem + ".tmp.pdf")
    doc.filename = str(tmp)
    try:
        doc.build(h, canvasmaker=C)
        for k in range(1, 10):                      # o nome final pode estar aberto num leitor de PDF
            alvo = destino if k == 1 else destino.with_name(f"{destino.stem}_{k}.pdf")
            try:
                tmp.replace(alvo)
                return alvo
            except PermissionError:
                continue
        raise PermissionError(f"{destino.name} e as alternativas estão abertos em outro programa")
    finally:
        if tmp.exists():
            try:
                tmp.unlink()
            except OSError:
                pass


def gerar_contagem(pasta, destino=None):
    """PDF da contagem pela especialista (contagem.json), feito só a partir da pasta da análise."""
    from . import contagem as CT
    pasta = Path(pasta)
    st = CT.carregar(pasta)
    ct = CT.resumir(pasta, st)
    r = json.loads((pasta / "resumo.json").read_text(encoding="utf-8"))
    E = _estilos()
    destino = Path(destino) if destino else pasta / CT.nome_pdf(pasta, st)
    larg = A4[0] - 30 * mm
    im = A.info_modelo(r)
    doc = BaseDocTemplate(str(destino), pagesize=A4, leftMargin=15 * mm, rightMargin=15 * mm, topMargin=14 * mm,
                          bottomMargin=19 * mm, title=f"Relatório da contagem · {A.titulo_analise(r)}",
                          author=ct["avaliadora"] or "Ferramenta de apoio à contagem de núcleos em citologia oral",
                          subject=SUBTITULO_CONTAGEM, creator=f"ferramenta {__version__}")
    doc.addPageTemplates([PageTemplate(id="pagina", frames=[Frame(doc.leftMargin, doc.bottomMargin, doc.width,
                                                                    doc.height, id="f", leftPadding=0,
                                                                    rightPadding=0, topPadding=0,
                                                                    bottomPadding=0)])])
    h, num = [], [0]

    def secao(titulo):
        num[0] += 1
        return Paragraph(f"{num[0]}. {_x(titulo)}", E["h"])

    cab = Table([[[Paragraph("Relatório da contagem", E["titulo"]), Spacer(1, 2),
                   Paragraph(SUBTITULO_CONTAGEM, E["sub"])],
                  Paragraph(f"Análise<br/>{_x(pasta.name)}", E["id"])]], colWidths=[larg * 0.72, larg * 0.28])
    cab.setStyle(TableStyle([("VALIGN", (0, 0), (-1, -1), "TOP"), ("LEFTPADDING", (0, 0), (-1, -1), 0),
                             ("RIGHTPADDING", (0, 0), (-1, -1), 0), ("LINEBELOW", (0, 0), (-1, 0), 1.2, DESTAQUE),
                             ("BOTTOMPADDING", (0, 0), (-1, -1), 5)]))
    h += [cab, Spacer(1, 5), _caixa([Paragraph(_x(CAIXA_CONTAGEM), E["pc"])], FUNDO, LINHA_FORTE, larg)]

    # 1. identificação
    cod = A.codigo_amostra(r)
    concl = A.fmt_data(ct["data_conclusao"]) if ct["data_conclusao"] else "em andamento"
    ident = [("Amostra (arquivo)", A.nome_arquivo(r)), ("Código da amostra", cod or "____________________"),
             ("Contagem feita por", ct["avaliadora"] or "—"), ("Concluída em", concl),
             ("Localização dos núcleos", im["nome"]), ("Tamanho do pixel", A.texto_pixel(r))]
    linhas = []
    for i in range(0, len(ident), 2):
        linha = []
        for k, v in ident[i:i + 2]:
            linha += [Paragraph(_x(k), E["k"]), Paragraph(_x(v), E["cel"])]
        linhas.append(linha)
    h += [secao("Identificação"), _tabela(linhas, [larg * 0.19, larg * 0.31, larg * 0.19, larg * 0.31],
                                          cabecalho=False)]

    # aviso: abaixo da meta ou base pequena
    avisos = []
    if not ct["meta_atingida"]:
        motivo = (" Todos os núcleos detectados nas regiões analisadas já foram classificados." if ct["esgotou"]
                  else "")
        avisos.append(f"<b>Abaixo da meta.</b> {A.fmt_int(ct['analisaveis'])} núcleos analisáveis classificados, "
                      f"de uma meta de {A.fmt_int(ct['alvo'])}.{_x(motivo)}")
    if ct["frequencias"] == "indicativas":
        avisos.append(f"<b>Valores só indicativos.</b> Menos de {A.fmt_int(ct['indicativo'])} núcleos na base.")
    elif ct["frequencias"] == "nao":
        avisos.append(f"<b>Frequências não calculadas.</b> Menos de {A.fmt_int(ct['minimo'])} núcleos na base.")
    if avisos:
        h += [Spacer(1, 6), _caixa([Paragraph(a, E["cel"]) for a in avisos], ALERTA_FUNDO, ALERTA_BORDA, larg)]

    # 2. resultado
    cabt = [Paragraph("Categoria", E["k"]), Paragraph("Sigla", E["k"]), Paragraph("Núcleos", E["k"]),
            Paragraph("Por 1.000 núcleos analisáveis", E["k"])]
    tab, extra = [cabt], []
    por = {c["codigo"]: c for c in ct["categorias"]}
    for c in ct["categorias"]:
        if not c["anomalia"]:
            continue
        freq = A.fmt_dec(c["por_mil"], 1) if c["por_mil"] is not None else "—"
        tab.append([Paragraph(_x(c["nome"]), E["cel"]), Paragraph(_chip(c["codigo"]), E["cel"]),
                    Paragraph(A.fmt_int(c["n"]), E["celn"]), Paragraph(freq, E["celnb"])])
    tab.append([Paragraph(_x(por["OA"]["nome"]), E["cel"]), Paragraph(_chip("OA"), E["cel"]),
                Paragraph(A.fmt_int(por["OA"]["n"]), E["celn"]), ""])
    tab.append([Paragraph("Núcleos analisáveis (base do cálculo)", E["celb"]), "",
                Paragraph(A.fmt_int(ct["analisaveis"]), E["celnb"]), ""])
    extra.append(("LINEABOVE", (0, len(tab) - 1), (-1, len(tab) - 1), 0.8, LINHA_FORTE))
    tab.append([Paragraph(_x(por["NA"]["nome"]), E["cel"]), Paragraph(_chip("NA"), E["cel"]),
                Paragraph(A.fmt_int(ct["na"]), E["celn"]), ""])
    tab.append([Paragraph("Não é núcleo (objeto detectado pelo programa e rejeitado)", E["cel"]),
                Paragraph("NAO", E["cel"]), Paragraph(A.fmt_int(ct["nao_nucleo"]), E["celn"]), ""])
    tab.append([Paragraph("Mesma célula (núcleo de célula já contada)", E["cel"]),
                Paragraph("MC", E["cel"]), Paragraph(A.fmt_int(ct.get("mesma_celula", 0)), E["celn"]), ""])
    tab.append([Paragraph("Total de objetos classificados", E["cel"]), "",
                Paragraph(A.fmt_int(ct["total"]), E["celn"]), ""])
    h += [secao("Resultado da contagem"),
          _tabela(tab, [larg * 0.47, larg * 0.1, larg * 0.15, larg * 0.28], extra), Spacer(1, 2),
          Paragraph(_x("Frequência = núcleos da categoria ÷ núcleos analisáveis × 1.000. Núcleos analisáveis são os "
                       "classificados pela especialista, menos “Não analisar”, “Não é núcleo” e “Mesma célula”; "
                       "assim, uma célula binucleada conta uma vez, como no ensaio."), E["nota"])]

    # 3. como foi feita
    obs = [s for s in (st or {}).get("respostas", {}).values() if s.get("obs")]
    texto = (f"O programa localizou os núcleos nas regiões de {A.fmt_int(r['parametros'].get('campo_um', 240))} µm "
             f"analisadas da {'lâmina' if A.e_lamina(r) else 'imagem'} ({A.fmt_int(ct['regioes_total'])} regiões com "
             f"ao menos um núcleo detectado). As regiões foram apresentadas em ordem sorteada e, dentro de cada "
             f"uma, núcleo a núcleo. Foram usadas {A.fmt_int(ct['regioes_usadas'])} regiões, "
             f"{A.fmt_int(ct['regioes_completas'])} delas com todos os núcleos classificados; "
             f"{A.fmt_int(ct['regioes_descartadas'])} foram descartadas pela especialista. ")
    if ct["mediana_s"] is not None:
        texto += (f"Tempo de classificação: {A.fmt_duracao(ct['tempo_trabalho_s'])} "
                  f"(mediana de {A.fmt_dec(ct['mediana_s'], 1)} s por núcleo; pausas acima de 1 minuto não contam). ")
    if obs:
        texto += f"{A.fmt_int(len(obs))} núcleos receberam descrição livre (ver contagem_respostas.csv)."
    h += [KeepTogether([secao("Como a contagem foi feita"), Paragraph(_x(texto), E["p"])])]

    # 4. como ler
    itens_ler = ["Cada célula conta uma vez: o segundo núcleo de uma célula binucleada e um micronúcleo delimitado à "
                 "parte do núcleo principal entram como “Mesma célula”, fora da base. A base inclui núcleos de células "
                 "basais, e não apenas de células diferenciadas; as frequências não são, por isso, diretamente "
                 "comparáveis às do ensaio, expressas por 1.000 células diferenciadas.",
                 "Núcleos que o programa não detectou não entram na contagem; objetos que ele detectou e que não são "
                 "núcleos foram rejeitados pela especialista (“Não é núcleo”)."]
    if A.e_lamina(r):
        itens_ler.append(COMO_LER[2])
    h += [KeepTogether([secao("Como ler este relatório")]
                       + [Paragraph(_x(t), E["item"], bulletText="•") for t in itens_ler])]
    # 5. assinatura
    linha = "_" * 34
    ass = Table([[Paragraph(f"Contado por: {linha}", E["p"]), Paragraph("Registro profissional: ______________", E["p"])],
                 [Paragraph("Data: ____/____/________", E["p"]), Paragraph(f"Assinatura: {linha}", E["p"])]],
                colWidths=[larg / 2, larg / 2], rowHeights=[7.5 * mm, 7.5 * mm])
    ass.setStyle(TableStyle([("VALIGN", (0, 0), (-1, -1), "BOTTOM"), ("LEFTPADDING", (0, 0), (-1, -1), 0)]))
    h += [KeepTogether([secao("Responsável pela contagem"), ass])]

    gerado = A.fmt_data(datetime.now())
    l1 = (f"Ferramenta de apoio à contagem de núcleos em citologia oral · versão {__version__} · localização dos "
          f"núcleos: {im['nome']} ({im['tecnico']})")
    l2 = f"Gerado em {gerado} · Categorias atribuídas pela especialista; o programa só localizou os núcleos."
    return _construir(doc, h, destino, (l1, l2))
