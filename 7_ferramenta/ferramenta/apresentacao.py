"""Apresentação dos resultados: números em pt-BR, nomes das categorias, alertas, texto do
modelo e o HTML do resultado.

O mesmo HTML aparece na página da análise (modo "web") e no resumo.html (modo
"arquivo"); o PDF (relatorio.py) usa as mesmas funções de dados e os mesmos textos.
"""

import html
import importlib.util
import json
import math
from datetime import datetime
from pathlib import Path

from . import __version__
from . import config as K

WEB = Path(__file__).resolve().parent / "web"
ESTILO = WEB / "estilo.css"
ICONES = WEB / "icones.svg"

AVISO = ("Ferramenta de apoio. As contagens e categorias são estimativas automáticas e precisam ser "
         "conferidas por especialista antes de qualquer uso clínico ou científico.")

# cor de cada categoria (RGB), validada para daltonismo (revisão de design): tabela,
# miniatura, mosaico, galeria, QuPath e PDF
CORES = {"OA": (71, 85, 105), "NA": (139, 149, 163), "PN": (46, 26, 110), "CL": (232, 180, 0),
         "CR": (158, 34, 40), "BN": (47, 99, 225), "BR": (61, 155, 103), "MN": (228, 73, 25),
         "sem classe": (255, 212, 0)}
COR_REGIAO = (14, 111, 132)          # primária (petróleo): regiões analisadas
COR_AGLOMERADO = (102, 112, 133)     # cinza: aglomerados excluídos

OBS_FIXAS = {"BN": "conta núcleos: cada célula binucleada pode contar 2",
             "MN": "conta células micronucleadas: a classe fica no núcleo principal"}
TEXTO_ANALISAVEL = ("Núcleo analisável é todo núcleo detectado que o modelo não classificou como "
                    "“Não analisar”, categoria que reúne células muito sobrepostas ou deformadas, núcleos "
                    "desfocados ou cortados e objetos que não são núcleos. A frequência de cada categoria é "
                    "calculada sobre esses núcleos, como no protocolo do ensaio.")
TEXTO_VALIDACAO = ("Medido em regiões separadas das mesmas lâminas usadas no treinamento; em lâminas novas o "
                   "desempenho tende a ser menor. F1 combina sensibilidade e valor preditivo positivo; vai "
                   "de 0 a 1.")


def cor_rgb(cod):
    return CORES.get(cod, CORES["sem classe"])


def cor_hex(cod):
    return "#%02X%02X%02X" % cor_rgb(cod)


def fonte_ttf(negrito=False):
    """DejaVu Sans (vem com o matplotlib) ou, na falta, Segoe UI/Arial do Windows."""
    nome = "DejaVuSans-Bold.ttf" if negrito else "DejaVuSans.ttf"
    try:
        spec = importlib.util.find_spec("matplotlib")
        if spec and spec.submodule_search_locations:
            p = Path(list(spec.submodule_search_locations)[0]) / "mpl-data" / "fonts" / "ttf" / nome
            if p.is_file():
                return str(p)
    except Exception:
        pass
    for p in (("C:/Windows/Fonts/segoeuib.ttf", "C:/Windows/Fonts/arialbd.ttf") if negrito else
              ("C:/Windows/Fonts/segoeui.ttf", "C:/Windows/Fonts/arial.ttf")):
        if Path(p).is_file():
            return p
    return None


# ------------------------------------------------------------------ categorias
_REF = None


def ref_classes():
    global _REF
    if _REF is None:
        _REF = K.carregar_classes()
        _REF["nomes"] = {v["codigo"]: v["nome"] for v in _REF["classes"].values()}
    return _REF


def nome_categoria(cod):
    """Nome com acento, sempre de comum/classes.json (nunca do meta.json do modelo)."""
    if cod == "sem classe":
        return "Núcleo (sem categoria)"
    return ref_classes()["nomes"].get(cod, cod)


def ordem_anomalias():
    return list(ref_classes()["anomalias"])


# ------------------------------------------------------------------ números e datas
def fmt_int(v):
    if v is None or v == "":
        return "—"
    return f"{int(v):,}".replace(",", ".")


def fmt_dec(v, casas=1):
    if v is None or v == "" or (isinstance(v, float) and math.isnan(v)):
        return "—"
    t = f"{float(v):,.{casas}f}"
    return t.replace(",", "§").replace(".", ",").replace("§", ".")


def fmt_pct(parte, todo):
    if not todo:
        return "—"
    x = 100 * parte / todo
    if x >= 99.95 or x == 0:
        return f"{x:.0f}%"
    return fmt_dec(x, 1 if x >= 0.1 else 2) + "%"


def fmt_mpp(v):
    if not v:
        return "—"
    return f"{float(v):.6f}".rstrip("0").rstrip(".").replace(".", ",")


def _data(v):
    if v is None or v == "":
        return None
    if isinstance(v, (int, float)):
        return datetime.fromtimestamp(v)
    try:
        return datetime.fromisoformat(str(v))
    except ValueError:
        return None


def fmt_data(v, hora=True):
    d = _data(v)
    if not d:
        return "—"
    return d.strftime("%d/%m/%Y %H:%M" if hora else "%d/%m/%Y")


def fmt_duracao(s):
    if s is None:
        return "—"
    s = int(round(float(s)))
    if s < 60:
        return f"{s} s"
    if s < 3600:
        return f"{s // 60} min {s % 60} s" if s % 60 else f"{s // 60} min"
    h, m = s // 3600, round((s % 3600) / 60)
    if m == 60:
        h, m = h + 1, 0
    return f"{h} h {m:02d} min" if m else f"{h} h"


def plural(n, um, varios):
    return f"{fmt_int(n)} {um if n == 1 else varios}"


def fmt_mb(mb):
    if not mb:
        return "—"
    return f"{fmt_dec(mb / 1000, 1)} GB" if mb >= 1000 else f"{fmt_dec(mb, 1)} MB"


# ------------------------------------------------------------------ dados derivados do resumo
def e_lamina(r):
    return "linhas" in r["campos"]


def e_parcial(r):
    c, p = r["campos"], r["parametros"]
    return bool(p.get("max_campos")) and e_lamina(r) and c["processados"] < c["analisaveis"]


def nome_arquivo(r):
    e = r["entrada"]
    return e.get("nome") or Path(e["arquivo"]).name


def codigo_amostra(r):
    return (r.get("amostra") or {}).get("codigo") or ""


def titulo_analise(r):
    cod = codigo_amostra(r)
    return f"Amostra {cod}" if cod else nome_arquivo(r)


def tipo_entrada(r):
    e = r["entrada"]
    if e_lamina(r) or e.get("tipo") == "lâmina":
        # O formato do arquivo (ex.: .svs, criado pela Aperio) não identifica o scanner: arquivos de
        # outros equipamentos também são gravados nele. Por isso o fabricante não é mostrado aqui.
        return "Lâmina digitalizada"
    return "Imagem isolada"


def texto_pixel(r):
    e = r["entrada"]
    origem = "lido do arquivo" if e.get("origem_mpp") == "metadados da lâmina" else "informado pelo usuário"
    cal = (r.get("parametros") or {}).get("calibracao")
    if cal and origem == "informado pelo usuário":
        origem = f"{cal}"
    return f"{fmt_mpp(e['mpp'])} µm ({origem})"


def nome_pdf(r, revisado=False):
    import re
    base = codigo_amostra(r) or Path(nome_arquivo(r)).stem
    base = re.sub(r"[^\w\-]+", "_", base).strip("_")[:40] or "analise"
    d = _data(r["tempo"]["inicio"]) or datetime.now()
    return f"relatorio_{base}_{d:%Y%m%d-%H%M}{'_revisado' if revisado else ''}.pdf"


def pdf_atual(pasta, r):
    """O relatório mais recente da pasta (o revisado, depois de "Concluir revisão")."""
    pdfs = [p for p in Path(pasta).glob("relatorio_*.pdf") if not p.name.endswith(".tmp.pdf")] if pasta else []
    return max(pdfs, key=lambda p: p.stat().st_mtime).name if pdfs else nome_pdf(r)


def limiares(r):
    f = (r.get("parametros") or {}).get("frequencias") or {}
    return int(f.get("minimo", 100)), int(f.get("indicativo", 1000))


def min_por_regiao(r):
    a = (r.get("parametros") or {}).get("alertas") or {}
    return float(a.get("min_nucleos_por_regiao", 0.2))


def _metricas(r):
    meta = (r["modelo"].get("meta") or {})
    m = meta.get("metricas_validacao") or {}
    return m if isinstance(m, dict) else {}


def bandeiras(r):
    """{código: texto} das categorias com poucos exemplos na validação do modelo."""
    met = _metricas(r)
    if not any(k.startswith("n_gt_") for k in met):
        return {}
    out = {}
    for cod in ordem_anomalias():
        n = met.get(f"n_gt_{cod}")
        if not isinstance(n, (int, float)) or n < 10:
            out[cod] = "poucos exemplos na validação do modelo; resultado pouco confiável"
    return out


def tabela_categorias(r):
    """Linhas da tabela principal, na ordem do protocolo, com as regras de base mínima."""
    n, p = r["nucleos"], r["parametros"]
    classifica = bool(r["modelo"].get("classifica"))
    sem_na = bool(p.get("sem_na"))
    base = (n["total"] if sem_na else n.get("analisaveis")) or 0
    minimo, indicativo = limiares(r)
    situacao = ("sem_base" if not base else "insuficiente" if base < minimo else
                "indicativo" if base < indicativo else "ok")
    mostrar = situacao in ("ok", "indicativo")
    flags = bandeiras(r)
    por = {k["codigo"]: k for k in n["por_classe"]}
    anom = []
    for cod in ordem_anomalias():
        if cod not in por:
            continue
        k = por[cod]
        obs = [t for t in (OBS_FIXAS.get(cod), flags.get(cod)) if t]
        anom.append({"codigo": cod, "nome": nome_categoria(cod), "n": k["n"],
                     "por_mil": k["por_mil"] if mostrar else None, "obs": obs})
    maxn = max([a["n"] for a in anom] or [0])
    for a in anom:
        a["barra"] = (100 * a["n"] / maxn) if maxn else 0
    linha = lambda cod: {"codigo": cod, "nome": nome_categoria(cod), "n": por[cod]["n"]} if cod in por else None
    return {"classifica": classifica, "sem_na": sem_na, "base": base, "situacao": situacao,
            "rotulo_freq": "Por 1.000 detectados" if sem_na else "Por 1.000 analisáveis",
            "rotulo_freq_longo": ("Por 1.000 núcleos detectados" if sem_na else
                                  "Por 1.000 núcleos analisáveis"),
            "anomalias": anom, "oa": linha("OA"), "na": None if sem_na else linha("NA"),
            "total": n["total"], "analisaveis": n.get("analisaveis"), "n_na": n.get("na") or 0,
            "candidatos": sum(a["n"] for a in anom), "sem_metricas": classifica and not _metricas(r)}


def nota_frequencia(t):
    if t["sem_na"]:
        return "Frequência = núcleos da categoria ÷ núcleos detectados × 1.000."
    return "Frequência = núcleos da categoria ÷ núcleos analisáveis × 1.000."


def alertas(r):
    """Alertas condicionais (âmbar ou vermelho), só quando se aplicam."""
    out = []
    c, n, e = r["campos"], r["nucleos"], r["entrada"]
    lam = e_lamina(r)
    t = tabela_categorias(r)
    minimo, indicativo = limiares(r)
    if e_parcial(r):
        out.append({"nivel": "aviso", "chave": "parcial", "titulo": "Análise parcial (teste rápido)",
                    "texto": f"Foram analisadas {fmt_int(c['processados'])} das {fmt_int(c['analisaveis'])} "
                             f"regiões elegíveis ({fmt_pct(c['processados'], c['analisaveis'])}), espalhadas "
                             "pela lâmina. As contagens valem só para essas regiões e não devem ser "
                             "extrapoladas para a lâmina inteira"
                             + ("; as frequências são uma estimativa preliminar" if t["classifica"] else "")
                             + ". Não use como contagem da lâmina."})
    if lam and c["analisaveis"] == 0:
        out.append({"nivel": "erro", "chave": "sem_regioes", "titulo": "Nenhuma região com células soltas",
                    "texto": f"Nenhuma região com células soltas foi encontrada: {fmt_int(c['fundo'])} sem "
                             f"material e {fmt_int(c.get('placa_detectada', c['placa']))} com aglomerados. "
                             "Confira a visão geral; se a lâmina tem células soltas, avise o responsável "
                             "técnico (os limites de detecção do fundo podem não servir para este scanner)."})
    elif n["total"] == 0:
        onde = f"nas {fmt_int(c['processados'])} regiões analisadas" if lam else "nesta imagem"
        causas = ["tamanho do pixel incorreto", "coloração diferente de Feulgen + Fast Green",
                  "imagem desfocada ou muito clara"]
        if e_parcial(r):
            causas.append("análise parcial em regiões com poucas células")
        causas.append("modelo que não se aplica a esta coloração")
        out.append({"nivel": "aviso", "chave": "zero", "titulo": "Nenhum núcleo foi encontrado",
                    "texto": f"Nenhum núcleo foi encontrado {onde}. Possíveis causas: " + "; ".join(causas)
                             + ". Confira a visão geral abaixo."})
    elif lam and c["processados"] and n["total"] / c["processados"] < min_por_regiao(r):
        out.append({"nivel": "aviso", "chave": "poucos_por_regiao", "titulo": "Poucos núcleos para a área analisada",
                    "texto": f"{'Foi encontrado' if n['total'] == 1 else 'Foram encontrados'} "
                             f"{plural(n['total'], 'núcleo', 'núcleos')} em "
                             f"{plural(c['processados'], 'região', 'regiões')} "
                             f"({fmt_dec(n['total'] / c['processados'], 2)} por região). Confira na visão geral e nas "
                             "regiões com mais núcleos se os núcleos visíveis foram contornados; confira também o "
                             "tamanho do pixel e se o modelo se aplica a esta coloração."})
    if t["classifica"] and n["total"] > 0:
        quais = "detectados" if t["sem_na"] else "analisáveis"
        if t["situacao"] in ("sem_base", "insuficiente"):
            out.append({"nivel": "aviso", "chave": "base", "titulo": f"Poucos núcleos {quais}",
                        "texto": f"Apenas {fmt_int(t['base'])} núcleos {quais}. Com menos de {fmt_int(minimo)}, "
                                 "uma única célula muda demais a frequência: as frequências por 1.000 não são "
                                 "calculadas."})
        elif t["situacao"] == "indicativo":
            out.append({"nivel": "aviso", "chave": "base", "titulo": f"Poucos núcleos {quais}",
                        "texto": f"Poucos núcleos {quais} ({fmt_int(t['base'])}). Com menos de "
                                 f"{fmt_int(indicativo)}, uma única célula muda muito a frequência; os valores "
                                 "por 1.000 são só indicativos."})
    if t["classifica"] and t["sem_na"]:
        out.append({"nivel": "aviso", "chave": "sem_na", "titulo": "Categoria “Não analisar” desligada",
                    "texto": "Nesta análise a categoria “Não analisar” não foi usada: todos os núcleos "
                             "receberam uma das demais categorias, e as frequências são por 1.000 núcleos "
                             "detectados. Não compare com resultados que seguem o protocolo."})
    if not t["classifica"]:
        out.append({"nivel": "aviso", "chave": "sem_classe", "titulo": "Este modelo não classifica",
                    "texto": "Este modelo só localiza e conta os núcleos. Não há contagem por categoria nem "
                             "frequência de anomalias."})
    mpp_arq = e.get("mpp_arquivo")
    if mpp_arq and abs(float(mpp_arq) - float(e["mpp"])) > 1e-4:
        out.append({"nivel": "aviso", "chave": "pixel", "titulo": "Tamanho do pixel diferente do arquivo",
                    "texto": f"O tamanho do pixel informado ({fmt_mpp(e['mpp'])} µm) difere do registrado no "
                             f"arquivo ({fmt_mpp(mpp_arq)} µm). Confira o valor; ele altera a escala da análise."})
    if r["modelo"].get("avancado"):
        out.append({"nivel": "aviso", "chave": "teste", "titulo": "Modelo de teste técnico",
                    "texto": "Esta análise usou um modelo de teste técnico, que não deve ser usado em casos."})
    return out


def info_modelo(r):
    m = r["modelo"]
    meta = m.get("meta") or {}
    met = _metricas(r)
    linhas = []

    def num(v):
        return isinstance(v, (int, float)) and not (isinstance(v, float) and math.isnan(v))
    for chave, rot in (("revocacao", "Sensibilidade (revocação) na detecção"),
                       ("precisao", "Valor preditivo positivo (precisão) na detecção"),
                       ("f1_det", "F1 da detecção")):
        if num(met.get(chave)):
            linhas.append((rot, fmt_dec(met[chave], 2)))
    if num(met.get("f1_macro_analisaveis")):
        cats = [c for c in ref_classes()["nomes"] if c not in ("fundo", "NA")
                and num(met.get(f"n_gt_{c}")) and met[f"n_gt_{c}"] >= 10]
        rot = "F1 médio das categorias analisáveis com ao menos 10 exemplos"
        linhas.append((rot + (f" ({', '.join(cats)})" if cats else ""), fmt_dec(met["f1_macro_analisaveis"], 2)))
    treino = m.get("treino")
    if not treino and meta.get("config"):
        conf = (json.loads(K.CLASSES_JSON.read_text(encoding="utf-8")).get("configuracoes") or {}).get(meta["config"])
        treino = (conf or {}).get("treino")
    if m.get("classifica"):
        na_txt = ("não usada: cada núcleo recebeu uma das demais categorias" if r["parametros"].get("sem_na")
                  else "usada")
        padrao = "sem_na" if (meta.get("modo_classificacao") == "sem_na") else "com_na"
        na_txt += (" (recomendado para este modelo)"
                   if (padrao == "sem_na") == bool(r["parametros"].get("sem_na")) else
                   " (diferente do recomendado para este modelo)")
    else:
        na_txt = None
    return {"nome": m.get("nome_exibicao") or m["nome"], "tecnico": m["nome"],
            "descricao": m.get("descricao_clinica") or m.get("descricao") or "",
            "treino": ", ".join(treino[:-1]) + " e " + treino[-1] if treino and len(treino) > 1 else
                      (treino[0] if treino else None),
            "ajustado": bool(meta), "metricas": linhas, "na": na_txt, "avancado": bool(m.get("avancado"))}


def texto_regioes(r):
    """Frase da seção "Regiões analisadas" (PDF e página)."""
    c, p = r["campos"], r["parametros"]
    if not e_lamina(r):
        return "Imagem isolada: analisada por inteiro, sem exclusão automática de áreas vazias ou de aglomerados."
    lado = p.get("campo_um", 240)
    t = (f"A lâmina foi dividida em {fmt_int(c['grade'])} regiões quadradas de {lado} µm de lado. "
         f"{fmt_int(c['fundo'])} não tinham material celular")
    if p.get("excluir_placas"):
        t += (f" e {fmt_int(c['placa'])} tocavam aglomerados de células e foram excluídas por inteiro, inclusive "
              "as células soltas que continham.")
    else:
        t += (f"; a exclusão de aglomerados estava desligada ({fmt_int(c.get('placa_detectada', 0))} regiões "
              "com aglomerado foram analisadas).")
    t += (f" Das {fmt_int(c['analisaveis'])} regiões elegíveis, foram analisadas {fmt_int(c['processados'])} "
          f"({fmt_pct(c['processados'], c['analisaveis'])})" + (", espalhadas pela lâmina." if e_parcial(r) else "."))
    return t


# ------------------------------------------------------------------ HTML
esc = html.escape


def ic(nome, extra=""):
    return f'<svg class="icone{(" " + extra) if extra else ""}" aria-hidden="true"><use href="#i-{nome}"/></svg>'


def _alerta_html(a):
    classe = "alerta-erro" if a["nivel"] == "erro" else "alerta-aviso"
    return (f'<div class="alerta {classe}" data-chave="{a["chave"]}">{ic("alerta")}<div><b>{esc(a["titulo"])}.</b> '
            f'{esc(a["texto"])}</div></div>')


def _cls(cod, com_nome=True):
    nome = f' <span class="nome">{esc(nome_categoria(cod))}</span>' if com_nome else ""
    return (f'<span class="cls" style="--c:{cor_hex(cod)}"><span class="chip"></span>{esc(cod)}{nome}</span>')


def html_tabela(r):
    t = tabela_categorias(r)
    if not t["classifica"]:
        return (f'<table class="categorias"><tbody><tr class="total"><td>Total de núcleos detectados</td>'
                f'<td class="num">{fmt_int(t["total"])}</td></tr></tbody></table>'
                '<p class="nota">Este modelo só localiza e conta os núcleos; não atribui categorias.</p>')
    linhas = ['<tr class="grupo"><th colspan="4">Anomalias nucleares</th></tr>']
    for a in t["anomalias"]:
        obs = "".join(f'<div class="obs">{esc(o)}</div>' for o in a["obs"])
        freq = fmt_dec(a["por_mil"], 1) if a["por_mil"] is not None else "—"
        zero = " zero" if a["n"] == 0 else ""
        barra = (f'<div class="barrinha" style="--c:{cor_hex(a["codigo"])}"><i style="width:{a["barra"]:.1f}%"></i></div>'
                 if a["n"] else '<div class="barrinha vazia"><i></i></div>')
        linhas.append(f'<tr><td>{_cls(a["codigo"])}{obs}</td><td class="num{zero}">{fmt_int(a["n"])}</td>'
                      f'<td class="num"><b>{freq}</b></td><td class="col-barra">{barra}</td></tr>')
    linhas.append('<tr class="grupo"><th colspan="4">Demais categorias</th></tr>')
    if t["oa"]:
        linhas.append(f'<tr><td>{_cls("OA")}</td><td class="num">{fmt_int(t["oa"]["n"])}</td>'
                      '<td class="num terciario">—</td><td></td></tr>')
    if t["sem_na"]:
        linhas.append(f'<tr class="total"><td>Total de núcleos detectados <span class="nome">(base do cálculo)</span>'
                      f'</td><td class="num">{fmt_int(t["total"])}</td><td></td><td></td></tr>')
    else:
        linhas.append(f'<tr class="total"><td>Núcleos analisáveis <span class="nome">(base do cálculo)</span></td>'
                      f'<td class="num">{fmt_int(t["analisaveis"])}</td><td></td><td></td></tr>')
        if t["na"]:
            linhas.append(f'<tr><td>{_cls("NA")}</td><td class="num">{fmt_int(t["na"]["n"])}</td>'
                          '<td class="num terciario">—</td><td></td></tr>')
        linhas.append(f'<tr class="sub"><td>Total de núcleos detectados</td><td class="num">{fmt_int(t["total"])}</td>'
                      '<td></td><td></td></tr>')
    notas = [nota_frequencia(t)]
    if t["situacao"] == "indicativo":
        notas.append("Valores só indicativos: menos de " + fmt_int(limiares(r)[1]) + " núcleos na base.")
    elif t["situacao"] in ("insuficiente", "sem_base"):
        notas.append("Frequências não calculadas: menos de " + fmt_int(limiares(r)[0]) + " núcleos na base.")
    if t["sem_metricas"]:
        notas.append("O desempenho deste modelo por categoria não foi registrado.")
    explica = ("" if t["sem_na"] else
               f'<details class="explica"><summary>{ic("info")}O que é “núcleo analisável”?</summary>'
               f'<p>{esc(TEXTO_ANALISAVEL)}</p></details>')
    return (f'<table class="categorias"><thead><tr><th>Categoria</th><th class="num">Núcleos</th>'
            f'<th class="num">{t["rotulo_freq"]}</th><th class="col-barra"><span class="sr">Proporção</span></th>'
            f'</tr></thead><tbody>{"".join(linhas)}</tbody></table>'
            + "".join(f'<p class="nota">{esc(x)}</p>' for x in notas) + explica)


def html_heroi(r):
    t = tabela_categorias(r)
    c, n = r["campos"], r["nucleos"]
    if e_lamina(r):
        reg = (f'<span class="valor">{fmt_int(c["processados"])}<small>de {fmt_int(c["analisaveis"])}</small></span>'
               f'<div class="det">{"teste rápido · espalhadas pela lâmina" if e_parcial(r) else "regiões elegíveis"}</div>')
        rot_reg = "Regiões analisadas"
    else:
        reg = '<span class="valor">1</span><div class="det">imagem analisada por inteiro</div>'
        rot_reg = "Imagem"
    cartoes = [f'<div class="estat"><span class="rot">{ic("nucleo")}Núcleos detectados</span>'
               f'<span class="valor">{fmt_int(n["total"])}</span><div class="det">'
               + (f'em {plural(c["processados"], "região", "regiões")}' if e_lamina(r) else "na imagem")
               + '</div></div>']
    if t["classifica"]:
        if t["sem_na"]:
            cartoes.append(f'<div class="estat"><span class="rot">{ic("alvo")}Base das frequências</span>'
                           f'<span class="valor">{fmt_int(n["total"])}</span>'
                           f'<div class="det">todos os núcleos (sem “Não analisar”)</div></div>')
        else:
            cartoes.append(f'<div class="estat"><span class="rot">{ic("alvo")}Núcleos analisáveis</span>'
                           f'<span class="valor">{fmt_int(n["analisaveis"])}</span>'
                           f'<div class="det">total menos {fmt_int(n.get("na") or 0)} “Não analisar”</div></div>')
        cartoes.append(f'<div class="estat destaque"><span class="rot">{ic("grade")}Candidatos a anomalia</span>'
                       f'<span class="valor">{fmt_int(t["candidatos"])}</span>'
                       f'<div class="det">para conferir na galeria de revisão</div></div>')
    cartoes.append(f'<div class="estat"><span class="rot">{ic("lamina")}{rot_reg}</span>{reg}</div>')
    if not t["classifica"]:
        cartoes.append(f'<div class="estat"><span class="rot">{ic("relogio")}Duração</span>'
                       f'<span class="valor">{fmt_duracao(r["tempo"]["total_s"])}</span>'
                       f'<div class="det">{fmt_data(r["tempo"]["inicio"])}</div></div>')
    return f'<div class="heroi n{len(cartoes)}">{"".join(cartoes)}</div>'


def html_regioes(r):
    c, p = r["campos"], r["parametros"]
    if not e_lamina(r):
        return (f'<section class="cartao"><div class="cab"><h2>Imagem analisada</h2></div><div class="corpo">'
                f'<p class="suave" style="margin:0">{esc(texto_regioes(r))}</p></div></section>')
    g = max(1, c["grade"])
    itens = [f'<li><span>Lâmina dividida em quadrados de {p.get("campo_um", 240)} µm</span>'
             f'<span class="num">{fmt_int(c["grade"])}</span>'
             f'<div class="barrinha" style="--c:var(--n-400)"><i style="width:100%"></i></div></li>',
             f'<li class="fora"><span>Sem material celular</span><span class="num">− {fmt_int(c["fundo"])}</span></li>']
    if p.get("excluir_placas"):
        itens.append(f'<li class="fora"><span>Excluídas por aglomerado de células</span>'
                     f'<span class="num">− {fmt_int(c["placa"])}</span></li>')
    else:
        itens.append(f'<li class="fora"><span>Aglomerados não excluídos ({fmt_int(c.get("placa_detectada", 0))} '
                     f'regiões com aglomerado analisadas)</span><span class="num">0</span></li>')
    itens.append(f'<li><span><b>Regiões elegíveis</b></span><span class="num">{fmt_int(c["analisaveis"])}</span>'
                 f'<div class="barrinha" style="--c:var(--pri-500)"><i style="width:{100 * c["analisaveis"] / g:.1f}%">'
                 f'</i></div></li>')
    parc = " · análise parcial" if e_parcial(r) else ""
    itens.append(f'<li><span><b>Analisadas</b>{parc}</span><span class="num">{fmt_int(c["processados"])} '
                 f'<small>({fmt_pct(c["processados"], c["analisaveis"])})</small></span>'
                 f'<div class="barrinha" style="--c:var(--pri-700)"><i style="width:{100 * c["processados"] / g:.2f}%">'
                 f'</i></div></li>')
    return (f'<section class="cartao"><div class="cab"><h2>Regiões analisadas</h2></div><div class="corpo">'
            f'<ul class="funil">{"".join(itens)}</ul>'
            '<p class="nota">Região = quadrado de 240 µm. As que tocam aglomerados de células são excluídas por '
            'inteiro, porque núcleos sobrepostos não podem ser classificados com segurança.</p></div></section>')


def html_revisao(r, rv, modo, base):
    galeria = f'{base}galeria.html'
    corpo = ""
    if not rv or not rv["existe"]:
        if r.get("galeria_itens"):
            rot = "Revisar candidatos" if r["modelo"].get("classifica") else "Conferir contornos"
            corpo = ('<p class="suave">Ainda não feita. Os números acima são estimativas automáticas sem '
                     'conferência.</p>' + (f'<a class="botao secundario pequeno" href="{galeria}" target="_blank">'
                                          f'{ic("grade")}{rot}</a>'))
        else:
            corpo = '<p class="suave" style="margin:0">Não há candidatos para revisar nesta análise.</p>'
    elif not rv["concluida"]:
        quem = f" por {esc(rv['revisor'])}" if rv["revisor"] else ""
        corpo = (f'<p>Em andamento{quem}: {fmt_int(rv["n_revisados"])} de {fmt_int(rv["n_itens"])} imagens revisadas. '
                 'Para levar a revisão ao relatório, clique em “Concluir revisão” na galeria.</p>'
                 f'<a class="botao secundario pequeno" href="{galeria}" target="_blank">{ic("grade")}Continuar a revisão</a>')
    else:
        corpo = (f'<p>Revisada por <b>{esc(rv["revisor"] or "—")}</b> em {fmt_data(rv["data"])}.</p>')
        if rv["categorias"]:
            linhas = "".join(
                f'<tr><td>{_cls(k["codigo"], False)}</td><td class="num">{fmt_int(k["candidatos"])}</td>'
                f'<td class="num">{fmt_int(k["revisados"])}</td><td class="num">{fmt_int(k["confirmados"])}</td>'
                f'<td class="num">{fmt_int(k["nao_confirmados"])}</td>'
                f'<td class="num">{fmt_dec(k["por_mil"], 1) if k["por_mil"] is not None else ("—" if k["completa"] else "incompleta")}</td></tr>'
                for k in rv["categorias"])
            corpo += ('<div class="rolavel"><table class="compacta"><thead><tr><th>Categoria</th>'
                      '<th class="num">Candidatos</th><th class="num">Revisados</th><th class="num">Confirmados</th>'
                      '<th class="num">Não confirmados</th><th class="num">Por 1.000 após revisão</th></tr></thead>'
                      f'<tbody>{linhas}</tbody></table></div>')
            if rv["na"]:
                corpo += (f'<p class="nota">Amostra de “Não analisar”: {fmt_int(rv["na"]["exibidos"])} exibidos; '
                          f'{fmt_int(rv["na"]["confirmados"])} confirmados como não analisáveis; '
                          f'{fmt_int(rv["na"]["nao_confirmados"])} não confirmados.</p>')
            corpo += ('<p class="nota">A revisão confirma ou descarta os candidatos apontados pelo modelo; não '
                      'recupera anomalias que ele deixou de apontar. A base (núcleos analisáveis) continua sendo a '
                      'estimada pelo modelo.</p>')
        elif rv["sem_classe"]:
            s = rv["sem_classe"]
            corpo += (f'<p>Contornos conferidos: {fmt_int(s["revisados"])} de {fmt_int(s["exibidos"])} '
                      f'(corretos: {fmt_int(s["corretos"])}; incorretos: {fmt_int(s["incorretos"])}).</p>')
    return (f'<section class="cartao"><div class="cab"><h2>Revisão da galeria</h2></div>'
            f'<div class="corpo">{corpo}</div></section>')


def _src(base, nome, versao, embutir):
    if embutir and (Path(embutir) / nome).is_file():
        import base64
        return "data:image/jpeg;base64," + base64.b64encode((Path(embutir) / nome).read_bytes()).decode("ascii")
    return f"{base}{nome}{versao}"


def html_imagens(r, base, versao="", embutir=None):
    t = tabela_categorias(r)
    presentes = [a["codigo"] for a in t["anomalias"] if a["n"]] if t["classifica"] else ["sem classe"]
    if t["classifica"]:
        presentes = [c for c in ("OA", "NA") if any(k["codigo"] == c and k["n"] for k in r["nucleos"]["por_classe"])] \
            + presentes
    pontos = "".join(f'<span><i class="amostra-ponto" style="--c:{cor_hex(c)}"></i>'
                     f'{esc(c if c != "sem classe" else "núcleo")}</span>' for c in presentes)
    if e_lamina(r):
        leg = ('<span><i class="amostra-campo"></i>região analisada</span>'
               '<span><i class="amostra-placa"></i>aglomerado excluído</span>' + pontos)
        texto = ("Quadrados: regiões analisadas. Áreas acinzentadas: aglomerados excluídos. Pontos: núcleos, "
                 "na cor da categoria.")
    else:
        leg = pontos
        texto = "Contorno de cada núcleo na cor da categoria."
    out = (f'<section class="cartao"><div class="cab"><h2>Visão geral</h2>'
           f'<a class="botao secundario pequeno" href="{base}miniatura.jpg{versao}" target="_blank">{ic("lupa")}'
           f'Abrir em tamanho real</a></div><div class="corpo"><div class="visor">'
           f'<img src="{_src(base, "miniatura.jpg", versao, embutir)}" alt="Visão geral da {"lâmina" if e_lamina(r) else "imagem"} '
           f'com as detecções"></div><div class="legenda">{leg}</div><p class="nota">{texto}</p></div></section>')
    if (r.get("imagens") or {}).get("exemplos"):
        out += (f'<section class="cartao"><div class="cab"><h2>Regiões com mais núcleos '
                f'<span class="terciario pequeno">(conferência dos contornos)</span></h2></div><div class="corpo">'
                f'<div class="visor"><img src="{_src(base, "exemplos.jpg", versao, embutir)}" alt="Regiões com mais núcleos e os '
                f'contornos detectados"></div><p class="nota">Contorno de cada núcleo na cor da categoria, para '
                f'conferir se coincide com o núcleo.</p></div></section>')
    return out


def html_modelo(r):
    im = info_modelo(r)
    linhas = [f'<p><b>{esc(im["nome"])}</b> <span class="terciario mono">({esc(im["tecnico"])})</span></p>',
              f'<p class="suave">{esc(im["descricao"])}</p>']
    extra = []
    if im["treino"] and im["treino"] not in im["nome"] + im["descricao"]:
        extra.append(f"Treinado com as lâminas {esc(im['treino'])}.")
    if im["ajustado"]:
        extra.append("Ajustado para coloração Feulgen + Fast Green.")
    if im["na"]:
        extra.append(f"Categoria “Não analisar”: {esc(im['na'])}.")
    if extra:
        linhas.append(f'<p class="suave">{" ".join(extra)}</p>')
    if im["metricas"]:
        linhas.append('<table class="chave compacta"><tbody>' + "".join(
            f'<tr><th>{esc(k)}</th><td class="num">{v}</td></tr>' for k, v in im["metricas"]) + '</tbody></table>')
        linhas.append(f'<p class="nota">{esc(TEXTO_VALIDACAO)}</p>')
    elif im["ajustado"] or r["modelo"].get("classifica"):
        linhas.append('<p class="nota">Desempenho de validação não registrado para este modelo.</p>')
    return (f'<section class="cartao"><div class="cab"><h2>Sobre o modelo</h2></div><div class="corpo">'
            f'{"".join(linhas)}</div></section>')


def _caminho(p):
    return (f'<span class="caminho"><code title="{esc(str(p))}"><span dir="ltr">{esc(str(p))}</span></code>'
            f'<button type="button" class="botao fantasma icone-so" data-copiar="{esc(str(p))}" '
            f'aria-label="Copiar" title="Copiar">{ic("copiar")}</button></span>')


def html_detalhes(r, base, pasta=None):
    e, m, t, p = r["entrada"], r["modelo"], r["tempo"], r["parametros"]
    pares = [("Arquivo", _caminho(e["arquivo"]))]
    if pasta:
        pares.append(("Pasta dos resultados", _caminho(pasta)))
    pares += [("Tipo", esc(tipo_entrada(r))),
              ("Dimensões", f'{fmt_int(e["largura_px"])} × {fmt_int(e["altura_px"])} px'),
              ("Tamanho do pixel", esc(texto_pixel(r)))]
    if e.get("aumento_objetiva"):
        pares.append(("Aumento da objetiva (arquivo)", esc(str(e["aumento_objetiva"]))))
    if e.get("tamanho_arquivo_mb"):
        pares.append(("Tamanho do arquivo", fmt_mb(e["tamanho_arquivo_mb"])))
    if e.get("cor_fundo_rgb"):
        pares.append(("Cor do fundo estimada (RGB)", ", ".join(f"{v:.0f}" for v in e["cor_fundo_rgb"])))
    pares += [("Modelo (nome técnico)", f'<span class="mono">{esc(m["nome"])}</span> · {esc(m["familia"])}'),
              ("Arquitetura", esc(str(m.get("arquitetura", "—")))),
              ("Arquivo do modelo", _caminho(m["checkpoint"])),
              ("Resolução de entrada do modelo", f'{fmt_mpp(m["mpp_entrada"])} µm por pixel'),
              ("Placa de vídeo", esc(str(m.get("dispositivo", "—"))))]
    if "precisao_mista" in m:
        pares.append(("Precisão reduzida (fp16)", "sim" if m["precisao_mista"] else "não"))
    pares += [("Início e fim", f'{fmt_data(t["inicio"])} – {fmt_data(t["fim"])}'),
              ("Duração", f'{fmt_duracao(t["total_s"])} (análise das regiões: {fmt_duracao(t["inferencia_s"])}; '
                          f'{fmt_dec(t["por_campo_s"], 2)} s por região)'),
              ("Versão da ferramenta", esc(str(r.get("versao", "—"))))]
    for a in r.get("avisos", []):
        if "fp16" in a:
            a = ("A placa de vídeo não suportou o modo de precisão reduzida; o processamento foi refeito em "
                 "precisão completa. Nenhuma ação necessária")
        pares.append(("Observação técnica", esc(a) + "."))
    p_vis = {k: v for k, v in p.items() if k not in ("fundo", "placas", "modelo")}
    pares.append(("Parâmetros", f'<pre class="mono pequeno">{esc(json.dumps(p_vis, ensure_ascii=False, indent=1))}</pre>'))
    if m.get("meta"):
        pares.append(("meta.json do modelo",
                      f'<pre class="mono pequeno">{esc(json.dumps(m["meta"], ensure_ascii=False, indent=1))}</pre>'))
    pares.append(("Dados completos", f'<a href="{base}resumo.json" target="_blank">resumo.json</a>'))
    linhas = "".join(f"<tr><th>{esc(k)}</th><td>{v}</td></tr>" for k, v in pares)
    return (f'<details class="cartao recolhe detalhes"><summary>{ic("seta")}Detalhes técnicos</summary>'
            f'<table class="chave"><tbody>{linhas}</tbody></table></details>')


def html_contagem(ct, base=""):
    """Cartão da contagem pela especialista na página da análise (só no modo web)."""
    if not ct:
        return ""
    link = esc(ct["link"])
    if not ct.get("iniciada"):
        corpo = ('<p>O programa já localizou e contornou os núcleos. Na contagem pela especialista, você classifica '
                 'cada núcleo, com as categorias e as teclas dos lotes de rotulação, até reunir '
                 f'{fmt_int(ct["alvo"])} núcleos analisáveis. A categoria sugerida pelo modelo não é mostrada. As '
                 'respostas são salvas a cada núcleo, e a contagem pode ser interrompida e retomada.</p>'
                 f'<a class="botao primario" href="{link}">{ic("alvo")}Iniciar contagem</a>')
    elif not ct["concluida"]:
        pct = min(100.0, 100.0 * ct["analisaveis"] / ct["alvo"]) if ct["alvo"] else 0.0
        quem = f' por <b>{esc(ct["avaliadora"])}</b>' if ct["avaliadora"] else ""
        corpo = (f'<p>Em andamento{quem}: <b>{fmt_int(ct["analisaveis"])}</b> de {fmt_int(ct["alvo"])} núcleos '
                 f'analisáveis ({fmt_int(ct["total"])} objetos classificados).</p>'
                 f'<div class="barra" style="margin:var(--e-2) 0 var(--e-4)"><div style="width:{pct:.1f}%"></div></div>'
                 f'<a class="botao primario" href="{link}">{ic("alvo")}Continuar contagem</a>')
    else:
        linhas = "".join(
            f'<tr><td>{_cls(k["codigo"], True)}</td><td class="num">{fmt_int(k["n"])}</td>'
            f'<td class="num"><b>{fmt_dec(k["por_mil"], 1) if k["por_mil"] is not None else "—"}</b></td></tr>'
            for k in ct["categorias"] if k["anomalia"])
        abaixo = (f' Abaixo da meta de {fmt_int(ct["alvo"])}.' if not ct["meta_atingida"] else "")
        botoes = ""
        if ct.get("pdf"):
            botoes += (f'<a class="botao primario" href="{esc(base + ct["pdf"])}" download="{esc(ct["pdf"])}">'
                       f'{ic("pdf")}Relatório da contagem (PDF)</a>')
        botoes += (f'<a class="botao secundario" href="{esc(ct["csv"])}">{ic("planilha")}Respostas (CSV)</a>'
                   f'<a class="botao fantasma" href="{link}">Abrir contagem</a>')
        corpo = (f'<p>Contada por <b>{esc(ct["avaliadora"] or "—")}</b> em {fmt_data(ct["data_conclusao"])}: '
                 f'{fmt_int(ct["analisaveis"])} núcleos analisáveis ({fmt_int(ct["na"])} “Não analisar” e '
                 f'{fmt_int(ct["nao_nucleo"])} “Não é núcleo” fora da base, além de {fmt_int(ct.get("mesma_celula", 0))} '
                 f'núcleos de células já contadas).{abaixo}</p>'
                 '<div class="rolavel"><table class="compacta"><thead><tr><th>Categoria</th><th class="num">Núcleos</th>'
                 f'<th class="num">Por 1.000 analisáveis</th></tr></thead><tbody>{linhas}</tbody></table></div>'
                 '<p class="nota">Categorias atribuídas pela especialista; o programa só localizou os núcleos.</p>'
                 f'<div class="acoes" style="margin-top:var(--e-3)">{botoes}</div>')
    return (f'<section class="cartao"><div class="cab"><h2>Contagem pela especialista</h2></div>'
            f'<div class="corpo">{corpo}</div></section>')


def html_resultado(r, rv=None, *, modo="web", base="", pasta=None, versao="", embutir=None, pdf=None,
                   contagem=None):
    """Resultado completo. modo "web" (página da análise) ou "arquivo" (resumo.html)."""
    t = tabela_categorias(r)
    im = info_modelo(r)
    pdf = pdf or pdf_atual(pasta or embutir, r)
    n_gal = r.get("galeria_itens", 0)
    if n_gal:
        if t["classifica"] and rv is not None:
            n_cand = sum(k["exibidos"] for k in rv["categorias"])
            n_ctrl = (rv["na"] or {}).get("exibidos", 0)
            cont = fmt_int(n_cand) + (f" (+{fmt_int(n_ctrl)} de controle)" if n_ctrl else "")
        else:
            cont = fmt_int(n_gal)
        bt_gal = (f'<a class="botao primario" href="{base}galeria.html" target="_blank">{ic("grade")}'
                  f'{"Revisar candidatos" if t["classifica"] else "Conferir contornos"} '
                  f'<span class="contagem">· {cont}</span></a>')
    else:
        bt_gal = ""
    if modo == "web":
        exp = [f'<a href="{base}nucleos_excel.csv" download>{ic("planilha")}Planilha para Excel<small>CSV</small></a>',
               f'<a href="{base}nucleos.csv" download>{ic("planilha")}Planilha por núcleo (R, Python)<small>CSV</small></a>',
               f'<a href="{base}contornos.geojson" download>{ic("nucleo")}Contornos para o QuPath<small>GeoJSON</small></a>']
        if e_lamina(r):
            exp.append(f'<a href="{base}campos.geojson" download>{ic("grade")}Regiões analisadas para o QuPath'
                       f'<small>GeoJSON</small></a>')
        exp.append(f'<a href="{base}resumo.html" target="_blank">{ic("relatorio")}Relatório completo (página)'
                   f'<small>HTML</small></a>')
        acoes = (bt_gal + f'<a class="botao secundario" href="{base}{pdf}" download="{pdf}">{ic("pdf")}'
                 f'Baixar relatório (PDF)</a>'
                 f'<button type="button" class="botao secundario" data-acao="abrir-pasta">{ic("pasta")}'
                 f'Abrir pasta dos resultados</button>'
                 f'<details class="menu"><summary class="botao secundario">{ic("download")}Arquivos{ic("baixo")}'
                 f'</summary><div>{"".join(exp)}</div></details>')
    else:
        acoes = (bt_gal + f'<a class="botao secundario" href="{pdf}">{ic("pdf")}Relatório (PDF)</a>'
                 f'<button type="button" class="botao secundario" onclick="window.print()">{ic("imprimir")}'
                 f'Imprimir</button>')
    metas = ['<span class="selo concluida">' + ic("check") + 'concluída</span>']
    if e_parcial(r):
        metas.append('<span class="selo parcial">' + ic("alerta") + 'teste parcial</span>')
    metas += [f'<span>{ic("lamina" if e_lamina(r) else "imagem")}{esc(nome_arquivo(r))} · {esc(tipo_entrada(r))}</span>',
              f'<span>{ic("cpu")}{esc(im["nome"])}</span>',
              f'<span>{ic("relogio")}{fmt_data(r["tempo"]["inicio"])} · {fmt_duracao(r["tempo"]["total_s"])}</span>']
    cab = (f'<div class="cabeca-pagina"><div class="titulos"><div class="sobretitulo">Resultado da análise</div>'
           f'<h1>{esc(titulo_analise(r))}</h1><div class="metas">{"".join(metas)}</div></div>'
           f'<div class="acoes">{acoes}</div></div>')
    nota = f'<div class="nota-modelo">{ic("escudo")}<span>{esc(r.get("aviso") or AVISO)}</span></div>'
    alerts = "".join(_alerta_html(a) for a in alertas(r))
    alerts = f'<div class="pilha-alertas">{alerts}</div>' if alerts else ""
    tabela = (f'<section class="cartao"><div class="cab"><h2>{"Contagem por categoria" if t["classifica"] else "Contagem de núcleos"}</h2></div>'
              f'<div class="corpo">{html_tabela(r)}</div></section>')
    rev_html = html_revisao(r, rv, modo, base)
    if t["classifica"] and rv and rv["concluida"] and rv["categorias"]:
        # revisão concluída: a tabela por categoria precisa da largura toda
        meio = (f'<div class="grade g-7-5">{tabela}<div class="pilha">{html_regioes(r)}</div></div>'
                f'<div class="pilha topo">{rev_html}</div>')
    elif t["classifica"]:
        meio = f'<div class="grade g-7-5">{tabela}<div class="pilha">{html_regioes(r) + rev_html}</div></div>'
    else:                                 # sem categorias: o total já está no destaque
        meio = f'<div class="grade g-1-1">{html_regioes(r)}{rev_html}</div>'
    ct_html = html_contagem(contagem, base) if modo == "web" else ""
    if ct_html:
        meio = f'<div class="pilha topo" style="margin-bottom:var(--e-6)">{ct_html}</div>' + meio
    corpo = (cab + nota + alerts + html_heroi(r) + meio
             + f'<div class="pilha topo">{html_imagens(r, base, versao, embutir)}{html_modelo(r)}</div>'
             + html_detalhes(r, base, pasta))
    if modo == "arquivo":
        arqs = [("nucleos_excel.csv", "Planilha para Excel (CSV)"), ("nucleos.csv", "Planilha por núcleo (CSV)"),
                ("contornos.geojson", "Contornos para o QuPath")]
        if e_lamina(r):
            arqs.append(("campos.geojson", "Regiões analisadas para o QuPath"))
        corpo += ('<div class="fichas-arquivos">' + "".join(
            f'<a class="ficha" href="{a}">{esc(t_)}</a>' for a, t_ in arqs) + '</div>')
    return f'<div class="resultado" data-classifica="{int(t["classifica"])}">{corpo}</div>'


def sprite():
    return ICONES.read_text(encoding="utf-8")


def estilo():
    return ESTILO.read_text(encoding="utf-8")


def pagina_resumo(r, rv=None, pasta=None):
    """resumo.html autocontido (estilo e ícones embutidos), pronto para imprimir."""
    return f"""<!doctype html>
<html lang="pt-BR"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>{esc(titulo_analise(r))} · Resultado da análise</title><link rel="icon" href="data:,">
<style>{estilo()}</style></head>
<body class="pagina-resumo">
{sprite()}
<header class="appbar"><div class="dentro">
  <span class="marca"><svg aria-hidden="true"><use href="#i-logo"/></svg>
    <div><b>Citologia oral</b><span>Contagem e classificação de núcleos</span></div></span>
  <span class="appbar-info">Gerado em {fmt_data(datetime.now())} · versão {esc(__version__)}</span>
</div></header>
<main>{html_resultado(r, rv, modo="arquivo", base="", embutir=pasta)}</main>
<script>
document.querySelectorAll('[data-copiar]').forEach(b => b.addEventListener('click', () => {{
  try {{ navigator.clipboard.writeText(b.dataset.copiar); }} catch (e) {{}}
}}));
</script>
</body></html>"""
