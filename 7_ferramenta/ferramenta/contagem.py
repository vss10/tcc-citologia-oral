"""Contagem pela especialista: o modelo localiza e contorna os núcleos; a especialista classifica
um a um, com as categorias e as teclas dos lotes de rotulação, até reunir o número de núcleos
analisáveis do protocolo (contagem.alvo no config.yaml).

Arquivos na pasta da análise:
    contagem.json                       estado: respostas, regiões descartadas, histórico ("Voltar")
    contagem_respostas.csv              todas as respostas, com a posição e a classe do modelo
    contagem_especialista_<amostra>.pdf relatório da contagem (ao concluir)

Ordem: as regiões analisadas com ao menos um núcleo são sorteadas (a semente fica gravada) e,
dentro de cada região, os núcleos vêm de cima para baixo e da esquerda para a direita. Assim a
amostra se espalha pela lâmina toda, a especialista vê a vizinhança como no microscópio, e cada
região concluída fica com todos os núcleos classificados (pode virar campo de treino).

A classe prevista pelo modelo não aparece na tela, para não induzir a resposta; ela vai só para o
CSV, para comparação posterior.
"""

import csv
import json
import os
import random
import statistics
import threading
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

from . import apresentacao as A
from .mensagens import ErroFerramenta

ARQUIVO = "contagem.json"
CSV = "contagem_respostas.csv"
PREFIXO_PDF = "contagem_especialista_"

# Mesmas categorias, critérios e teclas dos lotes de rotulação (4_rotulacao/05c_lotes_bmcyt.py),
# que as avaliadoras já conhecem; "Não é núcleo" é nova (tecla 0): o modelo, ao contrário da
# anotação corrigida, propõe também objetos que não são núcleo.
CATEGORIAS = [
    {"cod": "MN", "nome": "Micronúcleo", "tecla": "1",
     "crit": "Corpo arredondado ou oval, com a mesma textura e intensidade de coloração do núcleo principal, "
             "medindo entre um terço e um dezesseis avos do seu diâmetro, sem conexão com ele e com limite "
             "claramente distinguível."},
    {"cod": "BR", "nome": "Broto nuclear", "tecla": "2",
     "crit": "Corpo de material nuclear conectado ao núcleo principal por uma ponte nucleoplasmática estreita "
             "ou larga, com intensidade de coloração semelhante à do núcleo."},
    {"cod": "PN", "nome": "Picnose", "tecla": "3",
     "crit": "Núcleo pequeno e retraído, com diâmetro entre um terço e dois terços do observado em células "
             "diferenciadas viáveis, corado de forma uniforme e intensa."},
    {"cod": "CR", "nome": "Cariorrexe", "tecla": "4",
     "crit": "Núcleo com cromatina densamente agregada, apresentando padrão pontilhado indicativo de "
             "desintegração nuclear, podendo exibir fragmentação extensa."},
    {"cod": "BN", "nome": "Binucleada", "tecla": "5",
     "crit": "Célula contendo dois núcleos de tamanho, morfologia, textura e intensidade de coloração "
             "semelhantes, separados ou em contato. A célula conta uma vez: se os dois núcleos aparecem "
             "separados, marque BN no primeiro e “Mesma célula” (tecla M) no outro."},
    {"cod": "OA", "nome": "Outras / normal", "tecla": "6",
     "crit": "Célula normal (núcleo único, íntegro, uniformemente corado) ou com alteração que não se enquadra "
             "nas categorias acima. Para descrever qual alteração, use “Outras com descrição”."},
    {"cod": "NA", "nome": "Não analisar", "tecla": "7",
     "crit": "Pular: núcleo cortado na borda, desfocado, sobreposto ou imagem inadequada."},
    {"cod": "CL", "nome": "Cariólise", "tecla": "8",
     "crit": "Núcleo depletado de DNA, visto como uma imagem “fantasma” pálida, sem cromatina corada "
             "(Feulgen-negativo); o contorno nuclear pode ser apenas sugerido."},
    {"cod": "NAO", "nome": "Não é núcleo", "tecla": "0",
     "crit": "Detrito, bactéria, grânulo de queratohialina, cristal, artefato ou qualquer objeto que não seja "
             "material nuclear."},
    # O ensaio conta células: o segundo núcleo de uma binucleada já contada (ou um micronúcleo que o
    # modelo delimitou à parte do núcleo principal) sai da base, e a célula conta uma vez só.
    {"cod": "MC", "nome": "Mesma célula", "tecla": "M",
     "crit": "Núcleo de uma célula já contada: o segundo núcleo de uma célula binucleada já marcada BN, ou um "
             "micronúcleo delimitado à parte do núcleo principal, já marcado MN. Fica fora da base, para que "
             "a célula conte uma vez só."},
]
TECLA_DESCRICAO = "9"                      # "Outras com descrição": OA com texto livre
CODIGOS = {c["cod"] for c in CATEGORIAS}
FORA_DA_BASE = ("NA", "NAO", "MC")         # não entram nos núcleos analisáveis
PAUSA_MS = 60_000                          # no tempo de trabalho, um item conta no máximo 1 min

_travas, _trava_global = {}, threading.Lock()


def trava(pasta):
    with _trava_global:
        return _travas.setdefault(str(Path(pasta).resolve()), threading.Lock())


def agora():
    return datetime.now().isoformat(timespec="seconds")


def _gravar_atomico(caminho, dados):
    tmp = Path(str(caminho) + ".tmp")
    tmp.write_text(json.dumps(dados, ensure_ascii=False, indent=1), encoding="utf-8")
    os.replace(tmp, caminho)


# ------------------------------------------------------------------ núcleos da análise
_cache = {}


class Nucleos:
    """nucleos.csv + contornos.geojson de uma análise, com índice por região e espacial."""

    def __init__(self, pasta):
        pasta = Path(pasta)
        self.resumo = json.loads((pasta / "resumo.json").read_text(encoding="utf-8"))
        self.mpp = float(self.resumo["entrada"]["mpp"])
        self.dados = {}
        with open(pasta / "nucleos.csv", encoding="utf-8-sig", newline="") as f:
            for r in csv.DictReader(f):
                self.dados[r["id"]] = r
        geo = json.loads((pasta / "contornos.geojson").read_text(encoding="utf-8"))
        self.contorno = {}
        for ft in geo.get("features", []):
            nome = (ft.get("properties") or {}).get("name")
            if nome in self.dados:
                self.contorno[nome] = np.asarray(ft["geometry"]["coordinates"][0], np.float64)
        self.xy = {k: (float(r["x_px"]), float(r["y_px"])) for k, r in self.dados.items()}
        self.por_regiao = {}
        for k, r in self.dados.items():
            self.por_regiao.setdefault(f'{r["campo_linha"]}_{r["campo_coluna"]}', []).append(k)
        for ids in self.por_regiao.values():          # de cima para baixo, da esquerda para a direita
            ids.sort(key=lambda k: (self.xy[k][1], self.xy[k][0]))
        self.cel = max(1.0, 100.0 / self.mpp)          # índice espacial em células de 100 µm
        self.grade = {}
        for k, (x, y) in self.xy.items():
            self.grade.setdefault((int(x // self.cel), int(y // self.cel)), []).append(k)

    def regiao(self, nid):
        r = self.dados[nid]
        return f'{r["campo_linha"]}_{r["campo_coluna"]}'

    def vizinhos(self, x0, y0, lado):
        """Núcleos cujo centroide cai na janela (com folga de 15 µm)."""
        folga = 15.0 / self.mpp
        a, b = int((x0 - folga) // self.cel), int((x0 + lado + folga) // self.cel)
        c, d = int((y0 - folga) // self.cel), int((y0 + lado + folga) // self.cel)
        out = []
        for i in range(a, b + 1):
            for j in range(c, d + 1):
                for k in self.grade.get((i, j), ()):
                    x, y = self.xy[k]
                    if x0 - folga <= x <= x0 + lado + folga and y0 - folga <= y <= y0 + lado + folga:
                        out.append(k)
        return out


def nucleos(pasta):
    pasta = Path(pasta)
    chave = str(pasta.resolve())
    marca = tuple((pasta / n).stat().st_mtime for n in ("nucleos.csv", "contornos.geojson", "resumo.json"))
    with _trava_global:
        item = _cache.get(chave)
    if not item or item[0] != marca:
        item = (marca, Nucleos(pasta))
        with _trava_global:
            _cache[chave] = item
    return item[1]


def disponivel(pasta):
    pasta = Path(pasta)
    return all((pasta / n).is_file() for n in ("resumo.json", "nucleos.csv", "contornos.geojson"))


# ------------------------------------------------------------------ estado
def carregar(pasta):
    p = Path(pasta) / ARQUIVO
    if not p.is_file():
        return None
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except ValueError:
        return None


def iniciar(pasta, cfg, avaliadora=""):
    """Cria contagem.json (sorteio das regiões) se ainda não existe. Devolve o estado."""
    st = carregar(pasta)
    if st:
        if avaliadora and avaliadora != st.get("avaliadora"):
            st["avaliadora"] = avaliadora[:80]
            _gravar_atomico(Path(pasta) / ARQUIVO, st)
        return st
    nu = nucleos(pasta)
    semente = random.SystemRandom().randrange(1, 2 ** 31)
    regioes = sorted(nu.por_regiao, key=lambda s: tuple(int(v) for v in s.split("_")))
    random.Random(semente).shuffle(regioes)
    c = cfg.get("contagem") or {}
    st = {"versao": 1, "avaliadora": (avaliadora or "")[:80], "alvo": int(c.get("alvo", 2000)),
          "semente": semente, "ordem_regioes": regioes, "respostas": {}, "descartadas": [],
          "historico": [], "inicio": agora(), "atualizado": agora(), "concluida": False,
          "data_conclusao": None}
    _gravar_atomico(Path(pasta) / ARQUIVO, st)
    return st


def _fila(nu, st, a_partir=0):
    """(posição da região, id) em ordem, pulando regiões descartadas."""
    desc = set(st["descartadas"])
    for i, reg in enumerate(st["ordem_regioes"][a_partir:], a_partir):
        if reg in desc:
            continue
        for k in nu.por_regiao.get(reg, ()):
            yield i, reg, k


def _contar(st):
    n = {}
    for r in st["respostas"].values():
        n[r["cod"]] = n.get(r["cod"], 0) + 1
    analisaveis = sum(v for k, v in n.items() if k not in FORA_DA_BASE)
    return n, analisaveis


def atual(nu, st):
    """Próximo núcleo a classificar (ou None) e o seguinte (para pré-carregar a imagem)."""
    _, analisaveis = _contar(st)
    if analisaveis >= st["alvo"]:
        return None, None
    resp = st["respostas"]
    achado = None
    for i, reg, k in _fila(nu, st):
        if k in resp:
            continue
        if achado is None:
            achado = (i, reg, k)
            continue
        return achado, k
    return achado, None


def responder(pasta, nid, cod, obs="", ms=None):
    nu, st = nucleos(pasta), carregar(pasta)
    if not st:
        raise ErroFerramenta("A contagem ainda não foi iniciada.")
    if st.get("concluida"):
        raise ErroFerramenta("Esta contagem já foi concluída. Reabra-a para continuar.", "Contagem concluída")
    if cod not in CODIGOS:
        raise ErroFerramenta("Categoria inválida.")
    cur, _ = atual(nu, st)
    if not cur or cur[2] != nid:
        raise ErroFerramenta("A contagem mudou em outra aba ou janela. A página foi atualizada.",
                             "Contagem atualizada")
    try:
        ms = max(0, int(ms)) if ms is not None else None
    except (TypeError, ValueError):
        ms = None
    st["respostas"][nid] = {"cod": cod, "obs": (obs or "").strip()[:300], "ms": ms, "data": agora()}
    st["historico"].append({"tipo": "resposta", "id": nid})
    st["atualizado"] = agora()
    _gravar_atomico(Path(pasta) / ARQUIVO, st)
    return st


def voltar(pasta):
    st = carregar(pasta)
    if not st or not st["historico"] or st.get("concluida"):
        return st
    ev = st["historico"].pop()
    if ev["tipo"] == "resposta":
        st["respostas"].pop(ev["id"], None)
    elif ev["tipo"] == "descarte":
        st["descartadas"] = [r for r in st["descartadas"] if r != ev["regiao"]]
        st["respostas"].update(ev.get("respostas") or {})
    st["atualizado"] = agora()
    _gravar_atomico(Path(pasta) / ARQUIVO, st)
    return st


def descartar_regiao(pasta, regiao):
    """Tira da contagem a região inteira (detrito, grumo, foco ruim), com as respostas já dadas nela."""
    nu, st = nucleos(pasta), carregar(pasta)
    if not st or st.get("concluida"):
        raise ErroFerramenta("A contagem não está em andamento.")
    cur, _ = atual(nu, st)
    if not cur or cur[1] != regiao:
        raise ErroFerramenta("A contagem mudou em outra aba ou janela. A página foi atualizada.",
                             "Contagem atualizada")
    removidas = {k: st["respostas"].pop(k) for k in nu.por_regiao.get(regiao, ()) if k in st["respostas"]}
    st["descartadas"].append(regiao)
    st["historico"].append({"tipo": "descarte", "regiao": regiao, "respostas": removidas})
    st["atualizado"] = agora()
    _gravar_atomico(Path(pasta) / ARQUIVO, st)
    return st


def reabrir(pasta):
    st = carregar(pasta)
    if st and st.get("concluida"):
        st.update(concluida=False, data_conclusao=None, atualizado=agora())
        _gravar_atomico(Path(pasta) / ARQUIVO, st)
    return st


# ------------------------------------------------------------------ números
def resumir(pasta, st=None):
    """Números da contagem para a página, o PDF e o resultado da análise."""
    st = st or carregar(pasta)
    if not st:
        return None
    nu = nucleos(pasta)
    r = nu.resumo
    minimo, indicativo = A.limiares(r)
    n, analisaveis = _contar(st)
    total = sum(n.values())
    alvo = st["alvo"]
    calc = analisaveis >= minimo
    cats = []
    for c in CATEGORIAS:
        k = c["cod"]
        anomalia = k in A.ref_classes()["anomalias"]
        cats.append({"codigo": k, "nome": A.nome_categoria(k) if k in A.CORES else c["nome"],
                     "n": n.get(k, 0), "anomalia": anomalia, "na_base": k not in FORA_DA_BASE,
                     "por_mil": round(1000 * n.get(k, 0) / analisaveis, 2)
                     if (anomalia and calc and analisaveis) else None})
    ordem = A.ordem_anomalias() + ["OA", "NA", "NAO", "MC"]
    cats.sort(key=lambda d: ordem.index(d["codigo"]) if d["codigo"] in ordem else 99)
    ms = [v["ms"] for v in st["respostas"].values() if v.get("ms") is not None]
    resp_reg = {}
    for k in st["respostas"]:
        resp_reg.setdefault(nu.regiao(k), []).append(k)
    completas = [reg for reg, ks in resp_reg.items() if len(ks) == len(nu.por_regiao.get(reg, ()))]
    cur, _ = atual(nu, st)
    esgotou = cur is None and analisaveis < alvo
    return {"avaliadora": st.get("avaliadora") or "", "alvo": alvo, "total": total, "analisaveis": analisaveis,
            "na": n.get("NA", 0), "nao_nucleo": n.get("NAO", 0), "mesma_celula": n.get("MC", 0), "categorias": cats,
            "meta_atingida": analisaveis >= alvo, "esgotou": esgotou,
            "frequencias": ("calculadas" if analisaveis >= indicativo else "indicativas" if calc else "nao"),
            "minimo": minimo, "indicativo": indicativo,
            "regioes_usadas": len(resp_reg), "regioes_completas": len(completas),
            "regioes_descartadas": len(st["descartadas"]), "regioes_total": len(st["ordem_regioes"]),
            "nucleos_detectados": len(nu.dados),
            "tempo_trabalho_s": round(sum(min(v, PAUSA_MS) for v in ms) / 1000, 1),
            "mediana_s": round(statistics.median(ms) / 1000, 2) if ms else None,
            "inicio": st.get("inicio"), "atualizado": st.get("atualizado"),
            "concluida": bool(st.get("concluida")), "data_conclusao": st.get("data_conclusao"),
            "semente": st.get("semente"), "iniciada": True}


# ------------------------------------------------------------------ imagens
_fontes = {}


def _fonte(nu):
    from . import entrada as E
    arq = nu.resumo["entrada"]["arquivo"]
    with _trava_global:
        f = _fontes.get(arq)
    if f is None:
        f = (E.abrir(arq, mpp=nu.mpp), threading.Lock())
        with _trava_global:
            _fontes[arq] = f
    return f


def janela(cfg, contexto):
    c = cfg.get("contagem") or {}
    return float(c.get("contexto_um" if contexto else "janela_um", 260 if contexto else 80)), int(c.get("lado_px", 440))


def recorte(pasta, cfg, nid, contexto=False):
    """JPEG da janela em volta do núcleo, sem nada desenhado (o contorno vai por cima, em SVG)."""
    nu = nucleos(pasta)
    if nid not in nu.xy:
        raise KeyError(nid)
    um, lado = janela(cfg, contexto)
    jan = max(8, round(um / nu.mpp))
    x, y = nu.xy[nid]
    x0, y0 = int(round(x)) - jan // 2, int(round(y)) - jan // 2
    fonte, tv = _fonte(nu)
    with tv:
        rgb = fonte.ler(x0, y0, jan, jan)
    interp = cv2.INTER_AREA if jan >= lado else cv2.INTER_CUBIC
    rgb = cv2.resize(rgb, (lado, lado), interpolation=interp)
    ok, buf = cv2.imencode(".jpg", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 88])
    return buf.tobytes()


def poligonos(pasta, cfg, nid, st, contexto=False):
    """Contornos dos núcleos na janela, em coordenadas da imagem exibida (lado x lado)."""
    nu = nucleos(pasta)
    um, lado = janela(cfg, contexto)
    jan = max(8, round(um / nu.mpp))
    x, y = nu.xy[nid]
    x0, y0 = int(round(x)) - jan // 2, int(round(y)) - jan // 2
    esc = lado / jan
    ids = nu.vizinhos(x0, y0, jan) if contexto else [nid]
    if nid not in ids:
        ids.append(nid)
    out = []
    for k in ids:
        c = nu.contorno.get(k)
        if c is None:
            continue
        pts = np.round((c - (x0, y0)) * esc, 1).tolist()
        resp = st["respostas"].get(k) if st else None
        out.append({"id": k, "alvo": k == nid, "cod": resp["cod"] if resp else None, "pts": pts})
    return out


def item(pasta, cfg, st):
    """O que a página precisa para mostrar o núcleo atual."""
    nu = nucleos(pasta)
    cur, seguinte = atual(nu, st)
    if not cur:
        return None
    i, reg, nid = cur
    ids = nu.por_regiao[reg]
    feitos_reg = sum(1 for k in ids if k in st["respostas"])
    l, c = reg.split("_")
    desc = set(st["descartadas"])
    return {"id": nid, "regiao": reg, "regiao_linha": int(l), "regiao_coluna": int(c),
            "regiao_ordem": 1 + sum(1 for r in st["ordem_regioes"][:i] if r not in desc),
            "na_regiao": len(ids), "pos_na_regiao": feitos_reg + 1, "seguinte": seguinte,
            "x_um": round(nu.xy[nid][0] * nu.mpp, 1), "y_um": round(nu.xy[nid][1] * nu.mpp, 1),
            "poligonos": poligonos(pasta, cfg, nid, st), "poligonos_ctx": poligonos(pasta, cfg, nid, st, True)}


# ------------------------------------------------------------------ CSV e conclusão
COLUNAS_CSV = ["ordem", "id", "regiao_linha", "regiao_coluna", "regiao_completa", "x_px", "y_px", "x_um", "y_um",
               "area_um2", "classe_especialista", "categoria", "observacao", "ms", "data", "avaliadora",
               "classe_modelo", "pontuacao_modelo"]


def gravar_csv(pasta, st=None):
    """Respostas na ordem em que foram dadas. classe_modelo é só para comparação posterior."""
    st = st or carregar(pasta)
    nu = nucleos(pasta)
    nomes = {c["cod"]: c["nome"] for c in CATEGORIAS}
    ordem = [ev["id"] for ev in st["historico"] if ev["tipo"] == "resposta" and ev["id"] in st["respostas"]]
    vistos = set(ordem)
    ordem += [k for k in st["respostas"] if k not in vistos]
    por_reg = {}
    for k in st["respostas"]:
        por_reg[nu.regiao(k)] = por_reg.get(nu.regiao(k), 0) + 1
    destino = Path(pasta) / CSV
    with open(destino, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(COLUNAS_CSV)
        for i, k in enumerate(ordem, 1):
            d, r = nu.dados[k], st["respostas"][k]
            reg = nu.regiao(k)
            w.writerow([i, k, d["campo_linha"], d["campo_coluna"],
                        int(por_reg[reg] == len(nu.por_regiao.get(reg, ()))), d["x_px"], d["y_px"], d["x_um"],
                        d["y_um"], d["area_um2"], r["cod"], nomes.get(r["cod"], r["cod"]), r.get("obs", ""),
                        "" if r.get("ms") is None else r["ms"], r.get("data", ""), st.get("avaliadora", ""),
                        d.get("classe", ""), d.get("prob", "")])
    return destino


def nome_pdf(pasta, st):
    r = nucleos(pasta).resumo
    import re
    base = A.codigo_amostra(r) or Path(A.nome_arquivo(r)).stem
    base = re.sub(r"[^\w\-]+", "_", base).strip("_")[:40] or "analise"
    d = datetime.fromisoformat(st.get("data_conclusao") or agora())
    return f"{PREFIXO_PDF}{base}_{d:%Y%m%d-%H%M}.pdf"


def pdf_atual(pasta):
    pdfs = [p for p in Path(pasta).glob(f"{PREFIXO_PDF}*.pdf") if not p.name.endswith(".tmp.pdf")]
    return max(pdfs, key=lambda p: p.stat().st_mtime).name if pdfs else None


def concluir(pasta, avaliadora=""):
    st = carregar(pasta)
    if not st:
        raise ErroFerramenta("A contagem ainda não foi iniciada.")
    avaliadora = (avaliadora or st.get("avaliadora") or "").strip()[:80]
    if not avaliadora:
        raise ErroFerramenta("Informe seu nome antes de concluir a contagem.", "Falta o nome")
    if not _contar(st)[1]:
        raise ErroFerramenta("Nenhum núcleo analisável foi classificado ainda.", "Contagem vazia")
    antes = dict(st)
    st.update(avaliadora=avaliadora, concluida=True, data_conclusao=agora(), atualizado=agora())
    _gravar_atomico(Path(pasta) / ARQUIVO, st)
    try:
        gravar_csv(pasta, st)
        from . import relatorio
        pdf = relatorio.gerar_contagem(pasta)
    except Exception:
        _gravar_atomico(Path(pasta) / ARQUIVO, antes)
        raise
    return st, pdf
