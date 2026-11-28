"""Fluxo da ferramenta, comum à CLI e à interface web.

    entrada -> campos (grade, fundo, placas) -> modelo em cada campo -> medidas e classe
            -> resumo, tabela por núcleo, contornos (QuPath), galeria de revisão
"""

import heapq
import json
import math
import time
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

from . import __version__
from . import apresentacao as A
from . import campos as C
from . import config as K
from . import entrada as E
from . import modelos as M
from . import saidas as S

AVISO = A.AVISO

# etapas, na ordem; a página agrupa-as em quatro passos
ETAPA_ABRIR = "Abrindo o arquivo"
ETAPA_TRIAGEM = "Localizando as áreas com células"
ETAPA_MODELO = "Preparando o modelo"
ETAPA_ANALISE = "Analisando as regiões"
ETAPA_GRAVAR = "Salvando os resultados"
ETAPA_GALERIA = "Montando a galeria de revisão"
ETAPA_RELATORIO = "Gerando o relatório (PDF)"


def medir(rgb, contorno):
    """Área (px), circularidade, DO média do vermelho e centroide (x, y) do núcleo,
    pela máscara do contorno (mesmas definições de masklib.nucleus_morphometry)."""
    pts = np.round(contorno).astype(np.int32)
    H, W = rgb.shape[:2]
    x0, y0 = np.maximum(pts.min(axis=0), 0)
    x1, y1 = np.minimum(pts.max(axis=0) + 1, [W, H])
    if x1 - x0 < 2 or y1 - y0 < 2:
        return None
    m = np.zeros((y1 - y0, x1 - x0), np.uint8)
    cv2.fillPoly(m, [pts - [x0, y0]], 1)
    area = int(m.sum())
    if area < 4:
        return None
    cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    per = cv2.arcLength(max(cnts, key=cv2.contourArea), True)
    mom = cv2.moments(m, binaryImage=True)
    od = M.od_vermelho(rgb[y0:y1, x0:x1])[m.astype(bool)]
    return dict(area_px=area,
                circularidade=min(1.0, 4 * math.pi * area / per ** 2) if per > 0 else 0.0,
                od_media=float(od.mean()),
                cx=x0 + mom["m10"] / mom["m00"], cy=y0 + mom["m01"] / mom["m00"])


def atribuir_classe(probs, classes, sem_na):
    """Classe mais provável, excluídos o fundo (0) e, com `sem_na`, a NA."""
    fora = {0} | ({k for k, v in classes.items() if v["codigo"] == "NA"} if sem_na else set())
    validas = [k for k in sorted(classes) if k not in fora and k < len(probs)]
    k = max(validas, key=lambda c: probs[c])
    return k, float(probs[k])


def _amostrar(lista, n):
    if n and len(lista) > n:
        idx = np.unique(np.linspace(0, len(lista) - 1, n).round().astype(int))
        return [lista[i] for i in idx]
    return lista


def executar(entrada, nome_modelo, saida, *, mpp=None, max_campos=None, excluir_placas=None,
             sem_na=None, cfg=None, progresso=None, cancelado=None, log=print,
             codigo=None, nome_entrada=None, calibracao=None, gerar_pdf=True):
    """Processa uma lâmina ou imagem e grava os resultados em `saida`. Devolve o resumo.

    sem_na: True atribui a cada núcleo a classe mais provável fora fundo e NA; None usa
    o padrão do modelo (meta.json, "modo_classificacao"; sem a chave, com NA).
    codigo: código da amostra (opcional; nunca o nome do paciente).
    nome_entrada: nome original do arquivo (quando a entrada é uma cópia, como no envio pela página).
    calibracao: nome do microscópio/scanner escolhido para o tamanho do pixel, se houver.
    """
    t_inicio = time.time()
    cfg = cfg or K.carregar_config()
    progresso = progresso or (lambda etapa, feitos=0, total=0: None)
    cancelado = cancelado or (lambda: False)
    saida = Path(saida)
    saida.mkdir(parents=True, exist_ok=True)
    if excluir_placas is None:
        excluir_placas = bool(cfg["placas"]["excluir"])
    catalogo = K.listar_modelos(cfg)
    ref_classes = K.carregar_classes()
    if nome_modelo not in catalogo:
        raise ValueError(f"modelo desconhecido: {nome_modelo}. Disponíveis: {', '.join(catalogo)}")
    origem_sem_na = "usuário" if sem_na is not None else "padrão do modelo (meta.json)"
    if sem_na is None:
        sem_na = bool(catalogo[nome_modelo].get("sem_na_padrao"))

    progresso(ETAPA_ABRIR)
    fonte = E.abrir(entrada, mpp)
    mpp = fonte.mpp
    log(f"entrada: {fonte.metadados['arquivo']} ({fonte.metadados['tipo']}, "
        f"{fonte.largura} x {fonte.altura} px, {mpp} µm/px, {fonte.origem_mpp})")

    # ---- campos ----
    triagem, grade, mini, fator_mini = None, None, None, None
    if fonte.e_lamina:
        progresso(ETAPA_TRIAGEM)
        g = cfg["grade"]
        grade = C.Grade(fonte.largura, fonte.altura, mpp, g["campo_um"], g["margem_um"])
        fator_mini = cfg["fundo"]["um_por_pixel_miniatura"] / mpp
        mini = fonte.miniatura(fator_mini)
        triagem = C.triar(mini, fator_mini, mpp, grade, cfg["fundo"], cfg["placas"], excluir_placas)
        lista = [tuple(lc) for lc in np.argwhere(triagem["manter"])]
        n_analisaveis = len(lista)
        lista = _amostrar(lista, max_campos)
        log(f"grade {grade.linhas} x {grade.colunas} = {grade.linhas * grade.colunas} campos de "
            f"{g['campo_um']} µm; fundo {int((~triagem['com_material']).sum())}, "
            f"placa {int(triagem['placa'].sum())}, analisáveis {n_analisaveis}, "
            f"processados {len(lista)}; cor do fundo {triagem['fundo_rgb']}")
    else:
        lista = [None]

    # ---- modelo ----
    progresso(ETAPA_MODELO)
    modelo = M.carregar(nome_modelo, catalogo, cfg)
    spec = catalogo[nome_modelo]
    classes = modelo.classes                    # None = sem classe
    if sem_na and not classes:
        log("aviso: a opção sem NA não se aplica a um modelo sem classes")

    # ---- inferência ----
    nucleos, exemplos = [], []                  # exemplos: heap dos campos com mais núcleos
    t_inf = time.time()
    progresso(ETAPA_ANALISE, 0, len(lista))
    for i, campo in enumerate(lista):
        if cancelado():
            raise InterruptedError("execução cancelada")
        if campo is None:
            ox, oy, margem, lado = 0, 0, 0, None
            rgb = fonte.ler(0, 0, fonte.largura, fonte.altura)
        else:
            x0, y0 = grade.origem(*campo)
            margem, lado = grade.margem_px, grade.campo_px
            ox, oy = x0 - margem, y0 - margem
            rgb = fonte.ler(ox, oy, lado + 2 * margem, lado + 2 * margem)
        achados = []
        for n in modelo.segmentar(rgb, mpp):
            med = medir(rgb, n["contorno"])
            if med is None:
                continue
            # o núcleo pertence ao campo em que cai o seu centroide
            if lado is not None and not (margem <= med["cx"] < margem + lado and margem <= med["cy"] < margem + lado):
                continue
            r = {"id": f"n{len(nucleos) + 1:06d}",
                 "campo_linha": "" if campo is None else int(campo[0]),
                 "campo_coluna": "" if campo is None else int(campo[1]),
                 "x_px": round(ox + med["cx"], 1), "y_px": round(oy + med["cy"], 1),
                 "x_um": round((ox + med["cx"]) * mpp, 2), "y_um": round((oy + med["cy"]) * mpp, 2),
                 "area_um2": round(med["area_px"] * mpp ** 2, 2),
                 "circularidade": round(med["circularidade"], 4),
                 "od_media": round(med["od_media"], 4)}
            if classes:
                k, p = atribuir_classe(n["probs"], classes, sem_na)
                r.update(classe=classes[k]["codigo"], classe_nome=A.nome_categoria(classes[k]["codigo"]),
                         classe_id=k, prob=round(p, 4))
                for kk, v in sorted(classes.items()):
                    r[f"p_{v['codigo']}"] = round(float(n["probs"][kk]), 4) if kk < len(n["probs"]) else ""
            else:
                r.update(classe="sem classe", classe_nome="Sem classe", classe_id="", prob="")
            r["_contorno"] = (n["contorno"] + [ox, oy]).astype(np.float32)
            achados.append(r)
            nucleos.append(r)
        if campo is not None and achados:       # lâmina: guarda os 6 campos com mais núcleos
            item = (len(achados), i, (campo, rgb, ox, oy, margem, lado, achados))
            (heapq.heappush if len(exemplos) < 6 else heapq.heappushpop)(exemplos, item)
        progresso(ETAPA_ANALISE, i + 1, len(lista))
    t_inf = time.time() - t_inf
    log(f"{len(nucleos)} núcleos em {len(lista)} campo(s), {t_inf:.1f} s de inferência")

    # ---- resumo ----
    resumo = montar_resumo(fonte, spec, modelo, nome_modelo, classes, ref_classes, nucleos, grade,
                           triagem, lista, cfg, excluir_placas, sem_na, max_campos)
    resumo["parametros"]["sem_na_origem"] = origem_sem_na if classes else None
    resumo["parametros"]["escopo"] = "teste" if (max_campos and grade is not None) else "inteira"
    resumo["parametros"]["calibracao"] = calibracao
    resumo["parametros"]["frequencias"] = dict(cfg["frequencias"])
    resumo["parametros"]["alertas"] = dict(cfg["alertas"])
    resumo["amostra"] = {"codigo": (codigo or "").strip()}
    resumo["entrada"]["nome"] = nome_entrada or Path(str(entrada)).name
    resumo["avisos"] = list(dict.fromkeys(modelo.avisos))
    for a in resumo["avisos"]:
        log("aviso: " + a)
    progresso(ETAPA_GRAVAR)
    S.gravar_csv(saida / "nucleos.csv", nucleos)
    S.gravar_csv_excel(saida / "nucleos_excel.csv", nucleos)
    S.gravar_geojson(saida / "contornos.geojson", nucleos)
    if grade is not None:
        S.gravar_campos_geojson(saida / "campos.geojson", grade, triagem, lista)
    S.gravar_miniatura(saida / "miniatura.jpg", fonte, mini, fator_mini, grade, triagem, lista, nucleos)
    if exemplos:
        S.gravar_exemplos(saida / "exemplos.jpg", [e[2] for e in sorted(exemplos, reverse=True)])
    resumo["imagens"] = {"miniatura": "miniatura.jpg", "exemplos": "exemplos.jpg" if exemplos else None}
    progresso(ETAPA_GALERIA)
    resumo["tempo"] = {"inicio": datetime.fromtimestamp(t_inicio).isoformat(timespec="seconds")}
    n_gal = S.gravar_galeria(saida / "galeria.html", fonte, nucleos, classes, ref_classes, cfg, resumo)
    resumo["galeria_itens"] = n_gal
    resumo["tempo"] = {"inicio": datetime.fromtimestamp(t_inicio).isoformat(timespec="seconds"),
                       "fim": datetime.now().isoformat(timespec="seconds"),
                       "total_s": round(time.time() - t_inicio, 1),
                       "inferencia_s": round(t_inf, 1),
                       "por_campo_s": round(t_inf / max(1, len(lista)), 2)}
    resumo["alertas"] = [a["chave"] for a in A.alertas(resumo)]
    (saida / "resumo.json").write_text(json.dumps(resumo, ensure_ascii=False, indent=1), encoding="utf-8")
    S.gravar_resumo_html(saida / "resumo.html", resumo)
    fonte.fechar()
    if gerar_pdf:
        progresso(ETAPA_RELATORIO)
        try:
            from . import relatorio
            pdf = relatorio.gerar(saida)
            log(f"relatório: {pdf.name}")
        except Exception as e:                 # o PDF não derruba a análise
            log(f"aviso: o relatório em PDF não foi gerado ({type(e).__name__}: {e})")
    log(f"pronto em {resumo['tempo']['total_s']} s: {saida}")
    return resumo


def montar_resumo(fonte, spec, modelo, nome_modelo, classes, ref_classes, nucleos, grade, triagem,
                  lista, cfg, excluir_placas, sem_na, max_campos):
    total = len(nucleos)
    contagem = {}
    for r in nucleos:
        contagem[r["classe"]] = contagem.get(r["classe"], 0) + 1
    por_classe, n_na = [], 0
    if classes:
        n_na = contagem.get("NA", 0)
        base = total - n_na
        for k, v in sorted(classes.items()):
            if k == 0 or (sem_na and v["codigo"] == "NA"):
                continue
            n = contagem.get(v["codigo"], 0)
            e_anom = v["codigo"] in ref_classes["anomalias"]
            por_classe.append({"codigo": v["codigo"], "nome": A.nome_categoria(v["codigo"]), "n": n,
                               "anomalia": e_anom,
                               "por_mil": round(1000 * n / base, 2) if (e_anom and base) else None})
        base_txt = ("todos os núcleos detectados: a categoria “Não analisar” não foi usada nesta análise"
                    if sem_na else "núcleos analisáveis (total menos os classificados como “Não analisar”)")
        base_freq = total if sem_na else base
        minimo, indicativo = int(cfg["frequencias"]["minimo"]), int(cfg["frequencias"]["indicativo"])
        if base_freq < minimo:              # base pequena demais: frequência não calculada
            for k in por_classe:
                k["por_mil"] = None
            situacao_freq = (f"não calculadas: {base_freq} núcleos na base, menos que o mínimo de {minimo} "
                             "(frequencias.minimo no config.yaml)")
        elif base_freq < indicativo:
            situacao_freq = f"só indicativas: menos de {indicativo} núcleos na base (frequencias.indicativo)"
        else:
            situacao_freq = "calculadas"
    else:
        base = None
        base_txt = "o modelo só localiza e conta os núcleos: não há frequência de anomalias"
        situacao_freq = "não se aplica: o modelo não classifica"
    res = {
        "versao": __version__,
        "aviso": AVISO,
        "entrada": dict(fonte.metadados),
        "modelo": {"nome": nome_modelo, "familia": spec["familia"], "checkpoint": spec["checkpoint"],
                   "mpp_entrada": spec["mpp_entrada"], "descricao": spec.get("descricao", ""),
                   "nome_exibicao": spec.get("nome_exibicao"), "descricao_clinica": spec.get("descricao_clinica"),
                   "avancado": bool(spec.get("avancado")), "treino": spec.get("treino"),
                   "classifica": bool(classes), "meta": spec.get("meta"), **modelo.info},
        "parametros": {"campo_um": cfg["grade"]["campo_um"], "margem_um": cfg["grade"]["margem_um"],
                       "excluir_placas": bool(excluir_placas), "sem_na": bool(sem_na and classes),
                       "max_campos": max_campos, "fundo": cfg["fundo"], "placas": cfg["placas"],
                       "modelo": cfg["unet"] if spec["familia"] == "unet" else cfg["cellvit"]},
        "nucleos": {"total": total, "na": n_na if classes else None,
                    "analisaveis": base, "base_frequencia": base_txt, "frequencias": situacao_freq,
                    "por_classe": por_classe},
    }
    if grade is not None:
        res["entrada"]["cor_fundo_rgb"] = triagem["fundo_rgb"]
        n_grade = grade.linhas * grade.colunas
        res["campos"] = {"grade": n_grade, "linhas": grade.linhas, "colunas": grade.colunas,
                         "lado_px": grade.campo_px, "fundo": int((~triagem["com_material"]).sum()),
                         "placa": int(triagem["placa"].sum()) if excluir_placas else 0,
                         "placa_detectada": int(triagem["placa"].sum()),
                         "analisaveis": int(triagem["manter"].sum()), "processados": len(lista)}
    else:
        res["campos"] = {"grade": 1, "processados": 1, "fundo": 0, "placa": 0, "analisaveis": 1,
                         "observacao": "imagem isolada: analisada por inteiro, sem exclusão automática de "
                                       "áreas vazias ou de aglomerados"}
    return res
