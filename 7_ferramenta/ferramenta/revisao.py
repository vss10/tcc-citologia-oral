"""Revisão da galeria: revisao.json na pasta da análise.

    {"versao": 1, "revisor": "...", "marcas": {"n000123": "sim" | "nao"},
     "datas": {"n000123": "2026-11-22T15:01:02"}, "atualizado": "...",
     "concluida": false, "data_conclusao": null}

A galeria grava cada marcação (POST /api/execucoes/{id}/revisao); "Concluir revisão"
marca `concluida` e regera o relatório. A CLI importa o CSV exportado pela galeria
(`--relatorio PASTA --revisao arquivo.csv`).
"""

import csv
import json
import os
from datetime import datetime
from pathlib import Path

from .mensagens import ErroFerramenta, RevisaoDeOutraAnalise

ARQUIVO = "revisao.json"
ITENS = "galeria_itens.json"
OUTRA = "Este arquivo de revisão pertence a outra análise."


def agora():
    return datetime.now().isoformat(timespec="seconds")


def carregar(pasta):
    p = Path(pasta) / ARQUIVO
    if not p.is_file():
        return None
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except ValueError:
        return None


_cache_itens = {}


def carregar_itens(pasta):
    """Itens da galeria (galeria_itens.json), guardados em memória enquanto o arquivo não muda."""
    p = Path(pasta) / ITENS
    if not p.is_file():
        return []
    chave, mtime = str(p), p.stat().st_mtime
    if _cache_itens.get(chave, (None,))[0] != mtime:
        _cache_itens.clear()
        _cache_itens[chave] = (mtime, json.loads(p.read_text(encoding="utf-8")).get("itens", []))
    return _cache_itens[chave][1]


def _gravar_atomico(caminho, dados):
    tmp = Path(str(caminho) + ".tmp")
    tmp.write_text(json.dumps(dados, ensure_ascii=False, indent=1), encoding="utf-8")
    os.replace(tmp, caminho)


def gravar(pasta, recebido, concluir=False):
    """Valida e grava a revisão recebida da galeria. Devolve o que foi gravado."""
    itens = {it["id"]: it for it in carregar_itens(pasta)}
    marcas = recebido.get("marcas") or {}
    if not isinstance(marcas, dict):
        raise ErroFerramenta("Revisão em formato inválido.")
    fora = [k for k in marcas if k not in itens]
    if fora:
        raise RevisaoDeOutraAnalise(OUTRA, tecnico=f"ids fora da galeria: {fora[:5]}")
    marcas = {k: v for k, v in marcas.items() if v in ("sim", "nao")}
    datas = {k: v for k, v in (recebido.get("datas") or {}).items() if k in marcas}
    antes = carregar(pasta) or {}
    revisor = str(recebido.get("revisor") or "").strip()[:80]
    # mudou alguma marcação depois de concluída: precisa concluir de novo para ir ao relatório
    igual = marcas == (antes.get("marcas") or {}) and revisor == (antes.get("revisor") or "")
    dados = {"versao": 1, "revisor": revisor, "marcas": marcas, "datas": datas, "atualizado": agora(),
             "concluida": bool(antes.get("concluida")) and igual,
             "data_conclusao": antes.get("data_conclusao")}
    if concluir:
        if not dados["revisor"]:
            raise ErroFerramenta("Informe seu nome antes de concluir a revisão.", "Falta o nome da revisora")
        dados.update(concluida=True, data_conclusao=agora())
    _gravar_atomico(Path(pasta) / ARQUIVO, dados)
    return dados


def desfazer_conclusao(pasta):
    """Volta a revisão para "não concluída" (o relatório não pôde ser refeito)."""
    dados = carregar(pasta)
    if dados:
        dados.update(concluida=False, data_conclusao=None)
        _gravar_atomico(Path(pasta) / ARQUIVO, dados)


def importar_csv(pasta, arquivo):
    """Revisão exportada pela galeria (CSV) -> revisao.json, conferida com nucleos.csv."""
    pasta = Path(pasta)
    classes, pos = {}, {}
    with open(pasta / "nucleos.csv", encoding="utf-8-sig", newline="") as f:
        for r in csv.DictReader(f):
            classes[r["id"]] = r["classe"]
            pos[r["id"]] = (float(r["x_px"]), float(r["y_px"]))

    def num(v):
        try:
            return float(str(v).replace(",", "."))
        except ValueError:
            return None
    with open(arquivo, encoding="utf-8-sig", newline="") as f:
        amostra = f.read(4096)
        f.seek(0)
        sep = ";" if amostra.count(";") > amostra.count(",") else ","
        linhas = list(csv.DictReader(f, delimiter=sep))
    marcas, datas, revisor = {}, {}, ""
    for r in linhas:
        id_ = (r.get("id") or "").strip()
        prevista = (r.get("classe_prevista") or "").strip()
        x, y = num(r.get("x_px") or ""), num(r.get("y_px") or "")
        longe = (x is not None and y is not None and id_ in pos
                 and max(abs(x - pos[id_][0]), abs(y - pos[id_][1])) > 1.0)
        if id_ not in classes or (prevista and prevista != classes[id_]) or longe:
            raise RevisaoDeOutraAnalise(OUTRA, tecnico=f"{id_} ({prevista}) não confere com nucleos.csv")
        m = (r.get("marca") or "").strip().lower()
        v = "sim" if m in ("confirmado", "confirma", "sim", "contorno_correto") else \
            "nao" if m in ("nao_confirmado", "nao_confirma", "não confirmado", "nao", "contorno_incorreto") else None
        if v:
            marcas[id_] = v
            if r.get("data_revisao"):
                datas[id_] = r["data_revisao"].strip()
        revisor = revisor or (r.get("revisor") or "").strip()
    dados = {"versao": 1, "revisor": revisor[:80], "marcas": marcas, "datas": datas, "atualizado": agora(),
             "concluida": True, "data_conclusao": max(datas.values()) if datas else agora(),
             "origem": Path(arquivo).name}
    _gravar_atomico(pasta / ARQUIVO, dados)
    return dados


def resumir(resumo, itens, rev, minimo=100):
    """Números da revisão por categoria, para a página, o resumo.html e o PDF."""
    rev = rev or {}
    marcas = rev.get("marcas") or {}
    n = resumo["nucleos"]
    por_cls = {}
    for it in itens:
        d = por_cls.setdefault(it["cls"], {"exibidos": 0, "revisados": 0, "sim": 0, "nao": 0})
        d["exibidos"] += 1
        m = marcas.get(it["id"])
        if m:
            d["revisados"] += 1
            d[m] += 1
    base = n["total"] if resumo["parametros"].get("sem_na") else n["analisaveis"]
    out = {"existe": bool(marcas), "concluida": bool(rev.get("concluida")), "revisor": rev.get("revisor") or "",
           "data": rev.get("data_conclusao") or rev.get("atualizado"), "n_itens": len(itens),
           "n_revisados": sum(1 for it in itens if marcas.get(it["id"])),
           "categorias": [], "na": None, "sem_classe": None}
    if resumo["modelo"].get("classifica"):
        for k in n["por_classe"]:
            if not k["anomalia"]:
                continue
            d = por_cls.get(k["codigo"], {"exibidos": 0, "revisados": 0, "sim": 0, "nao": 0})
            completa = d["revisados"] >= k["n"]
            out["categorias"].append({
                "codigo": k["codigo"], "candidatos": k["n"], "exibidos": d["exibidos"],
                "revisados": d["revisados"], "confirmados": d["sim"], "nao_confirmados": d["nao"],
                "completa": completa,
                "por_mil": round(1000 * d["sim"] / base, 4) if (completa and base and base >= minimo) else None})
        d = por_cls.get("NA")
        if d:
            out["na"] = {"exibidos": d["exibidos"], "revisados": d["revisados"], "confirmados": d["sim"],
                         "nao_confirmados": d["nao"]}
    else:
        d = por_cls.get("sem classe", {"exibidos": 0, "revisados": 0, "sim": 0, "nao": 0})
        out["sem_classe"] = {"exibidos": d["exibidos"], "revisados": d["revisados"], "corretos": d["sim"],
                             "incorretos": d["nao"]}
    return out
