"""Configuração (config.yaml), classes (comum/classes.json) e catálogo de modelos."""

import json
from pathlib import Path

import yaml

PASTA = Path(__file__).resolve().parent
# config_local.yaml (fora do git) guarda os caminhos desta maquina; sem ele, vale o
# config.yaml do repositorio, com caminhos de exemplo.
CONFIG_PADRAO = (PASTA / "config_local.yaml") if (PASTA / "config_local.yaml").is_file() \
    else (PASTA / "config.yaml")
CLASSES_JSON = PASTA.parents[1] / "comum" / "classes.json"


def carregar_config(caminho=None):
    caminho = Path(caminho or CONFIG_PADRAO)
    cfg = yaml.safe_load(caminho.read_text(encoding="utf-8"))
    base = caminho.resolve().parent

    def resolver(p):
        return str((base / p).resolve()) if p else ""

    cfg["pasta_execucoes"] = resolver(cfg["pasta_execucoes"])
    cfg["pasta_modelos"] = resolver(cfg.get("pasta_modelos"))
    cfg["repos"] = {k: resolver(v) for k, v in (cfg.get("repos") or {}).items()}
    for m in (cfg.get("modelos") or {}).values():
        m["checkpoint"] = resolver(m["checkpoint"])
    # blocos novos: um config.yaml antigo continua valendo
    cfg["teste_rapido"] = {"regioes": 20, **(cfg.get("teste_rapido") or {})}
    cfg["frequencias"] = {"minimo": 100, "indicativo": 1000, **(cfg.get("frequencias") or {})}
    cfg["alertas"] = {"min_nucleos_por_regiao": 0.2, **(cfg.get("alertas") or {})}
    cfg["contagem"] = {"alvo": 2000, "janela_um": 80, "contexto_um": 260, "lado_px": 440,
                       **(cfg.get("contagem") or {})}
    cfg["calibracoes"] = [c for c in (cfg.get("calibracoes") or [])
                          if c and c.get("nome") and float(c.get("um_por_pixel") or 0) > 0]
    return cfg


def carregar_classes():
    """{"classes": {id: {"codigo", "nome"}}, "anomalias": [...]} de comum/classes.json"""
    dados = json.loads(CLASSES_JSON.read_text(encoding="utf-8"))
    return {"classes": {int(k): v for k, v in dados["classes"].items()},
            "anomalias": list(dados["anomalias"])}


def _lista_laminas(laminas):
    laminas = list(laminas or [])
    return " e ".join([", ".join(laminas[:-1]), laminas[-1]]) if len(laminas) > 1 else "".join(laminas)


def _exibicao(spec, origem, ref):
    """Chaves para o médico: nome_exibicao, descricao_clinica, recomendado, avancado, treino.

    Vêm do config.yaml ou do meta.json; sem elas, um texto é derivado da configuração
    (classes.json/configuracoes). Nada de número de desempenho é inventado aqui."""
    meta = spec.get("meta") or {}
    treino = None
    conf = (ref.get("configuracoes") or {}).get(meta.get("config")) if meta else None
    if conf:
        treino = list(conf.get("treino") or [])
    classifica = bool(spec["classes"]) and not spec["zero_shot"]
    if classifica:
        familia = {"cellvit": "CellViT", "nulite": "NuLite"}.get(spec["familia"], spec["familia"])
        nome = f"Classificador {familia} {meta.get('config', '')}".strip()
        if treino:
            nome += f" (treinado nas lâminas {_lista_laminas(treino)})"
        descricao = "Conta os núcleos e os classifica nas 8 categorias do ensaio."   # as lâminas já estão no nome
    else:
        nome = "Só contorno e contagem (não classifica)"
        descricao = "Localiza e contorna os núcleos, sem classificá-los."
    return dict(nome_exibicao=origem.get("nome_exibicao") or nome,
                descricao_clinica=origem.get("descricao_clinica") or descricao,
                recomendado=bool(origem.get("recomendado", False)),
                avancado=bool(origem.get("avancado", spec["zero_shot"])),
                treino=treino, classifica=classifica)


def listar_modelos(cfg):
    """Catálogo {nome: especificação}: os fixos do config.yaml e cada meta.json achado.

    Especificação: familia, checkpoint, mpp_entrada, classes ({id: {codigo, nome}} ou
    None = sem classe), descricao, meta (conteúdo do meta.json, se houver), e as chaves
    de exibição (nome_exibicao, descricao_clinica, recomendado, avancado).
    """
    ref = json.loads(CLASSES_JSON.read_text(encoding="utf-8"))
    modelos = {}
    for nome, m in (cfg.get("modelos") or {}).items():
        modelos[nome] = dict(familia=m["familia"], checkpoint=m["checkpoint"],
                             mpp_entrada=float(m["mpp_entrada"]), classes=None,
                             descricao=m.get("descricao", ""), meta=None, sem_na_padrao=False,
                             janela_px=m.get("janela_px"),
                             zero_shot=bool(m.get("zero_shot", m["familia"] != "unet")))
        modelos[nome].update(_exibicao(modelos[nome], m, ref))

    raiz = Path(cfg.get("pasta_modelos") or "")
    if cfg.get("pasta_modelos") and raiz.is_dir():
        for meta_json in sorted(raiz.rglob("meta.json")):
            try:
                meta = json.loads(meta_json.read_text(encoding="utf-8"))
                ck = Path(meta["checkpoint"])
                ck = ck if ck.is_absolute() else meta_json.parent / ck
                classes = meta["classes"]
                if isinstance(classes, str):        # tolera o conteúdo gravado como texto
                    classes = json.loads(classes)
                nome = meta_json.parent.name
                while nome in modelos:
                    nome += "_"
                modelos[nome] = dict(
                    familia=meta["familia"].lower(), checkpoint=str(ck),
                    mpp_entrada=float(meta.get("mpp_entrada", 0.25)),
                    classes={int(k): v for k, v in classes.items()},
                    descricao=f"{meta['familia']} ajustado, configuração {meta.get('config', '?')}, "
                              f"época {meta.get('melhor_epoca', '?')}",
                    meta=meta, zero_shot=False,
                    # escolhido na validação; ausente = com_na
                    sem_na_padrao=meta.get("modo_classificacao", "com_na") == "sem_na")
                modelos[nome].update(_exibicao(modelos[nome], meta, ref))
            except (KeyError, ValueError, TypeError) as e:
                print(f"AVISO: {meta_json} ignorado ({type(e).__name__}: {e})")
    for m in modelos.values():
        m["disponivel"] = Path(m["checkpoint"]).is_file() and (
            m["familia"] == "unet" or bool(cfg["repos"].get(m["familia"])))
    # dois modelos com o mesmo nome na lista: acrescenta o nome técnico (pasta) aos dois
    vistos = {}
    for nome, m in modelos.items():
        vistos.setdefault(m["nome_exibicao"], []).append(nome)
    for exib, nomes in vistos.items():
        if len(nomes) > 1:
            for nome in nomes:
                modelos[nome]["nome_exibicao"] = f"{exib} · {nome}"
    return modelos
