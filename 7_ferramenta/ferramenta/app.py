"""Interface web local (FastAPI). Atende só em 127.0.0.1.

    python -m ferramenta.app [--porta 8765] [--config arquivo.yaml] [--execucoes PASTA] [--sem-navegador]

No laboratório, a ferramenta é aberta pelo "Iniciar ferramenta.bat" (atalho na Área de
Trabalho). Se ela já estiver aberta, a segunda abertura só traz o navegador.

As análises rodam uma de cada vez, numa thread, chamando pipeline.executar, a mesma
função da CLI. O estado de cada uma fica em <pasta da análise>/estado.json.
"""

import argparse
import json
import logging
import os
import queue
import re
import shutil
import statistics
import threading
import time
import traceback
import warnings
from datetime import datetime
from pathlib import Path

from fastapi import Body, FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, Response
from fastapi.staticfiles import StaticFiles

from . import __version__
from . import apresentacao as A
from . import config as K
from . import contagem as CT
from . import entrada as E
from . import mensagens as MSG
from . import pipeline
from . import revisao as RV
from . import sistema

WEB = Path(__file__).resolve().parent / "web"
ETAPA_FILA = "Aguardando o fim da análise anterior"
# etapa do pipeline -> passo mostrado na página (1 abrir, 2 localizar células, 3 analisar, 4 salvar)
PASSOS = {pipeline.ETAPA_ABRIR: 1, pipeline.ETAPA_TRIAGEM: 2, pipeline.ETAPA_MODELO: 3,
          pipeline.ETAPA_ANALISE: 3, pipeline.ETAPA_GRAVAR: 4, pipeline.ETAPA_GALERIA: 4,
          pipeline.ETAPA_RELATORIO: 4}
ARQUIVO_OK = re.compile(r"[\w\-]+\.(html|csv|geojson|json|jpg|pdf)")


def erro_http(status, titulo, texto=None):
    """HTTPException cujo detalhe a página mostra como título + orientação."""
    if isinstance(titulo, Exception):
        t = MSG.traduzir(titulo)
        return HTTPException(status, {"titulo": t["titulo"], "texto": t["texto"]})
    return HTTPException(status, {"titulo": titulo, "texto": texto or titulo})


def console(msg):
    print(f"{datetime.now():%H:%M} {msg}", flush=True)


class Execucoes:
    """Fila de análises com uma thread de trabalho (a GPU roda um modelo por vez)."""

    def __init__(self, cfg):
        self.cfg = cfg
        self.pasta = Path(cfg["pasta_execucoes"])
        self.pasta.mkdir(parents=True, exist_ok=True)
        self.estados, self.fila, self.na_fila = {}, queue.Queue(), []
        self.trava = threading.Lock()
        for p in self.pasta.glob("*/estado.json"):       # análises de sessões anteriores
            try:
                est = json.loads(p.read_text(encoding="utf-8"))
            except ValueError:
                continue
            if est.get("estado") in ("na_fila", "executando"):
                est["estado"] = "interrompida"
                est["erro"] = {"titulo": "Análise interrompida", "texto": MSG.INTERROMPIDA, "tecnico": ""}
                p.write_text(json.dumps(est, ensure_ascii=False, indent=1), encoding="utf-8")
            self.estados[est["id"]] = est
        threading.Thread(target=self._laco, daemon=True).start()

    def nova_pasta(self, nome_entrada, modelo, codigo=""):
        partes = [f"{datetime.now():%Y%m%d-%H%M%S}", codigo[:30], Path(nome_entrada).stem[:60], modelo]
        base = re.sub(r"[^\w\-]+", "_", "_".join(p for p in partes if p)).strip("_")
        nome, k = base, 1
        while (self.pasta / nome).exists():
            k += 1
            nome = f"{base}_{k}"
        (self.pasta / nome).mkdir(parents=True)
        return nome

    def criar(self, id_, entrada, params):
        est = {"id": id_, "entrada": str(entrada), "parametros": params, "estado": "na_fila",
               "nome": params.get("nome_original") or Path(str(entrada)).name,
               "codigo": params.get("codigo") or "", "e_lamina": params.get("e_lamina"),
               "criado": datetime.now().isoformat(timespec="seconds"), "etapa": ETAPA_FILA,
               "feitos": 0, "total": 0, "inicio_etapa": time.time(), "erro": None, "log": [],
               "cancelar": False}
        with self.trava:
            self.estados[id_] = est
            self.na_fila.append(id_)
        self._gravar(est)
        self.fila.put(id_)
        return est

    def _gravar(self, est):
        try:
            (self.pasta / est["id"] / "estado.json").write_text(
                json.dumps(est, ensure_ascii=False, indent=1), encoding="utf-8")
        except FileNotFoundError:                         # pasta apagada pela página
            pass

    def _laco(self):
        while True:
            id_ = self.fila.get()
            with self.trava:
                if id_ in self.na_fila:
                    self.na_fila.remove(id_)
            if id_ in self.estados:
                self._rodar(self.estados[id_])

    def _rodar(self, est):
        if est["cancelar"]:
            est.update(estado="cancelada", erro={"titulo": "Análise cancelada", "texto": MSG.CANCELADA,
                                                 "tecnico": ""})
            self._gravar(est)
            return
        est.update(estado="executando", inicio=time.time())
        ultimo = [0.0]

        def progresso(etapa, feitos=0, total=0):
            if etapa != est["etapa"]:
                est.update(etapa=etapa, inicio_etapa=time.time())
            est.update(feitos=feitos, total=total)
            if time.time() - ultimo[0] > 2 or feitos == total:
                ultimo[0] = time.time()
                self._gravar(est)

        def log(msg):
            est["log"] = (est["log"] + [f"{datetime.now():%H:%M:%S} {msg}"])[-80:]

        p = est["parametros"]
        rotulo = est["nome"] + (f" (amostra {est['codigo']})" if est["codigo"] else "")
        console(f"análise iniciada: {rotulo}" + (" — teste rápido" if p.get("max_campos") else ""))
        if sistema.impedir_suspensao(True):
            log("suspensão do Windows bloqueada até o fim da análise")
        try:
            pipeline.executar(est["entrada"], p["modelo"], self.pasta / est["id"], mpp=p["mpp"],
                              max_campos=p["max_campos"], excluir_placas=p["excluir_placas"],
                              sem_na=p["sem_na"], cfg=self.cfg, progresso=progresso,
                              cancelado=lambda: est["cancelar"], log=log, codigo=p.get("codigo"),
                              nome_entrada=p.get("nome_original"), calibracao=p.get("calibracao"))
            est["estado"] = "concluida"
            console(f"análise concluída: {rotulo}")
        except InterruptedError:
            est.update(estado="cancelada", erro={"titulo": "Análise cancelada", "texto": MSG.CANCELADA,
                                                 "tecnico": ""})
            console(f"análise cancelada: {rotulo}")
        except Exception as e:                           # a mensagem traduzida vai para a página
            t = MSG.traduzir(e)
            est.update(estado="erro", erro=t)
            log(traceback.format_exc())
            console(f"análise falhou: {rotulo} — {t['titulo']}")
        finally:
            sistema.impedir_suspensao(False)
        est["fim"] = time.time()
        self._gravar(est)

    def publico(self, est):
        """Estado para a página: passo, tempo restante, posição na fila, erro traduzido."""
        d = {k: v for k, v in est.items() if k not in ("cancelar", "entrada")}
        d["cancelando"] = bool(est.get("cancelar"))
        d["passo"] = PASSOS.get(est.get("etapa"), 0)
        if est["estado"] == "executando" and est["total"] and est["feitos"]:
            gasto = time.time() - est["inicio_etapa"]
            d["restante_s"] = round(gasto / est["feitos"] * (est["total"] - est["feitos"]))
        if est.get("inicio") and (est.get("fim") or est["estado"] == "executando"):
            d["decorrido_s"] = round((est.get("fim") or time.time()) - est["inicio"])
        if est["estado"] == "na_fila":
            with self.trava:
                fila = list(self.na_fila)
            d["posicao"] = fila.index(est["id"]) + 1 if est["id"] in fila else None
            rodando = [e for e in self.estados.values() if e["estado"] == "executando"]
            d["antes_de"] = rodando[0]["nome"] if rodando else None
        erro = est.get("erro")
        if isinstance(erro, str):                         # estado.json de versão anterior
            d["erro"] = {"titulo": "A análise não terminou", "texto": erro, "tecnico": erro}
        d["parcial"] = bool(est["parametros"].get("max_campos"))
        return d


def _historico(pasta, modelo):
    """Mediana do tempo por região (lâminas) e do tempo total (imagens) das análises anteriores."""
    regioes, imagens = [], []
    for p in Path(pasta).glob("*/resumo.json"):
        try:
            r = json.loads(p.read_text(encoding="utf-8"))
        except ValueError:
            continue
        if r.get("modelo", {}).get("nome") != modelo:
            continue
        t = r.get("tempo") or {}
        if "linhas" in r.get("campos", {}) and t.get("por_campo_s"):
            regioes.append(float(t["por_campo_s"]))
        elif "linhas" not in r.get("campos", {}) and t.get("total_s"):
            imagens.append(float(t["total_s"]))
    return ({"por_regiao_s": statistics.median(regioes) if regioes else None, "n_regioes": len(regioes),
             "por_imagem_s": statistics.median(imagens) if imagens else None, "n_imagens": len(imagens)})


def criar_app(cfg):
    app = FastAPI(title="Contagem de núcleos", docs_url=None, redoc_url=None)
    ex = Execucoes(cfg)
    app.state.execucoes = ex
    app.mount("/static", StaticFiles(directory=WEB), name="static")
    triagens, travas = {}, {}

    def pagina(nome):
        return (WEB / nome).read_text(encoding="utf-8").replace("<!--ICONES-->", A.sprite())

    def achar(id_):
        if id_ not in ex.estados:
            raise erro_http(404, "Análise não encontrada", "Esta análise não foi encontrada. Ela pode ter sido "
                                                           "apagada da pasta de resultados.")
        return ex.estados[id_]

    @app.get("/", response_class=HTMLResponse)
    def inicio():
        return pagina("index.html")

    @app.get("/execucao/{id_}", response_class=HTMLResponse)
    def pagina_execucao(id_: str):
        return pagina("execucao.html")

    @app.get("/api/ping")
    def ping():
        return {"app": "contagem-nucleos", "versao": __version__}

    @app.get("/api/config")
    def config_publica():
        return {"versao": __version__, "teste_rapido": cfg["teste_rapido"]["regioes"],
                "calibracoes": [{"nome": c["nome"], "um_por_pixel": float(c["um_por_pixel"])}
                                for c in cfg["calibracoes"]],
                "aviso": A.AVISO, "servidor_fechado": MSG.SERVIDOR_FECHADO}

    @app.get("/api/modelos")
    def modelos():
        saida = []
        for n, m in K.listar_modelos(cfg).items():
            saida.append({"nome": n, "nome_exibicao": m["nome_exibicao"], "descricao": m["descricao_clinica"],
                          "disponivel": m["disponivel"], "classifica": m["classifica"],
                          "sem_na_padrao": bool(m.get("sem_na_padrao")), "recomendado": m["recomendado"],
                          "avancado": m["avancado"], "familia": m["familia"]})
        return saida

    @app.post("/api/procurar")
    def procurar(dados: dict = Body(default={})):
        tipo = "imagem" if dados.get("tipo") == "imagem" else "lamina"
        inicial = ""
        for e in sorted(ex.estados.values(), key=lambda e: e["criado"], reverse=True):
            p = Path(e["entrada"])
            if ex.pasta not in p.parents and p.parent.is_dir():
                inicial = str(p.parent)
                break
        try:
            caminho = sistema.procurar_arquivo("Escolha a lâmina ou a imagem", inicial, tipo)
        except Exception as e:
            raise erro_http(500, "Não foi possível abrir a janela de escolha",
                            f"Cole o endereço do arquivo no campo ao lado. ({type(e).__name__})")
        return {"caminho": caminho}

    @app.get("/api/recentes")
    def recentes():
        vistos, saida = set(), []
        for e in sorted(ex.estados.values(), key=lambda e: e["criado"], reverse=True):
            p = Path(e["entrada"])
            chave = str(p).lower()
            if chave in vistos or ex.pasta in p.parents or not p.is_file():
                continue
            vistos.add(chave)
            saida.append({"caminho": str(p), "nome": p.name, "data": A.fmt_data(e["criado"]),
                          "e_lamina": p.suffix.lower() in E.EXT_LAMINA - E.EXT_TIFF or bool(e.get("e_lamina"))})
            if len(saida) >= 8:
                break
        return saida

    @app.get("/api/inspecionar")
    def inspecionar(caminho: str):
        p = E.limpar_caminho(caminho)
        if not str(p) or str(p) == ".":
            raise erro_http(400, "Escolha o arquivo", "Clique em “Procurar…” ou cole o endereço do arquivo.")
        if not p.is_file():
            raise erro_http(404, MSG.arquivo_nao_encontrado(p))
        sem_mpp = False
        try:
            try:
                fonte = E.abrir(p)
            except MSG.SemTamanhoPixel:           # abre com um valor provisório só para ler o resto
                fonte, sem_mpp = E.abrir(p, mpp=1.0), True
        except MSG.ErroFerramenta as e:
            raise erro_http(400, e)
        except Exception as e:
            raise erro_http(400, MSG.ArquivoIlegivel(f"Não foi possível abrir {p.name}. O arquivo pode estar "
                                                     "incompleto, corrompido ou em uso por outro programa.",
                                                     tecnico=f"{type(e).__name__}: {e}"))
        md = dict(fonte.metadados)
        fonte.fechar()
        fab = md.get("formato")
        return {"nome": p.name, "caminho": str(p), "e_lamina": md["tipo"] == "lâmina",
                "tipo": A.tipo_entrada({"entrada": md, "campos": {"linhas": 1} if md["tipo"] == "lâmina" else {}}),
                "fabricante": E.FABRICANTES.get(str(fab).lower(), fab) if md["tipo"] == "lâmina" else None,
                "largura": md["largura_px"], "altura": md["altura_px"],
                "mpp": None if sem_mpp else md["mpp"], "tamanho_mb": md.get("tamanho_arquivo_mb"),
                "aumento": md.get("aumento_objetiva")}

    @app.get("/api/estimar")
    def estimar(caminho: str, modelo: str, excluir_placas: str = "1"):
        """Regiões elegíveis (triagem da miniatura, guardada em memória) x mediana do tempo por região."""
        hist = _historico(ex.pasta, modelo)
        out = {"historico": hist, "regioes_teste": cfg["teste_rapido"]["regioes"]}
        p = E.limpar_caminho(caminho)
        if not p.is_file() or p.suffix.lower() not in E.EXT_LAMINA:
            return out
        excluir = excluir_placas not in ("0", "false", "")
        st = p.stat()
        chave = (str(p).lower(), st.st_mtime, st.st_size, excluir)
        trava = travas.setdefault(chave, threading.Lock())
        with trava:
            if chave not in triagens:
                from . import campos as C
                try:
                    fonte = E.abrir(p)
                except MSG.ErroFerramenta:
                    return out
                if not fonte.e_lamina:
                    fonte.fechar()
                    return out
                g = cfg["grade"]
                grade = C.Grade(fonte.largura, fonte.altura, fonte.mpp, g["campo_um"], g["margem_um"])
                fator = cfg["fundo"]["um_por_pixel_miniatura"] / fonte.mpp
                tri = C.triar(fonte.miniatura(fator), fator, fonte.mpp, grade, cfg["fundo"], cfg["placas"], excluir)
                fonte.fechar()
                triagens[chave] = {"grade": int(grade.linhas * grade.colunas), "elegiveis": int(tri["manter"].sum())}
        out.update(triagens[chave])
        return out

    @app.post("/api/execucoes")
    async def nova(modelo: str = Form(...), caminho: str = Form(""), calibracao: str = Form(""),
                   mpp: str = Form(""), escopo: str = Form("inteira"), max_campos: str = Form(""),
                   excluir_placas: str = Form("1"), sem_na: str = Form(""), codigo: str = Form(""),
                   arquivo: UploadFile = File(None)):
        # tudo é validado aqui, antes de entrar na fila
        catalogo = K.listar_modelos(cfg)
        if modelo not in catalogo:
            raise erro_http(400, "Modelo não encontrado",
                            "O modelo escolhido não está mais disponível. Recarregue a página e escolha outro.")
        if not catalogo[modelo]["disponivel"]:
            raise erro_http(400, MSG.ModeloIndisponivel("checkpoint ou repositório não encontrado"))
        codigo = re.sub(r"\s+", " ", codigo).strip()[:40]
        mpp_v, cal_nome = None, None
        if calibracao.strip() not in ("", "outro"):
            try:
                cal = cfg["calibracoes"][int(calibracao)]
            except (ValueError, IndexError):
                raise erro_http(400, "Equipamento não encontrado", "Escolha o microscópio/objetiva ou o scanner "
                                                                   "de novo na lista.")
            mpp_v, cal_nome = float(cal["um_por_pixel"]), cal["nome"]
        elif mpp.strip():
            try:
                mpp_v = float(mpp.strip().replace(",", "."))
            except ValueError:
                raise erro_http(400, "Tamanho do pixel inválido", "Tamanho do pixel: digite um número em µm "
                                                                  "(com vírgula), conforme a calibração do equipamento.")
            if not 0.02 <= mpp_v <= 5:
                raise erro_http(400, "Tamanho do pixel fora da faixa", "O tamanho do pixel deve estar entre 0,02 e "
                                                                       "5 µm. Confira o valor da calibração.")
        max_v = None
        if escopo == "teste":
            max_v = int(cfg["teste_rapido"]["regioes"])
        elif max_campos.strip():
            try:
                max_v = int(max_campos)
                assert max_v > 0
            except (ValueError, AssertionError):
                raise erro_http(400, "Número de regiões inválido",
                                "Análise parcial: digite um número inteiro de regiões, como 20.")
        nome_original, pasta_nova = None, None
        if arquivo is not None and arquivo.filename:
            ext = Path(arquivo.filename).suffix.lower()
            if ext not in E.EXT_IMAGEM | E.EXT_TIFF:
                if ext in E.EXT_SUPORTADAS:
                    raise erro_http(400, "Envie só imagens", "Só imagens (.png, .jpg, .bmp, .tif) podem ser "
                                    "carregadas. Para uma lâmina digitalizada, use “Arquivo no computador”.")
                raise erro_http(400, MSG.formato_nao_suportado(ext))
            nome_original = Path(arquivo.filename).name
            id_ = ex.nova_pasta(nome_original, modelo, codigo)
            pasta_nova = ex.pasta / id_
            destino = pasta_nova / "entrada" / re.sub(r"[^\w.\-]+", "_", nome_original)
            destino.parent.mkdir()
            destino.write_bytes(await arquivo.read())
        else:
            destino = E.limpar_caminho(caminho)
            if not caminho.strip():
                raise erro_http(400, "Escolha o arquivo", "Clique em “Procurar…” ou cole o endereço do arquivo.")
            if not destino.is_file():
                raise erro_http(400, MSG.arquivo_nao_encontrado(destino))
        try:
            fonte = E.abrir(destino, mpp_v)
            e_lamina = fonte.e_lamina
            fonte.fechar()
        except Exception as e:
            if pasta_nova:
                shutil.rmtree(pasta_nova, ignore_errors=True)
            raise erro_http(400, e if isinstance(e, MSG.ErroFerramenta) else MSG.ArquivoIlegivel(
                f"Não foi possível abrir {destino.name}. O arquivo pode estar incompleto, corrompido ou em uso "
                "por outro programa.", tecnico=f"{type(e).__name__}: {e}"))
        if pasta_nova is None:
            id_ = ex.nova_pasta(destino.name, modelo, codigo)
        params = {"modelo": modelo, "mpp": mpp_v, "calibracao": cal_nome,
                  "max_campos": max_v if e_lamina else None,
                  "excluir_placas": excluir_placas not in ("0", "false", ""),
                  "sem_na": None if sem_na == "" else sem_na in ("1", "true"),
                  "codigo": codigo, "nome_original": nome_original, "e_lamina": e_lamina}
        return ex.publico(ex.criar(id_, destino, params))

    @app.get("/api/execucoes")
    def listar():
        catalogo = K.listar_modelos(cfg)
        itens = sorted(ex.estados.values(), key=lambda e: e["criado"], reverse=True)
        saida = []
        for e in itens:
            d = {k: e.get(k) for k in ("id", "estado", "criado", "parametros", "nome", "codigo", "e_lamina")}
            d["nome"] = d["nome"] or Path(e["entrada"]).name
            d["data"] = A.fmt_data(e["criado"])
            m = catalogo.get(e["parametros"]["modelo"])
            d["modelo"] = m["nome_exibicao"] if m else e["parametros"]["modelo"]
            d["parcial"] = bool(e["parametros"].get("max_campos"))
            erro = e.get("erro")
            d["motivo"] = (erro.get("titulo") if isinstance(erro, dict) else erro) if e["estado"] in (
                "erro", "interrompida") else None
            if e["estado"] == "executando" and e.get("total"):
                d["pct"] = round(100 * e["feitos"] / e["total"])
            res = ex.pasta / e["id"] / "resumo.json"
            if e["estado"] == "concluida" and res.exists():
                try:
                    r = json.loads(res.read_text(encoding="utf-8"))
                    d["nucleos"] = r["nucleos"]["total"]
                    d["parcial"] = A.e_parcial(r)
                except (ValueError, KeyError):
                    pass
            d["pode_apagar"] = e["estado"] in ("erro", "cancelada", "interrompida") or (
                e["estado"] == "concluida" and d["parcial"])
            saida.append(d)
        return saida

    @app.get("/api/execucoes/{id_}")
    def estado(id_: str):
        return ex.publico(achar(id_))

    @app.get("/api/execucoes/{id_}/resultado", response_class=HTMLResponse)
    def resultado(id_: str):
        est = achar(id_)
        pasta = ex.pasta / id_
        if est["estado"] != "concluida" or not (pasta / "resumo.json").is_file():
            raise erro_http(409, "Resultado ainda não disponível")
        r = json.loads((pasta / "resumo.json").read_text(encoding="utf-8"))
        rv = RV.resumir(r, RV.carregar_itens(pasta), RV.carregar(pasta), A.limiares(r)[0])
        ct = None
        if CT.disponivel(pasta):
            ct = CT.resumir(pasta) or {"iniciada": False, "alvo": cfg["contagem"]["alvo"]}
            ct.update(link=f"/execucao/{id_}/contagem", pdf=CT.pdf_atual(pasta), csv=f"/api/execucoes/{id_}/contagem/csv")
        return A.html_resultado(r, rv, modo="web", base=f"/execucoes/{id_}/arquivos/", pasta=pasta,
                                versao=f"?v={r['tempo'].get('fim', '')}", pdf=A.pdf_atual(pasta, r), contagem=ct)

    @app.post("/api/execucoes/{id_}/cancelar")
    def cancelar(id_: str):
        achar(id_)["cancelar"] = True
        return {"ok": True}

    @app.post("/api/execucoes/{id_}/repetir")
    def repetir(id_: str):
        est = achar(id_)
        entrada = Path(est["entrada"])
        if not entrada.is_file():
            raise erro_http(400, MSG.arquivo_nao_encontrado(entrada))
        p = dict(est["parametros"])
        novo = ex.nova_pasta(p.get("nome_original") or entrada.name, p["modelo"], p.get("codigo") or "")
        return ex.publico(ex.criar(novo, entrada, p))

    @app.post("/api/execucoes/{id_}/abrir-pasta")
    def abrir_pasta(id_: str):
        achar(id_)
        sistema.abrir_pasta(ex.pasta / id_)
        return {"ok": True}

    @app.delete("/api/execucoes/{id_}")
    def apagar(id_: str):
        est = achar(id_)
        parcial = bool(est["parametros"].get("max_campos"))
        if not (est["estado"] in ("erro", "cancelada", "interrompida") or (est["estado"] == "concluida" and parcial)):
            raise erro_http(400, "Esta análise não pode ser apagada pela página",
                            "Só testes rápidos e análises que não terminaram podem ser apagados aqui.")
        pasta = ex.pasta / id_
        if ex.pasta in pasta.parents:
            shutil.rmtree(pasta, ignore_errors=True)
        ex.estados.pop(id_, None)
        return {"ok": True}

    @app.get("/api/execucoes/{id_}/revisao")
    def ler_revisao(id_: str):
        achar(id_)
        return RV.carregar(ex.pasta / id_) or {}

    @app.post("/api/execucoes/{id_}/revisao")
    def gravar_revisao(id_: str, dados: dict = Body(...)):
        achar(id_)
        try:
            return RV.gravar(ex.pasta / id_, dados)
        except MSG.ErroFerramenta as e:
            raise erro_http(400, e)

    @app.post("/api/execucoes/{id_}/revisao/concluir")
    def concluir_revisao(id_: str, dados: dict = Body(...)):
        achar(id_)
        pasta = ex.pasta / id_
        try:
            rev = RV.gravar(pasta, dados, concluir=True)
        except MSG.ErroFerramenta as e:
            raise erro_http(400, e)
        from . import relatorio
        from . import saidas as S
        # o PDF vem primeiro: se ele falhar, a revisão volta a "não concluída" (as marcações ficam)
        try:
            pdf = relatorio.gerar(pasta)
        except Exception as e:
            RV.desfazer_conclusao(pasta)
            if isinstance(e, PermissionError):
                raise erro_http(409, "Relatório aberto em outro programa",
                                "Feche o relatório PDF aberto em outro programa e clique de novo em "
                                "“Concluir revisão”. As marcações já estão salvas.")
            raise erro_http(500, "Não foi possível atualizar o relatório",
                            "As marcações estão salvas, mas o relatório não foi refeito. Tente de novo; se "
                            f"persistir, avise o responsável técnico ({type(e).__name__}).")
        r = json.loads((pasta / "resumo.json").read_text(encoding="utf-8"))
        S.gravar_resumo_html(pasta / "resumo.html", r, RV.resumir(r, RV.carregar_itens(pasta), rev,
                                                                    A.limiares(r)[0]))
        return {"ok": True, "concluida": True, "pdf": pdf.name}

    # ------------------------------------------------------------ contagem pela especialista
    def pasta_contagem(id_):
        est = achar(id_)
        pasta = ex.pasta / id_
        if est["estado"] != "concluida" or not CT.disponivel(pasta):
            raise erro_http(409, "Contagem indisponível", "A contagem pela especialista só pode ser feita sobre "
                                                          "uma análise concluída.")
        return pasta

    def resposta_contagem(pasta, st):
        aberta = bool(st) and not st.get("concluida")
        return {"estado": CT.resumir(pasta, st), "item": CT.item(pasta, cfg, st) if aberta else None,
                "pdf": CT.pdf_atual(pasta)}

    @app.get("/execucao/{id_}/contagem", response_class=HTMLResponse)
    def pagina_contagem(id_: str):
        pasta_contagem(id_)
        return pagina("contagem.html")

    @app.get("/api/execucoes/{id_}/contagem")
    def ler_contagem(id_: str):
        pasta = pasta_contagem(id_)
        r = json.loads((pasta / "resumo.json").read_text(encoding="utf-8"))
        st = CT.carregar(pasta)
        c = cfg["contagem"]
        out = {"categorias": CT.CATEGORIAS, "tecla_descricao": CT.TECLA_DESCRICAO, "alvo": int(c["alvo"]),
               "janela_um": c["janela_um"], "contexto_um": c["contexto_um"], "lado": int(c["lado_px"]),
               "titulo": A.titulo_analise(r), "arquivo": A.nome_arquivo(r), "modelo": A.info_modelo(r)["nome"],
               "cores": {cod: A.cor_hex(cod) for cod in A.CORES}, "iniciada": bool(st)}
        if st:
            out.update(resposta_contagem(pasta, st))
        return out

    @app.post("/api/execucoes/{id_}/contagem/iniciar")
    def iniciar_contagem(id_: str, dados: dict = Body(default={})):
        pasta = pasta_contagem(id_)
        with CT.trava(pasta):
            st = CT.iniciar(pasta, cfg, str(dados.get("avaliadora") or "").strip())
        return resposta_contagem(pasta, st)

    @app.post("/api/execucoes/{id_}/contagem/responder")
    def responder_contagem(id_: str, dados: dict = Body(...)):
        pasta = pasta_contagem(id_)
        with CT.trava(pasta):
            try:
                st = CT.responder(pasta, str(dados.get("id") or ""), str(dados.get("cod") or ""),
                                  str(dados.get("obs") or ""), dados.get("ms"))
            except MSG.ErroFerramenta as e:
                raise erro_http(409, e)
        return resposta_contagem(pasta, st)

    @app.post("/api/execucoes/{id_}/contagem/voltar")
    def voltar_contagem(id_: str):
        pasta = pasta_contagem(id_)
        with CT.trava(pasta):
            st = CT.voltar(pasta)
        return resposta_contagem(pasta, st)

    @app.post("/api/execucoes/{id_}/contagem/descartar-regiao")
    def descartar_regiao(id_: str, dados: dict = Body(...)):
        pasta = pasta_contagem(id_)
        with CT.trava(pasta):
            try:
                st = CT.descartar_regiao(pasta, str(dados.get("regiao") or ""))
            except MSG.ErroFerramenta as e:
                raise erro_http(409, e)
        return resposta_contagem(pasta, st)

    @app.post("/api/execucoes/{id_}/contagem/reabrir")
    def reabrir_contagem(id_: str):
        pasta = pasta_contagem(id_)
        with CT.trava(pasta):
            st = CT.reabrir(pasta)
        return resposta_contagem(pasta, st)

    @app.post("/api/execucoes/{id_}/contagem/concluir")
    def concluir_contagem(id_: str, dados: dict = Body(default={})):
        pasta = pasta_contagem(id_)
        with CT.trava(pasta):
            try:
                st, pdf = CT.concluir(pasta, str(dados.get("avaliadora") or ""))
            except MSG.ErroFerramenta as e:
                raise erro_http(400, e)
            except PermissionError:
                raise erro_http(409, "Relatório aberto em outro programa",
                                "Feche o relatório da contagem aberto em outro programa e clique de novo em "
                                "“Concluir”. As respostas já estão salvas.")
            except Exception as e:
                traceback.print_exc()
                raise erro_http(500, "Não foi possível gerar o relatório da contagem",
                                f"As respostas estão salvas, mas o relatório não foi gerado ({type(e).__name__}). "
                                "Tente de novo; se persistir, avise o responsável técnico.")
        out = resposta_contagem(pasta, st)
        out["pdf"] = pdf.name
        return out

    @app.get("/api/execucoes/{id_}/contagem/csv")
    def csv_contagem(id_: str):
        pasta = pasta_contagem(id_)
        with CT.trava(pasta):
            if not CT.carregar(pasta):
                raise erro_http(409, "A contagem ainda não foi iniciada")
            p = CT.gravar_csv(pasta)
        return FileResponse(p, filename=p.name, media_type="text/csv", headers={"Cache-Control": "no-store"})

    @app.get("/api/execucoes/{id_}/contagem/imagem/{nid}")
    def imagem_contagem(id_: str, nid: str, ctx: int = 0):
        pasta = pasta_contagem(id_)
        try:
            jpg = CT.recorte(pasta, cfg, nid, bool(ctx))
        except KeyError:
            raise HTTPException(404)
        return Response(jpg, media_type="image/jpeg", headers={"Cache-Control": "private, max-age=3600"})

    @app.get("/execucoes/{id_}/arquivos/{nome}")
    def arquivo(id_: str, nome: str):
        if id_ not in ex.estados or not ARQUIVO_OK.fullmatch(nome):
            raise HTTPException(404)
        p = ex.pasta / id_ / nome
        if not p.is_file() and nome.startswith("relatorio_") and nome.endswith(".pdf"):
            try:                                            # PDF que faltou: refaz agora
                from . import relatorio
                p = relatorio.gerar(ex.pasta / id_)
            except Exception:
                raise HTTPException(404)
        if not p.is_file():
            raise HTTPException(404)
        return FileResponse(p, headers={"Cache-Control": "no-store"})

    return app


def main():
    ap = argparse.ArgumentParser(prog="python -m ferramenta.app")
    ap.add_argument("--porta", type=int, default=8765)
    ap.add_argument("--config", help="config.yaml alternativo")
    ap.add_argument("--execucoes", help="pasta das análises (sobrepõe a do config.yaml)")
    ap.add_argument("--sem-navegador", action="store_true", help="não abre o navegador")
    args = ap.parse_args()
    url = f"http://127.0.0.1:{args.porta}/"

    # a porta é reservada antes de qualquer coisa: uma segunda abertura não toca no estado
    # das análises da primeira (antes, marcava como "interrompida" a análise em andamento)
    sock = sistema.reservar_porta(args.porta)
    if sock is None:
        if sistema.e_a_ferramenta(args.porta):
            print("A ferramenta já está aberta em outra janela." +
                  ("" if args.sem_navegador else " Abrindo o navegador."))
            if not args.sem_navegador:
                import webbrowser
                webbrowser.open(url)
            return 0
        print(f"A porta {args.porta} está ocupada por outro programa. Feche-o ou use --porta com outro número.")
        return 1

    warnings.filterwarnings("ignore")
    os.environ.setdefault("WANDB_SILENT", "true")
    logging.getLogger("uvicorn.error").setLevel(logging.WARNING)
    cfg = K.carregar_config(args.config)
    if args.execucoes:
        cfg["pasta_execucoes"] = str(Path(args.execucoes).resolve())
    import uvicorn
    app = criar_app(cfg)
    marca = os.environ.get("FERRAMENTA_MARCA")     # o .bat distingue "não abriu" de "foi encerrada"
    if marca:
        try:
            Path(marca).write_text("aberta", encoding="utf-8")
        except OSError:
            pass
    print(f"Contagem de núcleos — versão {__version__}\n"
          f"A ferramenta está aberta no navegador: {url}\n"
          "Não feche esta janela durante uma análise. Para encerrar a ferramenta, feche esta janela.\n"
          f"Resultados em: {cfg['pasta_execucoes']}\n", flush=True)
    if not args.sem_navegador:
        import webbrowser
        threading.Timer(1.0, lambda: webbrowser.open(url)).start()
    servidor = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=args.porta, log_level="warning"))
    servidor.run(sockets=[sock])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
