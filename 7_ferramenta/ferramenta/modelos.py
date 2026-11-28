"""Modelos de segmentação. Cada um recebe uma região RGB na resolução da lâmina e devolve
os núcleos nela: contorno (x, y em pixels da região), vetor de probabilidades de classe
(ou None) e o tipo pelo voto do repositório (ou None).

    unet      U-Net++ do pré-anotador (2_preanotador/02b_preanotar_unet.py)
    cellvit   CellViT ou NuLite, pelo código de inferência do próprio repositório
    nulite    (5_estagio_a_zero_shot/10_inferir_cellvit.py)

Cada modelo cuida da sua resolução: amplia ou reduz a região para `mpp_entrada` e
devolve os contornos na resolução da região.
"""

import importlib
import logging
import math
import sys
import time
import types
from pathlib import Path

import cv2
import numpy as np
import torch

from .mensagens import ModeloIndisponivel, SemGPU

TOLERANCIA_ESCALA = 0.01        # 0,2505 -> 0,25 µm/px entra sem reamostragem (docs/DESENHO.md)

_cache = {"nome": None, "modelo": None}


def carregar(nome, catalogo, cfg):
    """Modelo `nome` do catálogo, mantido em memória entre execuções."""
    if _cache["nome"] == nome:
        return _cache["modelo"]
    liberar()
    if nome not in catalogo:
        raise ModeloIndisponivel(f"modelo desconhecido: {nome}. Disponíveis: {', '.join(catalogo)}")
    spec = catalogo[nome]
    if not Path(spec["checkpoint"]).is_file():
        raise ModeloIndisponivel(f"checkpoint não encontrado: {spec['checkpoint']}")
    try:
        if spec["familia"] == "unet":
            modelo = UNet(nome, spec, cfg)
        elif spec["familia"] in ("cellvit", "nulite"):
            modelo = CellViT(nome, spec, cfg)
        else:
            raise ModeloIndisponivel(f"família desconhecida: {spec['familia']}")
    except (ModeloIndisponivel, SemGPU):
        raise
    except Exception as e:                      # arquivo do modelo corrompido ou incompatível
        if "out of memory" in str(e).lower() or isinstance(e, MemoryError):
            raise
        raise ModeloIndisponivel(f"falha ao carregar {Path(spec['checkpoint']).name}: "
                                 f"{type(e).__name__}: {e}") from e
    _cache.update(nome=nome, modelo=modelo)
    return modelo


def liberar():
    _cache.update(nome=None, modelo=None)
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def dispositivo(cfg):
    pedido = cfg.get("dispositivo", "auto")
    if pedido == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    return pedido


def com_retentativa(fn, tentativas=8):
    """Repete `fn` quando a GPU fica sem memória (outro processo pode estar usando)."""
    for k in range(tentativas):
        try:
            return fn()
        except RuntimeError as e:
            if "out of memory" not in str(e) or k == tentativas - 1:
                raise
            torch.cuda.empty_cache()
            time.sleep(5)


def _redimensionar(img, fator):
    h, w = img.shape[:2]
    interp = cv2.INTER_AREA if fator < 1 else cv2.INTER_CUBIC
    return cv2.resize(img, (max(1, round(w * fator)), max(1, round(h * fator))), interpolation=interp)


# ---------------------------------------------------------------------------- U-Net++
MEAN = np.array([0.485, 0.456, 0.406], np.float32)     # ImageNet, como no treino
STD = np.array([0.229, 0.224, 0.225], np.float32)


def od_vermelho(rgb):
    """Densidade óptica do canal vermelho (Beer-Lambert, I0 = 255), como em masklib.rgb_to_od."""
    return -np.log10(np.clip(rgb[..., 0].astype(np.float32) / 255.0, 1e-3, 1.0))


class UNet:
    """Segmentação semântica -> instâncias por componentes conexos -> filtros do pré-anotador."""

    familia = "unet"

    def __init__(self, nome, spec, cfg):
        import segmentation_models_pytorch as smp
        self.nome, self.mpp, self.classes = nome, spec["mpp_entrada"], None
        self.p, self.avisos = cfg["unet"], []
        self.dev = dispositivo(cfg)
        ck = torch.load(spec["checkpoint"], map_location="cpu")
        rede = getattr(smp, ck.get("arch", "UnetPlusPlus"))(
            encoder_name=ck.get("encoder_name", "efficientnet-b1"), encoder_weights=None,
            in_channels=ck.get("in_channels", 3), classes=ck.get("classes", 1))
        rede.load_state_dict(ck.get("model_state_dict", ck), strict=True)
        self.rede = rede.to(self.dev).eval()
        self.info = {"arquitetura": f"{ck.get('arch')} / {ck.get('encoder_name')}",
                     "epoca": ck.get("epoch"),
                     "dispositivo": torch.cuda.get_device_name(0) if self.dev == "cuda" else "CPU"}

    def _probabilidade(self, rgb):
        """Janela deslizante com média nas sobreposições (02b: probabilidade)."""
        jan, passo, lote = self.p["janela"], self.p["passo"], self.p["lote"]
        H0, W0 = rgb.shape[:2]
        if H0 < jan or W0 < jan:                       # imagem menor que a janela
            tela = np.full((max(H0, jan), max(W0, jan), 3), 255, np.uint8)
            tela[:H0, :W0] = rgb
            rgb = tela
        H, W = rgb.shape[:2]
        soma = np.zeros((H, W), np.float32)
        cont = np.zeros((H, W), np.float32)
        ys = list(range(0, H - jan + 1, passo))
        xs = list(range(0, W - jan + 1, passo))
        if ys[-1] + jan < H:
            ys.append(H - jan)
        if xs[-1] + jan < W:
            xs.append(W - jan)
        coords = [(y, x) for y in ys for x in xs]
        norm = (rgb.astype(np.float32) / 255.0 - MEAN) / STD
        for i in range(0, len(coords), lote):
            bloco = coords[i:i + lote]
            x = torch.from_numpy(np.stack([norm[y:y + jan, x:x + jan] for y, x in bloco])).permute(0, 3, 1, 2)

            def passada():
                with torch.no_grad():
                    return torch.sigmoid(self.rede(x.to(self.dev))).squeeze(1).cpu().numpy()
            for (y, x0), pr in zip(bloco, com_retentativa(passada)):
                soma[y:y + jan, x0:x0 + jan] += pr
                cont[y:y + jan, x0:x0 + jan] += 1
        return (soma / np.maximum(cont, 1e-6))[:H0, :W0]

    def segmentar(self, rgb, mpp):
        from skimage import measure, morphology
        p = self.p
        escala = mpp / self.mpp
        if abs(escala - 1) > TOLERANCIA_ESCALA:       # 5L: 0,2505 / 0,136905 = 1,83
            prob = self._probabilidade(_redimensionar(rgb, escala))
            prob = cv2.resize(prob, (rgb.shape[1], rgb.shape[0]), interpolation=cv2.INTER_LINEAR)
        else:
            prob = self._probabilidade(rgb)

        # 02b: instancias (sem watershed), filtrar_sem_citoplasma, filtrar_morfometria
        binm = morphology.remove_small_objects(prob >= p["limiar"], p["area_min_um2"] / mpp ** 2)
        nuc = measure.label(binm)
        od = od_vermelho(rgb)
        corado = od > 0.15
        desnudo_px = math.pi * (p["desnudo_um"] / mpp / 2) ** 2
        H, W = nuc.shape
        saida = []
        for pr in measure.regionprops(nuc):
            y0, x0, y1, x1 = pr.bbox
            if p["citoplasma_min"] > 0 and pr.area < desnudo_px:
                raio = math.sqrt(pr.area / math.pi)
                pad = max(3, int(raio * 1.5)) + 2
                ya, xa, yb, xb = max(y0 - pad, 0), max(x0 - pad, 0), min(y1 + pad, H), min(x1 + pad, W)
                m = nuc[ya:yb, xa:xb] == pr.label
                anel = morphology.binary_dilation(m, morphology.disk(max(2, int(raio * 1.5)))) & ~m
                if anel.any() and corado[ya:yb, xa:xb][anel].mean() < p["citoplasma_min"]:
                    continue
            per = pr.perimeter if pr.perimeter > 0 else 1.0
            if min(1.0, 4 * math.pi * pr.area / per ** 2) < p["circularidade_min"]:
                continue
            if od[y0:y1, x0:x1][pr.image].mean() < p["od_min"]:
                continue
            cnts, _ = cv2.findContours(pr.image.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            c = max(cnts, key=cv2.contourArea).reshape(-1, 2)
            if len(c) >= 3:
                saida.append({"contorno": (c + [x0, y0]).astype(np.float32), "probs": None, "tipo": None})
        return saida


# ----------------------------------------------------------------- CellViT / NuLite
TILE, SOBREPOSICAO = 1024, 64          # process_wsi do repositório: patch_size e overlap
PASSO = TILE - SOBREPOSICAO            # 960
INICIO = -SOBREPOSICAO // 2            # -32
MODULOS = {"cellvit": "cell_segmentation.inference.cell_detection",
           "nulite": "nuclei_detection.inference.nuclei_detection"}


def _importar_repo(repo, familia):
    """Importa o módulo de inferência do repositório (10_inferir_cellvit.importar_repo).

    CellViT e NuLite têm pacotes com o mesmo nome (models, utils...): ao trocar de
    repositório no mesmo processo, os módulos do outro saem do sys.modules.
    """
    import pandas as pd
    repo = str(Path(repo).resolve())
    outros = [r for r in _importar_repo.carregados if r != repo]
    for nome, mod in list(sys.modules.items()):
        arq = getattr(mod, "__file__", None) or ""
        if arq and any(arq.startswith(r) for r in outros):
            del sys.modules[nome]
    # o módulo de inferência também põe subpastas do repositório no sys.path
    sys.path[:] = [p for p in sys.path if not (p and any(str(Path(p).resolve()).startswith(r) for r in outros))]
    pandarallel = types.ModuleType("pandarallel")      # não roda no Windows nativo
    pandarallel.pandarallel = types.SimpleNamespace(initialize=lambda **k: None)
    sys.modules["pandarallel"] = pandarallel
    pd.DataFrame.parallel_apply = pd.DataFrame.apply
    sys.path.insert(0, repo)
    _importar_repo.carregados.add(repo)
    modulo = MODULOS[familia]
    if not (Path(repo) / (modulo.replace(".", "/") + ".py")).exists():
        raise ModeloIndisponivel(f"{repo} não tem {modulo}: não parece o repositório do {familia}")
    return importlib.import_module(modulo)


_importar_repo.carregados = set()


def _conf(conf, secao, chave, padrao):
    """Valor da configuração gravada no checkpoint, achatada ("data.num_nuclei_classes") ou não."""
    if f"{secao}.{chave}" in conf:
        return conf[f"{secao}.{chave}"]
    return (conf.get(secao) or {}).get(chave, padrao)


def _cortar(img, tile=TILE):
    """[(linha, coluna, janela, (dy, dx))]. Até `tile` px: uma janela, completada com branco.
    Maior: janelas de `tile` com sobreposição de 64 px, a primeira em -32, como a extração
    de WSI do repositório (10_inferir_cellvit.cortar_tiles, com tile 1024 e passo 960)."""
    h, w = img.shape[:2]
    if h <= tile and w <= tile:
        tela = np.full((tile, tile, 3), 255, np.uint8)
        tela[:h, :w] = img
        return [(0, 0, tela, (0, 0))]
    passo = tile - SOBREPOSICAO
    nl, nc = math.ceil(h / passo), math.ceil(w / passo)
    tela = np.full(((nl - 1) * passo + tile, (nc - 1) * passo + tile, 3), 255, np.uint8)
    tela[-INICIO:-INICIO + h, -INICIO:-INICIO + w] = img
    return [(r, c, np.ascontiguousarray(tela[r * passo:r * passo + tile, c * passo:c * passo + tile]),
             (r * passo + INICIO, c * passo + INICIO)) for r in range(nl) for c in range(nc)]


def _media_no_nucleo(P, contorno):
    """Média do softmax de classe (C, H, W) nos pixels do núcleo (contorno no quadro do tile)."""
    pts = np.round(contorno).astype(np.int32)
    x0, y0 = np.maximum(pts.min(axis=0), 0)
    x1, y1 = np.minimum(pts.max(axis=0) + 1, [P.shape[2], P.shape[1]])
    if x1 <= x0 or y1 <= y0:
        return None
    m = np.zeros((y1 - y0, x1 - x0), np.uint8)
    cv2.fillPoly(m, [pts - [x0, y0]], 1)
    if not m.any():
        return None
    return P[:, y0:y1, x0:x1][:, m.astype(bool)].mean(axis=1)


class CellViT:
    """CellViT/NuLite pelo código do repositório, com fusão das células da emenda."""

    def __init__(self, nome, spec, cfg):
        self.nome, self.familia, self.mpp = nome, spec["familia"], spec["mpp_entrada"]
        if not torch.cuda.is_available():
            raise SemGPU("o CellViT/NuLite precisa de GPU com CUDA (o código do repositório "
                         "fixa o dispositivo cuda)")
        repo = cfg["repos"].get(self.familia)
        if not repo:
            raise ModeloIndisponivel(f"caminho do repositório do {self.familia} não configurado "
                                     f"(repos.{self.familia})")
        self.cd = _importar_repo(repo, self.familia)
        load = torch.load                       # torch >= 2.6: o checkpoint precisa de weights_only=False
        lido = {}

        def carregar_e_guardar(*a, **k):
            obj = load(*a, **{"weights_only": False, **k})
            if isinstance(obj, dict) and "config" in obj:
                lido["config"] = obj["config"]
            return obj

        torch.load = carregar_e_guardar
        restaurar = []
        if self.familia == "nulite":
            # O NuLite do repositório monta a rede com 6 tipos de núcleo e 19 tecidos fixos
            # (PanNuke). Um modelo ajustado tem outros números, gravados no próprio checkpoint;
            # é o que o 6_estagio_b_ajuste_fino/inferir_teste.py usa (classe Modelo).
            nulite_orig = self.cd.NuLite

            def nulite_do_checkpoint(num_nuclei_classes, num_tissue_classes, **kw):
                conf = lido.get("config") or {}
                return nulite_orig(num_nuclei_classes=int(_conf(conf, "data", "num_nuclei_classes", num_nuclei_classes)),
                                   num_tissue_classes=int(_conf(conf, "data", "num_tissue_classes", num_tissue_classes)),
                                   **kw)

            self.cd.NuLite = nulite_do_checkpoint
            restaurar.append(lambda: setattr(self.cd, "NuLite", nulite_orig))
            # O construtor também pede ao timm os pesos ImageNet (download do Hugging Face),
            # que o checkpoint sobrescreve em seguida; sem internet, falharia.
            import timm
            criar = timm.create_model
            timm.create_model = lambda *a, **k: criar(*a, **{**k, "pretrained": False})
            restaurar.append(lambda: setattr(timm, "create_model", criar))
        try:
            self.inf = self.cd.CellSegmentationInference(model_path=spec["checkpoint"], gpu=0)
        except KeyError as e:
            raise ModeloIndisponivel(f"o checkpoint {Path(spec['checkpoint']).name} não está no formato nativo "
                                     f"do repositório (falta a chave {e}); esperado: arch, config e "
                                     "model_state_dict") from e
        finally:
            torch.load = load
            for r in restaurar:
                r()
        if not hasattr(self.inf, "mixed_precision"):
            self.inf.mixed_precision = True     # NuLite: o process_wsi roda sempre em fp16
        if cfg["cellvit"].get("forcar_precisao_mista"):
            self.inf.mixed_precision = True     # = --enforce_amp do CLI do repositório
        self.tile = int(spec.get("janela_px") or cfg["cellvit"].get("janela_px", TILE))
        self.avisos = []
        self.inf.logger.setLevel(logging.WARNING)
        conf = self.inf.run_conf
        n_classes = conf["data"]["num_nuclei_classes"]
        self.classes = None if spec.get("zero_shot") else spec["classes"]
        if self.classes and len(self.classes) != n_classes:
            raise ModeloIndisponivel(f"o meta.json lista {len(self.classes)} classes e o checkpoint tem "
                                     f"{n_classes} saídas no ramo de classe")
        self.lote = max(1, int(cfg["cellvit"]["janelas_por_lote"]))
        self.descartar_fundo = bool(cfg["cellvit"]["descartar_tipo_fundo"]) and self.classes is not None
        self.info = {"arquitetura": f"{self.inf.model.__class__.__name__} "
                                    f"({conf['model'].get('backbone', '?')})",
                     "classes_no_checkpoint": n_classes,
                     "janela_px": self.tile,
                     "dispositivo": torch.cuda.get_device_name(0)}
        self.info["precisao_mista"] = bool(self.inf.mixed_precision)

    def _passada(self, tiles):
        x = torch.stack([self.inf.inference_transforms(t) for _, _, t, _ in tiles]).to(self.inf.device)

        def rodar():
            with torch.no_grad():
                if self.inf.mixed_precision:
                    with torch.autocast(device_type="cuda", dtype=torch.float16):
                        pred = self.inf.model.forward(x, retrieve_tokens=True)
                    if torch.isnan(pred["nuclei_binary_map"]).any():
                        # GTX 16xx: fp16 dá NaN; refaz em fp32 e desliga a precisão mista
                        self.inf.mixed_precision = False
                        self.info["precisao_mista"] = False
                        self.avisos.append("fp16 deu NaN nesta GPU; inferência refeita e mantida em fp32")
                        pred = self.inf.model.forward(x, retrieve_tokens=True)
                else:
                    pred = self.inf.model.forward(x, retrieve_tokens=True)
                inst, _ = self.inf.get_cell_predictions_with_tokens(pred, magnification=40)
                # get_cell_predictions_with_tokens deixa o softmax em pred["nuclei_type_map"]
                tipos = pred["nuclei_type_map"].float().cpu().numpy() if self.classes else None
                return inst, tipos
        return com_retentativa(rodar)

    def segmentar(self, rgb, mpp):
        fator = mpp / self.mpp                  # pixel da região -> pixel do modelo
        if abs(fator - 1) > TOLERANCIA_ESCALA:
            img = _redimensionar(rgb, fator)
        else:
            img, fator = rgb, 1.0
        T = self.tile
        tiles = _cortar(img, T)
        cd, celulas = self.cd, []
        for i in range(0, len(tiles), self.lote):
            bloco = tiles[i:i + self.lote]
            instancias, tipos = self._passada(bloco)
            for k, ((r, c, _, desl), inst) in enumerate(zip(bloco, instancias)):
                desl = np.array(desl)                                     # (y, x)
                for cel in inst.values():
                    d = {"bbox": (cel["bbox"] + desl).tolist(),
                         "centroid": (cel["centroid"] + desl[::-1]).tolist(),
                         "contour": (cel["contour"] + desl[::-1]).tolist(),
                         "type_prob": cel["type_prob"], "type": cel["type"],
                         "patch_coordinates": [r, c],
                         "cell_status": cd.get_cell_position_marging(cel["bbox"], T, SOBREPOSICAO),
                         "offset_global": desl.tolist(),
                         "probs": _media_no_nucleo(tipos[k], cel["contour"]) if tipos is not None else None}
                    if np.max(cel["bbox"]) == T or np.min(cel["bbox"]) == 0:
                        pos = cd.get_cell_position(cel["bbox"], T)
                        d["edge_position"] = True
                        d["edge_information"] = {"position": pos, "edge_patches": cd.get_edge_patch(pos, r, c)}
                    else:
                        d["edge_position"] = False
                    celulas.append(d)
        if len(tiles) > 1 and celulas:         # fusão de borda do repositório
            celulas = [celulas[i] for i in self.inf.post_process_edge_cells(cell_list=celulas)]
        saida = []
        for cel in celulas:
            if self.descartar_fundo and cel["type"] == 0:
                continue
            probs = cel["probs"]
            if self.classes and probs is None:       # contorno degenerado: fica o voto do repositório
                probs = np.eye(len(self.classes))[cel["type"]]
            saida.append({"contorno": np.asarray(cel["contour"], np.float32) / fator,
                          "probs": probs, "tipo": cel["type"]})
        return saida
