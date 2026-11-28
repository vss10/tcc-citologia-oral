"""
treinar.py — ajuste fino do CellViT (SAM-H ou 256) ou do NuLite a partir dos pesos da
PanNuke, nos dados do preparar_dados.py. Um lancador para as duas familias.

Como o repositorio treina (e por que este arquivo existe)
    CellViT: python cell_segmentation/run_cellvit.py --config <yaml> -> ExperimentCellVitPanNuke
    (cell_segmentation/experiments/experiment_cellvit_pannuke.py) -> CellViTTrainer.fit.
    NuLite: python train_nulite.py --config <yaml> -> ExperimentNuLitePanNuke -> NuLiteTrainer
    (copia do CellViT sem wandb e sem metricas de segmentacao no treino).
    Chamar esses scripts direto nao serve aqui:
      - model.pretrained carrega o checkpoint com load_state_dict(strict=True) sobre o
        state_dict inteiro do arquivo: falha com outro numero de classes (6 -> 9 nucleos,
        19 -> 1 tecido) e falha com o arquivo da PanNuke, que guarda o state_dict dentro de
        "model_state_dict". O NuLite nem le model.pretrained.
      - o CellViT inicia o wandb com start_method="fork" (nao existe no Windows) e o grava em
        todo checkpoint; o NuLite grava checkpoint sem "config", e a inferencia dele fixa 6/19
        classes no codigo.
      - num_workers=16 fixo no codigo; o CellViTTrainer pos-processa (watershed na CPU) cada
        lote de TREINO so para metricas de log; parada antecipada pelo bPQ medio por recorte
        (CellViT, recorte vazio vale 0 e falso positivo nao pesa) ou pela perda (NuLite).
    Entao este arquivo usa do repositorio: o modelo, as perdas (get_loss_fn), os aumentos
    (get_transforms), o PanNukeDataset (get_datasets), otimizador e agendador
    (get_optimizer/get_scheduler), unpack_masks e calculate_loss do trainer. Troca: a carga
    dos pesos (casa por nome e forma; so a ultima camada do ramo NC e a cabeca de tecido
    nascem do zero), o laco de treino (acumulacao, fp16, sem pos-processamento no treino), a
    validacao (metricas agregadas, abaixo), a parada antecipada, o checkpoint (formato nativo
    + "config", lido pela inferencia do proprio repositorio) e o log (arquivo + CSV, sem
    wandb: um modulo vazio entra no lugar dele). Nenhum arquivo do repositorio e alterado.

Validacao e escolha da epoca
    A cada epoca, nos recortes do fold1: pos-processamento do repositorio
    (calculate_instance_map, magnificacao 40), classe de cada instancia pela regra da
    ferramenta (igual ao inferir_teste.py): media do softmax do ramo NC na instancia; se o
    argmax com o fundo e o fundo, a instancia sai; senao classe = argmax sem o fundo.
    Pareamento IoU > 0,5 (igual ao 09). Metrica de selecao (configs/*.yaml, metrica_selecao): mPQ+ = media, nas classes
    com >= 10 instancias na validacao, do PQ da classe agregado em todos os recortes (CoNIC
    2022; falso positivo em recorte vazio conta). Tambem vao para o CSV: bPQ e F1 de deteccao
    agregados, PQ por classe, acuracia e F1-macro nos pares.

Saida (--saida/<nome>):  <nome> = <pasta dos dados>_<modelo>, ex. c1_cellvit_sam_h
    checkpoints/model_best.pth      formato do repositorio (arch, model_state_dict, config)
    checkpoints/latest_checkpoint.pth   + otimizador etc., para retomar
    meta.json   config.yaml   treino.log   epocas.csv

Uso:
    python treinar.py --modelo cellvit_sam_h --repo C:\\TCC\\repos\\CellViT \\
        --pesos C:\\TCC\\pesos\\CellViT-SAM-H-x40.pth \\
        --dados C:\\TCC\\dados\\treino_pannuke\\c1 --saida C:\\TCC\\resultados\\treino
    ... --retomar          continua de checkpoints/latest_checkpoint.pth
    ... --max-iter 30 --epocas 2   teste rapido
"""

import argparse
import contextlib
import copy
import csv
import json
import logging
import math
import os
import platform
import random
import sys
import time
import types
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import yaml

AQUI = Path(__file__).resolve().parent
sys.path.insert(0, str(AQUI))
import comum_treino as ct  # noqa: E402
import metricas_inst as mi  # noqa: E402


# ---------------------------------------------------------------- substitutos
# Rodam no import: os workers do DataLoader no Windows (spawn) reimportam este arquivo.
def instalar_substitutos():
    import pandas as pd

    # pandarallel nao roda no Windows nativo; o unico uso e parallel_apply
    if "pandarallel" not in sys.modules:
        m = types.ModuleType("pandarallel")
        m.pandarallel = types.SimpleNamespace(initialize=lambda **k: None)
        sys.modules["pandarallel"] = m
    if not hasattr(pd.DataFrame, "parallel_apply"):
        pd.DataFrame.parallel_apply = pd.DataFrame.apply

    # wandb vazio: nada sai da maquina, nada de fork
    if not getattr(sys.modules.get("wandb"), "_substituto_tcc", False):
        class _Cfg(dict):
            def update(self, d=None, allow_val_change=False, **k):
                if d:
                    dict.update(self, d)

        w = types.ModuleType("wandb")
        w._substituto_tcc = True
        w.config = _Cfg()
        w.run = types.SimpleNamespace(id="offline", name="offline", sweep_id=None, summary={})
        w.log = lambda *a, **k: None
        w.init = lambda *a, **k: w.run
        w.finish = lambda *a, **k: None
        w.Settings = lambda *a, **k: None
        w.sweep = w.agent = lambda *a, **k: None
        w.Image = lambda *a, **k: None
        sdk, lib, runid = (types.ModuleType(n) for n in ("wandb.sdk", "wandb.sdk.lib",
                                                          "wandb.sdk.lib.runid"))
        runid.generate_id = lambda *a, **k: "offline"
        w.sdk, sdk.lib, lib.runid = sdk, lib, runid
        sys.modules.update({"wandb": w, "wandb.sdk": sdk, "wandb.sdk.lib": lib,
                            "wandb.sdk.lib.runid": runid})

    # torch >= 2.6 carrega com weights_only=True por padrao; os checkpoints precisam de False
    if not getattr(torch.load, "_substituto_tcc", False):
        _load = torch.load

        def _load_compat(*a, **k):
            k.setdefault("weights_only", False)
            return _load(*a, **k)

        _load_compat._substituto_tcc = True
        torch.load = _load_compat

    # o NuLite importa LRScheduler (torch >= 2.0); no torch 1.13 do notebook e _LRScheduler
    import torch.optim.lr_scheduler as lrs
    if not hasattr(lrs, "LRScheduler"):
        lrs.LRScheduler = lrs._LRScheduler


instalar_substitutos()


@contextlib.contextmanager
def sem_imagenet():
    """O NuLite chama timm.create_model(..., pretrained=True) no construtor e baixa os pesos
    ImageNet do Hugging Face; aqui o checkpoint da PanNuke sobrescreve tudo logo depois, entao
    a arquitetura e criada sem baixar nada."""
    import timm
    orig = timm.create_model

    def sem(*a, **k):
        k["pretrained"] = False
        return orig(*a, **k)

    timm.create_model = sem
    try:
        yield
    finally:
        timm.create_model = orig


def importar_repo(repo, familia):
    repo = Path(repo).resolve()
    sys.path.insert(0, str(repo))
    m = types.SimpleNamespace()
    if familia == "cellvit":
        if not (repo / "cell_segmentation").is_dir():
            sys.exit(f"PARE: {repo} nao parece o repositorio do CellViT")
        from cell_segmentation.experiments.experiment_cellvit_pannuke import ExperimentCellVitPanNuke
        from cell_segmentation.trainer.trainer_cellvit import CellViTTrainer
        from models.segmentation.cell_segmentation import cellvit as mod_modelo
        from utils.tools import flatten_dict, unflatten_dict
        m.Experimento, m.Trainer = ExperimentCellVitPanNuke, CellViTTrainer
        m.Storage = mod_modelo.DataclassHVStorage
        m.CellViTSAM, m.CellViT256 = mod_modelo.CellViTSAM, mod_modelo.CellViT256
    else:
        if not (repo / "nuclei_detection").is_dir():
            sys.exit(f"PARE: {repo} nao parece o repositorio do NuLite")
        from nuclei_detection.experiments.experiment_nulite_pannuke import ExperimentNuLitePanNuke
        from nuclei_detection.training.nulite_trainer import NuLiteTrainer
        from models.nulite import NuLite
        from utils.tools import DataclassHVStorage, flatten_dict, unflatten_dict
        m.Experimento, m.Trainer, m.NuLite = ExperimentNuLitePanNuke, NuLiteTrainer, NuLite
        m.Storage = DataclassHVStorage
    m.flatten_dict, m.unflatten_dict = flatten_dict, unflatten_dict
    m.repo = repo
    return m


def commit_do_repo(repo):
    git = Path(repo) / ".git"
    try:
        head = (git / "HEAD").read_text().strip()
        if not head.startswith("ref:"):
            return head
        ref = head.split(" ", 1)[1]
        if (git / ref).exists():
            return (git / ref).read_text().strip()
        for linha in (git / "packed-refs").read_text().splitlines():
            if linha.endswith(" " + ref):
                return linha.split()[0]
    except OSError:
        pass
    return "?"


# ---------------------------------------------------------------- modelo
def construir_modelo(familia, mods, conf, pesos, log):
    """Modelo com as classes do TCC, carregando do checkpoint da PanNuke tudo o que casa
    por nome e forma. So pode sobrar sem peso: a ultima camada do ramo NC e a cabeca de
    tecido (ou o ramo NC inteiro com reinit_ramo_nc). Qualquer outra diferenca para."""
    tcc = conf["treino_tcc"]
    ck = torch.load(pesos, map_location="cpu")
    sd = ck.get("model_state_dict", ck)
    ck_conf = mods.unflatten_dict(ck["config"], ".") if "config" in ck else {}
    bb_ck = (ck_conf.get("model") or {}).get("backbone")
    bb = conf["model"]["backbone"]
    if bb_ck and str(bb_ck).lower() != str(bb).lower():
        sys.exit(f"PARE: {Path(pesos).name} tem backbone {bb_ck}, a config pede {bb}")
    nc, nt = conf["data"]["num_nuclei_classes"], conf["data"]["num_tissue_classes"]
    tr = conf["training"]
    if familia == "cellvit":
        if str(bb).upper().startswith("SAM"):
            model = mods.CellViTSAM(model_path=None, num_nuclei_classes=nc, num_tissue_classes=nt,
                                    vit_structure=bb, drop_rate=tr.get("drop_rate", 0))
            cab_tecido = "classifier_head."
        elif str(bb).lower() == "vit256":
            model = mods.CellViT256(model256_path=None, num_nuclei_classes=nc, num_tissue_classes=nt,
                                    drop_rate=tr.get("drop_rate", 0),
                                    attn_drop_rate=tr.get("attn_drop_rate", 0),
                                    drop_path_rate=tr.get("drop_path_rate", 0))
            cab_tecido = "encoder.head."
        else:
            sys.exit(f"PARE: backbone {bb} nao previsto (use SAM-H ou ViT256)")
        ramo_nc, cab_nc = "nuclei_type_maps_decoder.", "nuclei_type_maps_decoder.decoder0_header.2."
    else:
        with sem_imagenet():
            model = mods.NuLite(num_nuclei_classes=nc, num_tissue_classes=nt, vit_structure=bb,
                                drop_rate=tr.get("drop_rate", 0))
        ramo_nc, cab_nc, cab_tecido = "tp_head.", "tp_head.1.", "classifier_head."
    reinit = bool(tcc.get("reinit_ramo_nc", False))

    alvo = model.state_dict()
    carregar, inesperadas = {}, []
    for k, v in sd.items():
        if k not in alvo:
            inesperadas.append(k)
        elif reinit and k.startswith(ramo_nc):
            continue
        elif alvo[k].shape == v.shape:
            carregar[k] = v
    faltam = [k for k in alvo if k not in carregar]
    permitido = (lambda k: k.startswith(cab_nc) or k.startswith(cab_tecido)
                 or (reinit and k.startswith(ramo_nc)))
    ruins = [k for k in faltam if not permitido(k)]
    if inesperadas or ruins:
        sys.exit(f"PARE: o checkpoint nao corresponde ao modelo. Chaves do arquivo sem lugar no "
                 f"modelo: {inesperadas[:5]} ({len(inesperadas)}); chaves do modelo sem peso fora das "
                 f"cabecas: {ruins[:5]} ({len(ruins)})")
    res = model.load_state_dict(carregar, strict=False)
    assert not res.unexpected_keys
    log.info(f"pesos de {Path(pesos).name}: {len(carregar)} de {len(alvo)} tensores carregados; "
             f"do zero ({len(faltam)}): {faltam}")

    if tcc.get("congelar_encoder", False):
        if hasattr(model, "freeze_encoder"):
            model.freeze_encoder()
        else:
            for p in model.encoder.parameters():
                p.requires_grad = False
    n_tot = sum(p.numel() for p in model.parameters())
    n_trein = sum(p.numel() for p in model.parameters() if p.requires_grad)
    log.info(f"{type(model).__name__} {bb}: {n_tot / 1e6:.1f} M parametros, {n_trein / 1e6:.1f} M "
             f"treinaveis (encoder {'congelado' if tcc.get('congelar_encoder') else 'treinavel'})")
    return model, dict(carregados=len(carregar), do_zero=faltam, parametros_m=round(n_tot / 1e6, 2),
                       treinaveis_m=round(n_trein / 1e6, 2), arch_partida=ck.get("arch"))


def pesos_de_classe(contagens, cl, tcc):
    """w_c = min(sqrt(n_maior / n_c), max) nas classes de nucleo do fold de treino (contagem
    de nucleos nos campos); classe sem exemplo e fundo: 1. Normalizado para media 1."""
    n = contagens["folds"]["fold0"]["nucleos_por_classe"]
    ids = sorted(cl["ids"])
    maior = max(n.get(cl["ids"][i], 0) for i in ids if i > 0)
    wmax = float(tcc.get("peso_classe_max", 10))
    w = []
    for i in ids:
        c = n.get(cl["ids"][i], 0) if i > 0 else 0
        w.append(min(math.sqrt(maior / c), wmax) if c > 0 else 1.0)
    w = np.array(w)
    w = w * len(w) / w.sum()
    return [round(float(x), 4) for x in w]


# ---------------------------------------------------------------- treino
def criar_scaler(ativo):
    if hasattr(torch, "amp") and hasattr(torch.amp, "GradScaler"):
        try:
            return torch.amp.GradScaler("cuda", enabled=ativo)
        except TypeError:
            pass
    return torch.cuda.amp.GradScaler(enabled=ativo)


class Parada:
    """parada antecipada maximizando a metrica (nan conta como pior)"""

    def __init__(self, paciencia):
        self.paciencia = paciencia
        self.melhor = None
        self.melhor_epoca = None
        self.contador = 0
        self.parar = False

    def __call__(self, valor, epoca):
        v = -math.inf if valor is None or (isinstance(valor, float) and math.isnan(valor)) else valor
        if self.melhor is None or v > self.melhor:
            self.melhor, self.melhor_epoca, self.contador = v, epoca, 0
            return True
        self.contador += 1
        self.parar = self.contador >= self.paciencia
        return False


def classe_trainer(Base, Storage):
    class TrainerTCC(Base):
        def configurar(self, amp, acum, cl, min_exemplos, log, dispositivo_cuda):
            self.amp = bool(amp and dispositivo_cuda)
            self.acum = max(1, int(acum))
            self.scaler = criar_scaler(self.amp)
            self.cl = cl
            self.min_exemplos = min_exemplos
            self.log = log
            self.cuda = dispositivo_cuda
            self.nomes = {i: c for i, c in cl["ids"].items()}
            self.id_na = cl["codigos"].get("NA")

        def autocast(self):
            return torch.autocast(device_type="cuda", dtype=torch.float16, enabled=self.amp)

        def _desempacotar(self, p):
            """softmax dos ramos NP e NC, sem pos-processamento (igual ao NuLiteTrainer)"""
            p["tissue_types"] = p["tissue_types"].to(self.device)
            p["nuclei_binary_map"] = F.softmax(p["nuclei_binary_map"], dim=1)
            p["nuclei_type_map"] = F.softmax(p["nuclei_type_map"], dim=1)
            return Storage(nuclei_binary_map=p["nuclei_binary_map"], hv_map=p["hv_map"],
                           nuclei_type_map=p["nuclei_type_map"], tissue_types=p["tissue_types"],
                           instance_map=None, instance_types=None, instance_types_nuclei=None,
                           batch_size=p["tissue_types"].shape[0],
                           regression_map=p.get("regression_map"),
                           num_nuclei_classes=self.num_classes)

        def unpack_masks(self, masks, tissue_types):
            """O unpack_masks do repositorio faz torch.squeeze no type_map e perde a dimensao do
            lote quando o lote tem 1 recorte (ultimo lote de uma epoca, ou --lote 1). Aqui o lote
            de 1 e duplicado, desempacotado pelo codigo do repositorio e cortado de volta."""
            if masks["nuclei_type_map"].shape[0] != 1:
                return super().unpack_masks(masks=masks, tissue_types=tissue_types)
            dup = {k: torch.cat([v, v]) for k, v in masks.items()}
            gt = super().unpack_masks(masks=dup, tissue_types=list(tissue_types) * 2)
            for k, v in list(vars(gt).items()):
                if torch.is_tensor(v) and v.dim() > 0 and v.shape[0] == 2:
                    setattr(gt, k, v[:1])
            gt.batch_size = 1
            return gt

        def _zerar_trackers(self):
            for m in self.loss_avg_tracker.values():
                m.reset()

        def passo(self, batch, i, n, atualizar=True):
            imgs = batch[0].to(self.device, non_blocking=True)
            with self.autocast():
                pred = self._desempacotar(self.model.forward(imgs))
                gt = self.unpack_masks(masks=batch[1], tissue_types=batch[2])
                perda = self.calculate_loss(pred, gt)
            self.scaler.scale(perda / self.acum).backward()
            if atualizar and ((i + 1) % self.acum == 0 or (i + 1) == n):
                self.scaler.step(self.optimizer)
                self.scaler.update()
                self.optimizer.zero_grad(set_to_none=True)
            return float(perda.detach())

        def epoca_treino(self, epoca, dl, max_iter=None, aviso_inicial=None):
            self.model.train()
            self._zerar_trackers()
            n = len(dl) if not max_iter else min(len(dl), max_iter)
            t0 = time.time()
            nao_finitos = 0
            self.optimizer.zero_grad(set_to_none=True)
            for i, batch in enumerate(dl):
                if i >= n:
                    break
                v = self.passo(batch, i, n)
                if not math.isfinite(v):
                    nao_finitos += 1
                    if nao_finitos == 1:
                        self.log.info(f"  AVISO: perda nao finita no lote {i + 1} (fp16 {self.amp})")
                    if nao_finitos >= 20:
                        raise RuntimeError(
                            "perda nao finita em 20 lotes. Com fp16 ligado, a GPU pode nao ter fp16 estavel "
                            "(acontece na GTX 1650; na RTX 4070 Ti SUPER nao deve): rode de novo com --fp32 "
                            "(mais lento). Sem fp16, e divergencia: investigar.")
                if i == 4:
                    t5 = time.time()          # depois da partida dos workers e do cuDNN
                if aviso_inicial and i + 1 == aviso_inicial + 5:
                    dt = (time.time() - t5) / aviso_inicial
                    self.log.info(f"  lotes 6 a {i + 1}: {dt:.2f} s/lote -> treino da epoca ~ "
                                  f"{dt * n / 60:.1f} min ({n} lotes) + partida")
                if (i + 1) % 50 == 0 or i + 1 == n:
                    self.log.info(f"  epoca {epoca + 1} lote {i + 1}/{n}  perda {self.loss_avg_tracker['Total_Loss'].avg:.4f}"
                                  f"  {(time.time() - t0) / (i + 1):.2f} s/lote")
            return self.loss_avg_tracker["Total_Loss"].avg, n

        @torch.no_grad()
        def validar(self, dl, max_iter=None):
            self.model.eval()
            self._zerar_trackers()
            ac = mi.Acumulador(self.num_classes, self.id_na)
            for i, batch in enumerate(dl):
                if max_iter and i >= max_iter:
                    break
                imgs = batch[0].to(self.device, non_blocking=True)
                with self.autocast():
                    saida = self.model.forward(imgs)
                saida = {k: (v.float() if torch.is_tensor(v) else v) for k, v in saida.items()}
                pred = self._desempacotar(saida)
                gt = self.unpack_masks(masks=batch[1], tissue_types=batch[2])
                self.calculate_loss(pred, gt)
                inst, _ = self.model.calculate_instance_map(
                    {"nuclei_binary_map": saida["nuclei_binary_map"],
                     "nuclei_type_map": saida["nuclei_type_map"], "hv_map": saida["hv_map"]},
                    magnification=self.magnification)
                probs = saida["nuclei_type_map"].cpu().numpy()
                inst_gt = batch[1]["instance_map"].numpy()
                tipo_gt = batch[1]["nuclei_type_map"].numpy()
                for b in range(imgs.shape[0]):
                    ip = inst[b].numpy().astype(np.int64)
                    ids, med = mi.medias_por_instancia(ip, probs[b])
                    fundo = ids[med.argmax(1) == 0] if len(ids) else ids
                    if len(fundo):            # regra da ferramenta: media diz fundo -> sai
                        ip[np.isin(ip, fundo)] = 0
                    cls_p = dict(zip(ids.tolist(), mi.classe_de_medias(med).tolist()))
                    cls_g = mi.classe_majoritaria(inst_gt[b], tipo_gt[b])
                    ac.adicionar(inst_gt[b], cls_g, ip, cls_p)
            r = ac.resumo(self.min_exemplos, self.nomes)
            r["perda"] = float(self.loss_avg_tracker["Total_Loss"].avg)
            r["confusao_pares"] = ac.conf.tolist()
            return r

    return TrainerTCC


def salvar_checkpoint(caminho, trainer, epoca, run_conf, mods, parada, metricas, completo):
    estado = {
        "arch": type(trainer.model).__name__,
        "epoch": epoca,
        "model_state_dict": trainer.model.state_dict(),
        "config": mods.flatten_dict(run_conf),
        "best_metric": parada.melhor,
        "best_epoch": parada.melhor_epoca,
        "metricas_validacao": metricas,
        "wandb_id": "offline",
        "logdir": str(trainer.logdir.resolve()),
        "run_name": trainer.logdir.name,
    }
    if completo:
        estado.update(optimizer_state_dict=trainer.optimizer.state_dict(),
                      scheduler_state_dict=trainer.scheduler.state_dict(),
                      scaler_state_dict=trainer.scaler.state_dict(),
                      parada=dict(parada.__dict__))
    caminho.parent.mkdir(parents=True, exist_ok=True)
    tmp = caminho.with_name(caminho.name + ".tmp")
    torch.save(estado, tmp)
    os.replace(tmp, caminho)


def limpar_metricas(m):
    out = {}
    for k, v in m.items():
        if isinstance(v, (float, np.floating)):
            out[k] = None if math.isnan(float(v)) else round(float(v), 5)
        elif isinstance(v, (np.integer,)):
            out[k] = int(v)
        else:
            out[k] = v
    return out


def escrever_meta(run_dir, base, **extra):
    meta = dict(base)
    meta.update(extra)
    tmp = run_dir / "meta.json.tmp"
    tmp.write_text(json.dumps(meta, indent=1, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, run_dir / "meta.json")


def criar_loaders(ds_t, ds_v, lote, workers, semente, seed_worker, cuda):
    from torch.utils.data import DataLoader, RandomSampler
    g = torch.Generator()
    g.manual_seed(semente)
    kw = dict(num_workers=workers, pin_memory=cuda, worker_init_fn=seed_worker,
              persistent_workers=workers > 0)
    if workers > 0:
        kw["timeout"] = 600      # worker travado: erro claro em 10 min em vez de esperar para sempre
    dl_t = DataLoader(ds_t, batch_size=lote, sampler=RandomSampler(ds_t, generator=g), **kw)
    dl_v = DataLoader(ds_v, batch_size=lote, shuffle=False, **kw)
    return dl_t, dl_v


SINAIS_OOM = ("out of memory", "unable to find a valid cudnn algorithm", "cublas_status_alloc_failed",
              "cudnn_status_not_initialized", "cudnn_status_alloc_failed")


def e_falta_de_memoria(e):
    """sem memoria aparece tambem como falha do cuDNN/cuBLAS ao alocar o espaco de trabalho"""
    return isinstance(e, RuntimeError) and any(s in str(e).lower() for s in SINAIS_OOM)


def sondar_memoria(trainer, ds_t, lote, log):
    """Um passo de treino COMPLETO (inclui o estado do AdamW) com um lote do tamanho pedido,
    seguido de uma passada de validacao; depois devolve pesos, buffers e otimizador ao estado
    anterior. True se coube. Roda antes de carregar um checkpoint para retomar."""
    from torch.utils.data import DataLoader
    model, otim = trainer.model, trainer.optimizer
    params = {k: v.detach().to("cpu", copy=True) for k, v in model.named_parameters() if v.requires_grad}
    buf = {k: v.detach().clone() for k, v in model.named_buffers()}
    estado_otim = copy.deepcopy(otim.state_dict())
    batch = next(iter(DataLoader(ds_t, batch_size=lote, shuffle=False, num_workers=0)))
    acum = trainer.acum
    try:
        model.train()
        torch.cuda.reset_peak_memory_stats()
        trainer.acum = 1
        trainer.passo(batch, 0, 1, atualizar=True)
        model.eval()
        with torch.no_grad(), trainer.autocast():
            model.forward(batch[0].to(trainer.device))
        pico = torch.cuda.max_memory_allocated() / 2**30
        livre, total = torch.cuda.mem_get_info() if hasattr(torch.cuda, "mem_get_info") else (0, 0)
        log.info(f"teste de memoria: lote {lote} cabe (pico {pico:.1f} GB; placa {total / 2**30:.1f} GB, "
                 f"livres agora {livre / 2**30:.1f} GB)")
        return True
    except RuntimeError as e:
        if not e_falta_de_memoria(e):
            raise
        log.info(f"teste de memoria: lote {lote} NAO cabe ({str(e).splitlines()[0][:120]})")
        return False
    finally:
        trainer.acum = acum
        otim.zero_grad(set_to_none=True)
        with torch.no_grad():
            for k, v in model.named_parameters():
                if k in params:
                    v.copy_(params[k].to(v.device))
            for k, v in model.named_buffers():
                v.copy_(buf[k])
        otim.load_state_dict(estado_otim)
        trainer.scaler = criar_scaler(trainer.amp)
        del batch, params
        torch.cuda.empty_cache()


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description="ajuste fino do CellViT/NuLite (TCC)")
    ap.add_argument("--modelo", required=True,
                    help="nome de um arquivo em configs/ (sem .yaml), ex. cellvit_sam_h, nulite_h")
    ap.add_argument("--repo", required=True, help="clone do CellViT ou do NuLite")
    ap.add_argument("--pesos", required=True, help="checkpoint de partida (PanNuke)")
    ap.add_argument("--dados", required=True, help="pasta gerada pelo preparar_dados.py (ex. ...\\c1)")
    ap.add_argument("--saida", required=True, help="pasta onde nasce a pasta da execucao")
    ap.add_argument("--nome", help="nome da execucao (padrao <pasta dos dados>_<modelo>)")
    ap.add_argument("--retomar", action="store_true", help="continua do latest_checkpoint.pth")
    ap.add_argument("--lote", type=int)
    ap.add_argument("--acumulacao", type=int)
    ap.add_argument("--epocas", type=int)
    ap.add_argument("--paciencia", type=int)
    ap.add_argument("--workers", type=int)
    ap.add_argument("--max-iter", type=int, help="teste: limita lotes por epoca (treino e validacao)")
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--cpu", action="store_true", help="teste sem GPU")
    ap.add_argument("--fp32", action="store_true",
                    help="desliga o fp16 (so para GPU sem fp16 estavel, ex. GTX 1650; na 4070 Ti SUPER nao use)")
    ap.add_argument("--classes", default=str(ct.CLASSES_JSON))
    args = ap.parse_args()

    arq_conf = AQUI / "configs" / f"{args.modelo}.yaml"
    if not arq_conf.exists():
        sys.exit(f"PARE: nao existe {arq_conf}")
    conf = yaml.safe_load(arq_conf.read_text(encoding="utf-8"))
    tcc = conf["treino_tcc"]
    familia = tcc["familia"]
    for k in ("lote", "acumulacao", "epocas", "paciencia", "workers"):
        if getattr(args, k) is not None:
            tcc[k] = getattr(args, k)
    cl = ct.classes(args.classes)
    dados = Path(args.dados).resolve()
    for f in ("divisao.json", "contagens.json", "dataset_config.yaml"):
        if not (dados / f).exists():
            sys.exit(f"PARE: {dados} nao tem {f}; rode o preparar_dados.py antes")
    divisao = json.loads((dados / "divisao.json").read_text(encoding="utf-8"))
    contagens = json.loads((dados / "contagens.json").read_text(encoding="utf-8"))
    nome = args.nome or f"{dados.name}_{args.modelo}"
    run_dir = (Path(args.saida) / nome).resolve()
    ultimo = run_dir / "checkpoints" / "latest_checkpoint.pth"
    if run_dir.exists() and (run_dir / "meta.json").exists():
        m = json.loads((run_dir / "meta.json").read_text(encoding="utf-8"))
        if m.get("concluido"):
            print(f"{run_dir} ja terminou (meta.json concluido=true, melhor epoca {m.get('melhor_epoca')}). "
                  "Nada a fazer.")
            return
    if ultimo.exists() and not args.retomar:
        sys.exit(f"PARE: {run_dir} ja tem treino em andamento; use --retomar para continuar "
                 "(ou outra --saida/--nome para comecar do zero)")
    run_dir.mkdir(parents=True, exist_ok=True)

    log = logging.getLogger("treino_tcc")
    log.setLevel(logging.INFO)
    log.handlers.clear()
    fmt = logging.Formatter("%(asctime)s %(message)s")
    for h in (logging.FileHandler(run_dir / "treino.log", encoding="utf-8"), logging.StreamHandler(sys.stdout)):
        h.setFormatter(fmt)
        log.addHandler(h)
    log.info(f"==== {nome}  {'RETOMANDO' if args.retomar and ultimo.exists() else 'inicio'}  "
             f"{' '.join(sys.argv)}")

    # ---- configuracao final
    n_cls = len(cl["ids"])
    conf["data"]["dataset_path"] = str(dados)
    conf["data"]["num_nuclei_classes"] = n_cls
    conf["data"]["num_tissue_classes"] = 1
    conf["model"]["backbone"] = tcc["backbone"]
    conf["training"]["batch_size"] = int(tcc["lote"])
    conf["training"]["epochs"] = int(tcc["epocas"])
    conf["training"]["early_stopping_patience"] = int(tcc["paciencia"])
    mcft = conf["loss"]["nuclei_type_map"].get("mcfocaltverskyloss")
    w = pesos_de_classe(contagens, cl, tcc)
    if mcft is not None:
        mcft.setdefault("args", {})["num_classes"] = n_cls
        mcft["args"]["class_weights"] = w
    conf["logging"].update(log_dir=str(run_dir), wandb_dir=str(run_dir), log_comment=nome)
    conf["gpu"] = args.gpu
    if args.fp32:
        conf["training"]["mixed_precision"] = False
    tcc.update(pesos_partida=str(Path(args.pesos).resolve()), dados=str(dados), config=divisao["config"],
               fracao=divisao["fracao"], repo=str(Path(args.repo).resolve()),
               commit=commit_do_repo(args.repo), modelo=args.modelo)
    log.info("pesos de classe (MCFocalTversky, ordem " + ", ".join(cl["ids"][i] for i in sorted(cl["ids"]))
             + f"): {w}  <- nucleos do fold de treino {contagens['folds']['fold0']['nucleos_por_classe']}")

    # ---- repositorio
    mods = importar_repo(args.repo, familia)
    exp = mods.Experimento(default_conf=copy.deepcopy(conf))
    run_conf = copy.deepcopy(exp.default_conf)
    run_conf["dataset_config"] = exp.dataset_config
    esperado = {"Background": 0, **{cl["ids"][i]: i for i in sorted(cl["ids"]) if i > 0}}
    if dict(exp.dataset_config["nuclei_types"]) != esperado:
        sys.exit(f"PARE: dataset_config.yaml dos dados {exp.dataset_config['nuclei_types']} != classes.json")
    exp.run_conf = run_conf
    exp.logger = log
    (run_dir / "config.yaml").write_text(yaml.safe_dump(run_conf, sort_keys=False, allow_unicode=True),
                                         encoding="utf-8")

    cuda = torch.cuda.is_available() and not args.cpu
    dispositivo = f"cuda:{args.gpu}" if cuda else "cpu"
    if cuda:
        torch.cuda.set_device(args.gpu)
    log.info(f"python {platform.python_version()}  torch {torch.__version__}  dispositivo {dispositivo}"
             + (f" ({torch.cuda.get_device_name(args.gpu)})" if cuda else ""))

    perdas = exp.get_loss_fn(run_conf.get("loss", {}))
    model, info_carga = construir_modelo(familia, mods, run_conf, args.pesos, log)
    model.to(dispositivo)
    otim = exp.get_optimizer(model, run_conf["training"]["optimizer"],
                             run_conf["training"]["optimizer_hyperparameter"])
    agend = exp.get_scheduler(scheduler_type=run_conf["training"]["scheduler"]["scheduler_type"],
                              optimizer=otim)
    tr_t, tr_v = exp.get_transforms(run_conf["transformations"],
                                    input_shape=run_conf["data"].get("input_shape", 256))
    ds_t, ds_v = exp.get_datasets(train_transforms=tr_t, val_transforms=tr_v)
    log.info(f"recortes: treino {len(ds_t)}, validacao {len(ds_v)}")

    kw = dict(model=model, loss_fn_dict=perdas, optimizer=otim, scheduler=agend, device=dispositivo,
              logger=log, logdir=run_dir, num_classes=n_cls, dataset_config=exp.dataset_config,
              experiment_config=run_conf, early_stopping=None, log_images=False,
              magnification=run_conf["data"].get("magnification", 40))
    if familia == "cellvit":
        kw["mixed_precision"] = False      # fp16 e escala ficam com o TrainerTCC
    Tr = classe_trainer(mods.Trainer, mods.Storage)
    trainer = Tr(**kw)
    trainer.configurar(run_conf["training"].get("mixed_precision", True), tcc["acumulacao"], cl,
                       int(tcc.get("min_exemplos_classe_val", 10)), log, cuda)

    # ---- lote: cabe na GPU? (cai pela metade e dobra a acumulacao)
    lote, acum = int(tcc["lote"]), int(tcc["acumulacao"])
    if cuda:
        while not sondar_memoria(trainer, ds_t, lote, log):
            if lote <= 1:
                sys.exit("PARE: nem lote 1 coube na GPU. Outro processo usando a GPU? (nvidia-smi)")
            lote, acum = lote // 2, acum * 2
            log.info(f"  -> tentando lote {lote} x acumulacao {acum}")
        trainer.acum = acum
    parada = Parada(int(tcc["paciencia"]))
    inicio = 0
    if args.retomar and ultimo.exists():
        ck = torch.load(ultimo, map_location="cpu")
        model.load_state_dict(ck["model_state_dict"])
        otim.load_state_dict(ck["optimizer_state_dict"])
        agend.load_state_dict(ck["scheduler_state_dict"])
        if ck.get("scaler_state_dict"):
            trainer.scaler.load_state_dict(ck["scaler_state_dict"])
        parada.__dict__.update(ck["parada"])
        parada.paciencia = int(tcc["paciencia"])      # --paciencia na retomada vale
        parada.parar = parada.contador >= parada.paciencia
        inicio = int(ck["epoch"]) + 1
        log.info(f"retomando depois da epoca {inicio} (melhor ate agora: epoca "
                 f"{(parada.melhor_epoca or 0) + 1}, {tcc['metrica_selecao']} {parada.melhor})")
        del ck

    tcc["lote"], tcc["acumulacao"] = lote, acum
    run_conf["training"]["batch_size"] = lote
    run_conf["treino_tcc"] = tcc
    (run_dir / "config.yaml").write_text(yaml.safe_dump(run_conf, sort_keys=False, allow_unicode=True),
                                         encoding="utf-8")
    workers = int(tcc.get("workers", 8))
    dl_t, dl_v = criar_loaders(ds_t, ds_v, lote, workers, int(run_conf["random_seed"]),
                               exp.seed_worker, cuda)
    log.info(f"lote {lote} x acumulacao {acum} = efetivo {lote * acum}; fp16 {trainer.amp}; "
             f"workers {workers}; {len(dl_t)} lotes de treino, {len(dl_v)} de validacao por epoca")

    metrica = tcc.get("metrica_selecao", "mPQ+")
    chave = {"mPQ+": "mpq_mais", "bPQ": "bpq", "F1": "f1_macro_analisaveis"}.get(metrica, metrica)
    meta_base = dict(
        familia=familia, checkpoint="checkpoints/model_best.pth", config=divisao["config"],
        classes=cl["bruto"], mpp_entrada=cl["mpp_modelo"], melhor_epoca=None, metricas_validacao={},
        modelo=args.modelo, arch=type(model).__name__, backbone=tcc["backbone"],
        pesos_partida=Path(args.pesos).name, repo=str(mods.repo), commit=tcc["commit"],
        dados=str(dados), fracao=divisao["fracao"], metrica_selecao=metrica,
        pesos_classe=w, carga=info_carga, lote=lote, acumulacao=acum, concluido=False)
    arq_csv = run_dir / "epocas.csv"
    epocas = int(tcc["epocas"])
    max_iter = args.max_iter
    feitas = inicio
    if inicio > 0 and parada.melhor_epoca is not None:
        meta_old = json.loads((run_dir / "meta.json").read_text(encoding="utf-8"))
        meta_base.update(melhor_epoca=meta_old.get("melhor_epoca"),
                         metricas_validacao=meta_old.get("metricas_validacao", {}))

    for ep in range(inicio, epocas):
        t0 = time.time()
        try:
            perda_t, n_lotes = trainer.epoca_treino(ep, dl_t, max_iter,
                                                    aviso_inicial=20 if ep == inicio else None)
        except RuntimeError as e:
            if e_falta_de_memoria(e):
                log.info(f"PARE: GPU sem memoria no meio da epoca {ep + 1} (outro processo na GPU?). "
                         f"Rode o mesmo comando com --retomar --lote {max(2, lote // 2)} "
                         f"--acumulacao {acum * 2}; "
                         + (f"recomeca do fim da epoca {ep}." if ep > 0 else "recomeca do zero (nenhuma epoca gravada)."))
            raise
        t_treino = time.time() - t0
        t1 = time.time()
        met = trainer.validar(dl_v, max_iter)
        t_val = time.time() - t1
        lr = otim.param_groups[0]["lr"]
        valor = met.get(chave)
        melhorou = parada(valor, ep)
        met_limpas = limpar_metricas({k: v for k, v in met.items() if k != "confusao_pares"})
        met_limpas["confusao_pares"] = met["confusao_pares"]
        t2 = time.time()
        if melhorou:
            salvar_checkpoint(run_dir / "checkpoints" / "model_best.pth", trainer, ep, run_conf, mods,
                              parada, met_limpas, completo=False)
            meta_base.update(melhor_epoca=ep + 1, metricas_validacao=met_limpas)
        agend.step()
        salvar_checkpoint(ultimo, trainer, ep, run_conf, mods, parada, met_limpas, completo=True)
        t_salvar = time.time() - t2
        feitas = ep + 1
        escrever_meta(run_dir, meta_base, epocas_feitas=feitas)

        novo = not arq_csv.exists()
        campos_csv = ["epoca", "lr", "perda_treino", "perda_val", "mpq_mais", "bpq", "f1_det", "precisao",
                      "revocacao", "sq", "acuracia_pares", "f1_macro_analisaveis"] + \
                     [f"pq_{cl['ids'][i]}" for i in sorted(cl["ids"]) if i > 0] + \
                     ["t_treino_s", "t_val_s", "t_salvar_s", "melhor"]
        with open(arq_csv, "a", newline="", encoding="utf-8") as f:
            wcsv = csv.DictWriter(f, campos_csv, extrasaction="ignore")
            if novo:
                wcsv.writeheader()
            wcsv.writerow({**met_limpas, "epoca": ep + 1, "lr": f"{lr:.3g}", "perda_treino": round(perda_t, 5),
                           "perda_val": met_limpas["perda"], "t_treino_s": round(t_treino, 1),
                           "t_val_s": round(t_val, 1), "t_salvar_s": round(t_salvar, 1),
                           "melhor": int(melhorou)})
        log.info(f"epoca {ep + 1}/{epocas}: perda {perda_t:.4f} / val {met['perda']:.4f}  "
                 f"{metrica} {valor if valor is None else round(valor, 4)}  bPQ {met['bpq']:.4f}  "
                 f"F1det {met['f1_det']:.4f}  F1macro {met['f1_macro_analisaveis']:.4f}  "
                 f"[{t_treino / 60:.1f} + {t_val / 60:.1f} + {t_salvar / 60:.1f} min]"
                 + ("  <- melhor, salvo" if melhorou else f"  (sem melhora ha {parada.contador})"))
        if ep == inicio:
            t_ep = t_treino + t_val + t_salvar
            if max_iter and n_lotes < len(dl_t):
                t_ep_cheia = t_treino * len(dl_t) / n_lotes + t_val * len(dl_v) / min(len(dl_v), max_iter) + t_salvar
                log.info(f"TEMPO (teste com --max-iter): epoca cheia estimada {t_ep_cheia / 60:.1f} min")
                t_ep = t_ep_cheia
            restantes = epocas - ep - 1
            log.info(f"TEMPO: primeira epoca {t_ep / 60:.1f} min (treino {t_treino / 60:.1f}, validacao "
                     f"{t_val / 60:.1f}, gravar {t_salvar / 60:.1f}). Projecao: ate {restantes} epocas a mais = "
                     f"{restantes * t_ep / 3600:.1f} h no maximo; termina antes se ficar "
                     f"{parada.paciencia} epocas sem melhorar.")
        if parada.parar:
            log.info(f"parada antecipada: {parada.paciencia} epocas sem melhora")
            break

    if meta_base["melhor_epoca"] is None:
        sys.exit("PARE: nenhuma epoca concluida")
    escrever_meta(run_dir, meta_base, concluido=True, epocas_feitas=feitas)
    log.info(f"FIM: melhor epoca {meta_base['melhor_epoca']} ({metrica} {parada.melhor}); "
             f"{run_dir / 'checkpoints' / 'model_best.pth'}")


if __name__ == "__main__":
    main()
