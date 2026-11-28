"""
inferir_teste.py — inferencia campo a campo de um modelo ajustado (pasta da execucao, com
meta.json) ou de um checkpoint da PanNuke (estagio A, zero-shot), nos campos inteiros
preparados pelo preparar_dados.py (--conjunto teste: a lamina de teste; --conjunto val: os
campos de validacao, para escolher o modo de classificacao).

Mesma inferencia do 10_inferir_cellvit.py (que reproduz o process_wsi do repositorio):
    tiles 1024 px, passo 960 (sobreposicao 64), o primeiro em -32, falta preenchida com
    branco; calculate_instance_map(magnification=40) de fabrica; fusao dos nucleos de borda
    entre tiles com o CellPostProcessor do repositorio. Normalizacao da config do
    checkpoint; fp16 se o checkpoint foi treinado com mixed precision (CellViT) e sempre no
    NuLite (o process_wsi dele fixa o autocast); NuLite com reparameterize_encoder().

Classe de cada nucleo (modelo ajustado) — a MESMA regra da ferramenta:
    probs = media do softmax do ramo NC sobre os pixels da instancia (as 9 classes, fundo
    incluido). Se o argmax de probs COM o fundo for o fundo, a instancia sai (antes da fusao
    de borda, como o process_wsi do repositorio tira o tipo Background); senao
    classe = argmax entre as classes de nucleo (sem o fundo) e prob = probs[classe]. O
    repositorio usa a classe majoritaria dos pixels (type) e a fracao de pixels (type_prob);
    aqui a media do softmax, que e o que a ferramenta faz, e o vetor inteiro fica gravado para
    o modo "sem NA" (avaliar_classificacao.py --sem-na: argmax sem fundo e sem NA) sair do
    mesmo arquivo, sem rodar de novo. contagens.csv diz quantas instancias sairam como fundo.
    Zero-shot (classes da PanNuke): classe, classe_id, prob e probs = null (a classe da
    PanNuke nao tem relacao com a BMCyt e e ignorada, como no zero-shot do 10).

Saida (--out; padrao <execucao>/inferencia_<conjunto>):
    geojson/<patch>.geojson  FeatureCollection de Polygons no quadro do png ORIGINAL
        (x_orig = (x + 0.5) * fator - 0.5; fator 2048/1122 na 9L e na 13NF, 1 na 5L),
        properties {"classe", "classe_id", "prob", "probs": {codigo: p}}
    tempo.csv   segundos por campo, da leitura do png a gravacao do geojson, depois de uma
                passada de aquecimento (carga do modelo fora)
    contagens.csv  INFO.txt  inferencia.log
Retomavel: pula o campo cujo geojson ja existe.

Uso:
    python inferir_teste.py --execucao C:\\TCC\\resultados\\treino\\c1_cellvit_sam_h \\
        --repo C:\\TCC\\repos\\CellViT --dados C:\\TCC\\dados\\treino_pannuke\\c1 --conjunto teste
    python inferir_teste.py --zero-shot --familia cellvit --pesos C:\\TCC\\pesos\\CellViT-SAM-H-x40.pth \\
        --repo C:\\TCC\\repos\\CellViT --dados C:\\TCC\\dados\\treino_pannuke\\c1 --conjunto teste \\
        --out C:\\TCC\\resultados\\estagio_a\\cellvit_sam_h_5L
"""

import argparse
import csv
import hashlib
import importlib
import json
import logging
import math
import platform
import sys
import time
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F

AQUI = Path(__file__).resolve().parent
sys.path.insert(0, str(AQUI))
import comum_treino as ct  # noqa: E402
import metricas_inst as mi  # noqa: E402
from treinar import commit_do_repo, sem_imagenet  # noqa: E402  (instala os substitutos)

TILE, SOBREPOSICAO = 1024, 64
PASSO = TILE - SOBREPOSICAO            # 960
INICIO = -SOBREPOSICAO // 2            # -32
MAGNIFICACAO = 40
MODULOS = {"cellvit": "cell_segmentation.inference.cell_detection",
           "nulite": "nuclei_detection.inference.nuclei_detection"}


def importar(repo, familia):
    repo = Path(repo).resolve()
    sys.path.insert(0, str(repo))
    if not (repo / (MODULOS[familia].replace(".", "/") + ".py")).exists():
        sys.exit(f"PARE: {repo} nao tem {MODULOS[familia]} (familia {familia} certa?)")
    cd = importlib.import_module(MODULOS[familia])
    from utils.tools import unflatten_dict
    return cd, unflatten_dict


class Modelo:
    """o que a inferencia do repositorio guarda no CellSegmentationInference, montado a
    partir do checkpoint (funciona com 6 ou 9 classes de nucleo)"""

    def __init__(self, familia, caminho, cd, unflatten_dict, dispositivo, log):
        from torchvision import transforms as T
        ck = torch.load(caminho, map_location="cpu")
        self.run_conf = unflatten_dict(ck["config"], ".")
        self.arch = ck.get("arch")
        self.familia = familia
        dados = self.run_conf["data"]
        nc, nt = int(dados["num_nuclei_classes"]), int(dados["num_tissue_classes"])
        bb = self.run_conf["model"]["backbone"]
        if familia == "cellvit":
            if self.arch == "CellViTSAM":
                self.model = cd.CellViTSAM(model_path=None, num_nuclei_classes=nc, num_tissue_classes=nt,
                                           vit_structure=bb,
                                           regression_loss=self.run_conf["model"].get("regression_loss", False))
            elif self.arch == "CellViT256":
                self.model = cd.CellViT256(model256_path=None, num_nuclei_classes=nc, num_tissue_classes=nt,
                                           regression_loss=self.run_conf["model"].get("regression_loss", False))
            else:
                sys.exit(f"PARE: arch {self.arch} nao prevista aqui")
            self.mixed_precision = bool(self.run_conf.get("training", {}).get("mixed_precision", False))
        else:
            with sem_imagenet():
                self.model = cd.NuLite(num_nuclei_classes=nc, num_tissue_classes=nt, vit_structure=bb)
            self.mixed_precision = True
        res = self.model.load_state_dict(ck["model_state_dict"])
        log.info(f"{caminho}: {res}")
        self.model.eval()
        self.model.to(dispositivo)
        if familia == "nulite":
            self.model.reparameterize_encoder()
        norm = self.run_conf.get("transformations", {}).get("normalize", {})
        self.mean = norm.get("mean", (0.5, 0.5, 0.5))
        self.std = norm.get("std", (0.5, 0.5, 0.5))
        self.inference_transforms = T.Compose([T.ToTensor(), T.Normalize(mean=self.mean, std=self.std)])
        self.nuclei_types = self.run_conf["dataset_config"]["nuclei_types"]
        self.device = dispositivo
        self.n_classes = nc
        del ck


def cortar_tiles(img):
    """[(linha, coluna, tile)] cobrindo a imagem como a extracao de WSI do repositorio"""
    h, w = img.shape[:2]
    nl, nc = math.ceil(h / PASSO), math.ceil(w / PASSO)
    tela = np.full(((nl - 1) * PASSO + TILE, (nc - 1) * PASSO + TILE, 3), 255, np.uint8)
    tela[-INICIO:-INICIO + h, -INICIO:-INICIO + w] = img
    return [(r, c, np.ascontiguousarray(tela[r * PASSO:r * PASSO + TILE, c * PASSO:c * PASSO + TILE]))
            for r in range(nl) for c in range(nc)]


def inferir(cd, m, img, log, com_classe):
    """nucleos (contorno no quadro da imagem de entrada, probs) depois da fusao de borda"""
    tiles = cortar_tiles(img)
    x = torch.stack([m.inference_transforms(t) for _, _, t in tiles]).to(m.device)
    usar_amp = m.mixed_precision and str(m.device).startswith("cuda") and not getattr(m, "forcar_fp32", False)
    passo = getattr(m, "tiles_por_lote", 0) or len(tiles)
    with torch.no_grad():
        partes = []
        for i in range(0, len(tiles), passo):       # padrao: os 4 tiles numa passada, como no 10
            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=usar_amp):
                partes.append(m.model.forward(x[i:i + passo], retrieve_tokens=True))
        pred = {k: torch.cat([p_[k] for p_ in partes]).float() for k in partes[0]
                if torch.is_tensor(partes[0][k])}
        pred["nuclei_binary_map"] = F.softmax(pred["nuclei_binary_map"], dim=1)
        pred["nuclei_type_map"] = F.softmax(pred["nuclei_type_map"], dim=1)
        mapas, instancias = m.model.calculate_instance_map(pred, magnification=MAGNIFICACAO)
        probs_tiles = pred["nuclei_type_map"].cpu().numpy() if com_classe else None

    celulas, vetores = [], []
    descartados = 0
    for t, ((r, c, _), inst) in enumerate(zip(tiles, instancias)):
        desl = np.array([r * PASSO + INICIO, c * PASSO + INICIO])     # (y, x)
        if com_classe and inst:
            ids, med = mi.medias_por_instancia(mapas[t].numpy().astype(np.int64), probs_tiles[t])
            med_de = dict(zip(ids.tolist(), med))
        for inst_id, cel in inst.items():
            vet = med_de.get(int(inst_id)) if com_classe else None
            if vet is not None and int(np.argmax(vet)) == 0:
                descartados += 1      # media do softmax diz fundo: fora, como o Background no process_wsi
                continue
            d = {
                "bbox": (cel["bbox"] + desl).tolist(),
                "centroid": (cel["centroid"] + desl[::-1]).tolist(),
                "contour": (cel["contour"] + desl[::-1]).tolist(),
                "type_prob": cel["type_prob"],
                "type": cel["type"],
                "patch_coordinates": [r, c],
                "cell_status": cd.get_cell_position_marging(cel["bbox"], TILE, SOBREPOSICAO),
                "offset_global": desl.tolist(),
            }
            if np.max(cel["bbox"]) == TILE or np.min(cel["bbox"]) == 0:
                pos = cd.get_cell_position(cel["bbox"], TILE)
                d["edge_position"] = True
                d["edge_information"] = {"position": pos, "edge_patches": cd.get_edge_patch(pos, r, c)}
            else:
                d["edge_position"] = False
            celulas.append(d)
            vetores.append(vet)

    ficam = m._pos.post_process_edge_cells(cell_list=celulas) if celulas else []
    return [(celulas[i]["contour"], vetores[i]) for i in ficam], len(celulas), descartados


def para_geojson(nucleos, fator, cl, com_classe):
    feats = []
    codigos = [cl["ids"][i] for i in sorted(cl["ids"])]
    for contorno, vet in nucleos:
        xy = (np.asarray(contorno, np.float64) + 0.5) * np.asarray(fator) - 0.5
        anel = [[round(float(a), 2), round(float(b), 2)] for a, b in xy]
        anel.append(anel[0])
        if com_classe:
            k = int(mi.classe_de_medias(vet)[0])
            props = {"classe": cl["ids"][k], "classe_id": k, "prob": round(float(vet[k]), 4),
                     "probs": {codigos[i]: round(float(p), 4) for i, p in enumerate(vet)}}
        else:
            props = {"classe": None, "classe_id": None, "prob": None, "probs": None}
        feats.append({"type": "Feature", "geometry": {"type": "Polygon", "coordinates": [anel]},
                      "properties": props})
    return {"type": "FeatureCollection", "features": feats}


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for bloco in iter(lambda: f.read(1 << 23), b""):
            h.update(bloco)
    return h.hexdigest()


class _Pos:
    """so o que post_process_edge_cells usa do CellSegmentationInference (self.logger)"""

    def __init__(self, cd, logger):
        self.cd, self.logger = cd, logger

    def post_process_edge_cells(self, cell_list):
        return list(self.cd.CellPostProcessor(cell_list, self.logger).post_process_cells().index.values)


def main():
    ap = argparse.ArgumentParser(description="inferencia por campo (teste ou validacao)")
    ap.add_argument("--execucao", help="pasta da execucao do treinar.py (tem meta.json)")
    ap.add_argument("--zero-shot", action="store_true", help="checkpoint da PanNuke, classe ignorada")
    ap.add_argument("--familia", choices=["cellvit", "nulite"], help="so com --zero-shot")
    ap.add_argument("--pesos", help="so com --zero-shot: checkpoint da PanNuke")
    ap.add_argument("--repo", required=True)
    ap.add_argument("--dados", required=True, help="pasta do preparar_dados.py (ex. ...\\c1)")
    ap.add_argument("--conjunto", choices=["teste", "val"], default="teste")
    ap.add_argument("--out", help="padrao: <execucao>/inferencia_<conjunto>")
    ap.add_argument("--max", type=int, help="so os N primeiros campos (teste)")
    ap.add_argument("--lista", help="txt com um subconjunto dos campos do conjunto (um por linha)")
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--cpu", action="store_true")
    ap.add_argument("--tiles-por-lote", type=int, default=0,
                    help="tiles de 1024 por passada (padrao: todos do campo, 4, como no 10); 1 se faltar memoria")
    ap.add_argument("--fp32", action="store_true",
                    help="desliga o fp16 (so para GPU sem fp16 estavel, ex. GTX 1650; na 4070 Ti SUPER nao use)")
    ap.add_argument("--classes", default=str(ct.CLASSES_JSON))
    args = ap.parse_args()

    cl = ct.classes(args.classes)
    if args.zero_shot:
        if not (args.familia and args.pesos and args.out):
            sys.exit("PARE: --zero-shot pede --familia, --pesos e --out")
        familia, ckpt, meta = args.familia, Path(args.pesos), None
    else:
        if not args.execucao:
            sys.exit("PARE: passe --execucao (ou --zero-shot)")
        meta = json.loads((Path(args.execucao) / "meta.json").read_text(encoding="utf-8"))
        familia = meta["familia"]
        ckpt = Path(args.execucao) / meta["checkpoint"]
        if not meta.get("concluido"):
            print(f"AVISO: {args.execucao} ainda nao terminou o treino (meta.json concluido=false); "
                  f"usando o melhor checkpoint ate agora (epoca {meta.get('melhor_epoca')})")
    dados = Path(args.dados)
    pasta_c = dados / args.conjunto
    info = json.loads((pasta_c / "conjunto.json").read_text(encoding="utf-8"))
    nomes = (pasta_c / info["lista"]).read_text(encoding="utf-8").split()
    if args.lista:
        sub = Path(args.lista).read_text(encoding="utf-8").split()
        fora = [n for n in sub if n not in set(nomes)]
        if fora:
            sys.exit(f"PARE: {len(fora)} campos da --lista nao estao em {args.conjunto}, ex.: {fora[:3]}")
        nomes = sub
    if meta and meta.get("config") and meta["config"] != json.loads(
            (dados / "divisao.json").read_text(encoding="utf-8"))["config"]:
        print(f"AVISO: modelo treinado na config {meta['config']}, dados de {dados.name}")
    if args.max:
        nomes = nomes[:args.max]
    out = Path(args.out) if args.out else Path(args.execucao) / f"inferencia_{args.conjunto}"
    pasta = out / "geojson"
    pasta.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s",
                        handlers=[logging.FileHandler(out / "inferencia.log", encoding="utf-8"),
                                  logging.StreamHandler(sys.stdout)])
    log = logging.getLogger("inferir")
    pendentes = [n for n in nomes if not (pasta / f"{n}.geojson").exists()]
    log.info(f"{args.conjunto}: {len(nomes)} campos, {len(nomes) - len(pendentes)} ja feitos, "
             f"{len(pendentes)} pendentes -> {pasta}")
    if not pendentes:
        return

    cd, unflatten_dict = importar(args.repo, familia)
    cuda = torch.cuda.is_available() and not args.cpu
    dispositivo = f"cuda:{args.gpu}" if cuda else "cpu"
    t0 = time.perf_counter()
    m = Modelo(familia, ckpt, cd, unflatten_dict, dispositivo, log)
    lg_pos = logging.getLogger("pos_proc")
    lg_pos.setLevel(logging.WARNING)
    m._pos = _Pos(cd, lg_pos)
    m.forcar_fp32 = args.fp32
    m.tiles_por_lote = args.tiles_por_lote
    tipos = m.nuclei_types
    com_classe = (not args.zero_shot) and set(tipos) - {"Background"} == {cl["ids"][i] for i in cl["ids"] if i > 0}
    if not args.zero_shot and not com_classe:
        sys.exit(f"PARE: o checkpoint tem classes {tipos}, nao as do classes.json; e zero-shot? (--zero-shot)")
    if args.zero_shot and set(tipos) - {"Background"} == {cl["ids"][i] for i in cl["ids"] if i > 0}:
        sys.exit("PARE: --zero-shot com um checkpoint ja ajustado as classes do TCC")
    log.info(f"{familia} {m.arch} {m.run_conf['model']['backbone']} carregado em {time.perf_counter() - t0:.1f} s; "
             f"fp16 {m.mixed_precision and cuda}; classe {'gravada' if com_classe else 'ignorada (zero-shot)'}")

    fatores = {l: li["fator_volta"] for l, li in info["laminas"].items()}
    desc_entrada = ", ".join(f"{l}: {li['tamanho_origem'][0]} -> {li['tamanho_alvo'][0]} px"
                             for l, li in info["laminas"].items())
    linhas = [
        f"inferencia {args.conjunto} — {datetime.now():%Y-%m-%d %H:%M}",
        f"comando: {' '.join(sys.argv)}",
        f"repositorio: {Path(args.repo).resolve()}  commit {commit_do_repo(args.repo)}",
        f"checkpoint: {ckpt}  SHA256 {sha256(ckpt)}",
        f"  arch {m.arch}, backbone {m.run_conf['model']['backbone']}, tipos {dict(tipos)}",
        f"  {'zero-shot (classe ignorada)' if args.zero_shot else 'ajustado: ' + str(args.execucao)}",
        f"python {platform.python_version()}  torch {torch.__version__}  CUDA {torch.version.cuda}  "
        f"dispositivo {dispositivo}" + (f" {torch.cuda.get_device_name(args.gpu)}" if cuda else ""),
        f"entrada: {pasta_c / info['campos']} ({desc_entrada})",
        f"normalizacao mean {m.mean} std {m.std}; fp16 {m.mixed_precision and cuda and not args.fp32}"
        + ("; NuLite reparameterize_encoder()" if familia == "nulite" else ""),
        f"tiling: tiles {TILE}, passo {PASSO}, sobreposicao {SOBREPOSICAO}, primeiro em {INICIO}, falta = 255;"
        " fusao de borda com o CellPostProcessor do repositorio",
        f"pos-processamento de fabrica: calculate_instance_map(magnification={MAGNIFICACAO})",
        "classe: argmax (sem o fundo) da media do softmax NC na instancia; probs = vetor inteiro; instancia "
        "cujo argmax COM o fundo e o fundo sai (regra da ferramenta; o process_wsi tambem tira o Background)"
        if com_classe else "classe: null (PanNuke ignorada); todas as instancias ficam, como no 10",
        "saida no quadro do png original: x_orig = (x + 0.5) * fator - 0.5, fator por lamina "
        + str({l: f[0] for l, f in fatores.items()}),
        "tempo.csv: segundos por campo depois de uma passada de aquecimento",
    ]
    (out / "INFO.txt").write_text("\n".join(linhas) + "\n", encoding="utf-8")

    # aquecimento
    lado = info["laminas"][next(iter(info["laminas"]))]["tamanho_alvo"][0]
    inferir(cd, m, np.full((lado, lado, 3), 255, np.uint8), log, com_classe)

    novos = {p: not (out / p).exists() for p in ("tempo.csv", "contagens.csv")}
    with open(out / "tempo.csv", "a", newline="", encoding="utf-8") as ft, \
            open(out / "contagens.csv", "a", newline="", encoding="utf-8") as fc:
        wt, wc = csv.writer(ft), csv.writer(fc)
        if novos["tempo.csv"]:
            wt.writerow(["patch", "segundos"])
        if novos["contagens.csv"]:
            wc.writerow(["patch", "antes_fusao", "depois_fusao", "descartados_fundo"])
        for i, nome in enumerate(pendentes, 1):
            t = time.perf_counter()
            lam = nome.split("_")[0]
            if lam not in fatores:
                sys.exit(f"PARE: {nome}: lamina {lam} fora de {list(fatores)}")
            img = cv2.cvtColor(cv2.imread(str(pasta_c / info["campos"] / f"{nome}.png"), cv2.IMREAD_COLOR),
                               cv2.COLOR_BGR2RGB)
            nucleos, antes, desc = inferir(cd, m, img, log, com_classe)
            gj = para_geojson(nucleos, fatores[lam], cl, com_classe)
            tmp = pasta / f"{nome}.geojson.tmp"
            tmp.write_text(json.dumps(gj), encoding="utf-8")
            tmp.replace(pasta / f"{nome}.geojson")
            seg = time.perf_counter() - t
            wt.writerow([nome, f"{seg:.3f}"])
            wc.writerow([nome, antes, len(nucleos), desc])
            ft.flush()
            fc.flush()
            if i % 20 == 0 or i == len(pendentes) or i <= 3:
                log.info(f"{i}/{len(pendentes)} {nome}: {len(nucleos)} nucleos ({antes} antes da fusao, "
                         f"{desc} descartados como fundo) {seg:.2f} s")

    gts = sorted({li["gt_patches"] for li in info["laminas"].values()})
    log.info("pronto. Segmentacao (09, quadro original, sem --escala-pred):\n  python 09_avaliar_segmentacao.py "
             + " ".join(f'--gt "{g}"' for g in gts)
             + f' --lista "{pasta_c / info["lista"]}" --pred modelo="{pasta}" --out "{out / "avaliacao_segmentacao"}"')


if __name__ == "__main__":
    main()
