"""
10_inferir_cellvit.py — segmentacao zero-shot com o CellViT, ou com o NuLite
(fork do CellViT, mesma inferencia de WSI), nos patches reamostrados pelo
08_preparar_zero_shot.py (0.25 um/px, 1122 x 1122). O repositorio passado em
--repo decide qual dos dois.

Reproduz a inferencia de WSI do repositorio (process_wsi em
cell_segmentation/inference/cell_detection.py no CellViT,
nuclei_detection/inference/nuclei_detection.py no NuLite) usando as funcoes
dele; so troca a origem dos tiles, que la vem da extracao de patches de uma
lamina .svs:

    tiles       1024 px, passo 960 (64 px de sobreposicao), o primeiro tile
                comecando em -32 e a falta preenchida com branco (255): e o que
                a extracao do repositorio faz (DeepZoomGenerator com overlap 32
                + pad_tile). 1122 px -> 2 x 2 tiles.
    pos-proc.   model.calculate_instance_map com magnification=40 (0.25 um/px)
                e post_process_edge_cells, que funde os nucleos da borda entre
                tiles. Limiares de fabrica, nada ajustado.
    entrada     normalizacao da config gravada no checkpoint. Mixed precision: no
                CellViT, da config do checkpoint; no NuLite, sempre fp16 (o
                process_wsi dele fixa o autocast).

Diferencas em relacao ao repositorio (vao para o INFO.txt):
    - a classe prevista nao filtra nada: o process_wsi pula instancias do tipo
      Background; aqui ficam todas. contagens.csv diz quantas ele pularia.
    - torch >= 2.6 carrega com weights_only=True por padrao; o checkpoint
      precisa de weights_only=False.
    - pandarallel nao roda no Windows nativo; o unico uso (parallel_apply no
      CellPostProcessor) vira apply, mesmo resultado.

Saida em --out: geojson_0p25/<patch>.geojson no quadro de 1122 (lista de
Features Polygon, properties {}; contorno do cv2.findContours como saiu do
modelo), tempo.csv (patch, segundos), contagens.csv e INFO.txt. Retomavel:
pula o patch cujo geojson ja existe.

Uso:
    python 10_inferir_cellvit.py --repo repos/CellViT \\
        --pesos pesos/CellViT-SAM-H-x40.pth --entrada dados/zero_shot_0p25 \\
        --lista listas/zero_shot_9L_500.txt --out resultados/zero_shot/cellvit [--max 5]
    python 10_inferir_cellvit.py --repo repos/NuLite --pesos pesos/NuLite-H-Weights.pth ... \\
        --out resultados/zero_shot/nulite
"""

import argparse
import csv
import hashlib
import importlib
import json
import logging
import math
import platform
import subprocess
import sys
import time
import types
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import torch

TILE, SOBREPOSICAO = 1024, 64          # process_wsi: patch_size e overlap
PASSO = TILE - SOBREPOSICAO            # 960
INICIO = -SOBREPOSICAO // 2            # -32: primeiro tile do DeepZoom, preenchido antes
MAGNIFICACAO = 40

# modulo da inferencia de WSI e endereco de cada repositorio
REPOS = {
    "CellViT": ("cell_segmentation.inference.cell_detection", "github.com/TIO-IKIM/CellViT"),
    "NuLite": ("nuclei_detection.inference.nuclei_detection", "github.com/CosmoIknosLab/NuLite"),
}


def importar_repo(repo):
    import pandas as pd
    pandarallel = types.ModuleType("pandarallel")
    pandarallel.pandarallel = types.SimpleNamespace(initialize=lambda **k: None)
    sys.modules["pandarallel"] = pandarallel
    pd.DataFrame.parallel_apply = pd.DataFrame.apply
    sys.path.insert(0, str(repo))
    for familia, (modulo, _) in REPOS.items():
        if (repo / (modulo.replace(".", "/") + ".py")).exists():
            return familia, importlib.import_module(modulo)
    sys.exit(f"PARE: {repo} nao parece CellViT nem NuLite")


def carregar_modelo(cd, pesos, gpu):
    load = torch.load
    torch.load = lambda *a, **k: load(*a, **{"weights_only": False, **k})
    try:
        inf = cd.CellSegmentationInference(model_path=pesos, gpu=gpu)
    finally:
        torch.load = load
    if not hasattr(inf, "mixed_precision"):
        inf.mixed_precision = True      # NuLite: o process_wsi roda sempre em autocast fp16
    return inf


def cortar_tiles(img):
    """[(linha, coluna, tile)] cobrindo a imagem como a extracao de WSI do repositorio"""
    h, w = img.shape[:2]
    nl, nc = math.ceil(h / PASSO), math.ceil(w / PASSO)
    tela = np.full(((nl - 1) * PASSO + TILE, (nc - 1) * PASSO + TILE, 3), 255, np.uint8)
    tela[-INICIO:-INICIO + h, -INICIO:-INICIO + w] = img
    return [(r, c, np.ascontiguousarray(tela[r * PASSO:r * PASSO + TILE, c * PASSO:c * PASSO + TILE]))
            for r in range(nl) for c in range(nc)]


def inferir(cd, inf, img):
    """contornos (quadro da imagem) depois da fusao de borda, e contagens"""
    tiles = cortar_tiles(img)
    x = torch.stack([inf.inference_transforms(t) for _, _, t in tiles]).to(inf.device)
    with torch.no_grad():
        if inf.mixed_precision:
            with torch.autocast(device_type="cuda", dtype=torch.float16):
                pred = inf.model.forward(x, retrieve_tokens=True)
        else:
            pred = inf.model.forward(x, retrieve_tokens=True)
        instancias, _ = inf.get_cell_predictions_with_tokens(pred, magnification=MAGNIFICACAO)

    # mesmo dicionario que o process_wsi monta, com o deslocamento do tile
    celulas = []
    for (r, c, _), inst in zip(tiles, instancias):
        desl = np.array([r * PASSO + INICIO, c * PASSO + INICIO])     # (y, x)
        for cel in inst.values():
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
                d["edge_information"] = {"position": pos,
                                         "edge_patches": cd.get_edge_patch(pos, r, c)}
            else:
                d["edge_position"] = False
            celulas.append(d)

    ficam = inf.post_process_edge_cells(cell_list=celulas) if celulas else []
    finais = [celulas[i] for i in ficam]
    fundo = inf.run_conf["dataset_config"]["nuclei_types"]["Background"]
    return ([f["contour"] for f in finais],
            dict(antes_fusao=len(celulas), depois_fusao=len(finais),
                 tipo_background=sum(f["type"] == fundo for f in finais)))


def para_geojson(contornos):
    return [{"type": "Feature",
             "geometry": {"type": "Polygon", "coordinates": [c + [c[0]]]},
             "properties": {}} for c in contornos]


def commit_do_repo(repo):
    git = Path(repo) / ".git"
    head = (git / "HEAD").read_text().strip()
    if not head.startswith("ref:"):
        return head
    ref = head.split(" ", 1)[1]
    if (git / ref).exists():
        return (git / ref).read_text().strip()
    for linha in (git / "packed-refs").read_text().splitlines():
        if linha.endswith(" " + ref):
            return linha.split()[0]
    return "?"


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for bloco in iter(lambda: f.read(1 << 23), b""):
            h.update(bloco)
    return h.hexdigest()


def versao(mod):
    try:
        return __import__(mod).__version__
    except Exception:
        return "?"


def escrever_info(path, args, familia, inf, n_patches):
    conf = inf.run_conf
    try:
        driver = subprocess.run(["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
                                capture_output=True, text=True).stdout.strip()
    except OSError:
        driver = "?"
    norm = conf["transformations"].get("normalize", {})
    if familia == "CellViT":
        amp = [f"mixed precision: {inf.mixed_precision} (training.mixed_precision da config do checkpoint; "
               "ausente -> False,",
               "  o padrao do CLI sem --enforce_amp. O config.yaml de logs_paper/ do SAM-H diz true, "
               "mas vale o checkpoint)"]
        versoes = [f"  - torch {torch.__version__}: o README pede torch >= 2.0 (preferido 2.0) e nao fixa versao;",
                   "    a RTX 40xx (sm_89) precisa de build com CUDA >= 11.8. Python 3.10 em vez de 3.9.7;"]
    else:
        amp = [f"mixed precision: {inf.mixed_precision} (o process_wsi do NuLite usa autocast fp16 sempre, "
               "fixo no codigo)",
               "modelo: reparameterize_encoder() logo apos carregar, como no repositorio"]
        versoes = [f"  - torch {torch.__version__}: o requirements.txt fixa torch==2.3.0; o build cu121 "
                   "suporta a RTX 40xx (sm_89).",
                   "    Python 3.10 (autores testaram 3.8.10/3.10.8);"]
    linhas = [
        f"{familia} zero-shot — {datetime.now():%Y-%m-%d %H:%M}",
        f"comando: {' '.join(sys.argv)}",
        "",
        f"repositorio: {REPOS[familia][1]}  commit {commit_do_repo(args.repo)}",
        f"pesos: {Path(args.pesos).name}  SHA256 {sha256(args.pesos)}",
        f"  arch {inf.model.__class__.__name__}, backbone {conf['model'].get('backbone')}, "
        f"tipos {conf['dataset_config']['nuclei_types']}",
        "",
        f"python {platform.python_version()}  torch {torch.__version__}  CUDA {torch.version.cuda}  "
        f"cuDNN {torch.backends.cudnn.version()}",
        f"GPU {torch.cuda.get_device_name(inf.device)}  driver {driver}",
        f"numpy {versao('numpy')}  scipy {versao('scipy')}  scikit-image {versao('skimage')}  "
        f"opencv {cv2.__version__}  shapely {versao('shapely')}  pandas {versao('pandas')}",
        "",
        "entrada: dados/zero_shot_0p25 (08_preparar_zero_shot.py, INTER_AREA 2048 -> 1122, 0.24989 um/px)",
        f"normalizacao: mean {norm.get('mean', (0.5,) * 3)} std {norm.get('std', (0.5,) * 3)} (config do checkpoint)",
        *amp,
        "",
        "tiling (igual a inferencia de WSI do repositorio):",
        f"  tiles {TILE} px, passo {PASSO}, sobreposicao {SOBREPOSICAO}; primeiro tile em {INICIO},",
        "  falta preenchida com 255 (branco), como DeepZoomGenerator + pad_tile; 1122 px -> 2 x 2 tiles,",
        "  os 4 numa so passada.",
        "  fusao de borda: CellSegmentationInference.post_process_edge_cells (CellPostProcessor),",
        f"  com cell_status/edge_position calculados como no process_wsi (margem {SOBREPOSICAO}).",
        "",
        "pos-processamento (de fabrica, nada ajustado):",
        f"  calculate_instance_map(magnification={MAGNIFICACAO}) -> DetectionCellPostProcessor:",
        "  binario >= 0.5, Sobel ksize 21, remove_small_objects 10 (blob) e object_size 10 (marcador),",
        "  watershed; contorno = cv2.findContours sobre o mapa de instancias.",
        "  nenhum INTER_NEAREST no repositorio (grep); o pos-processamento nao redimensiona mascara.",
        "",
        "mudancas em relacao ao repositorio:",
        *versoes,
        "    demais pacotes de inferencia nos pins do requirements.txt (openslide, tensorflow etc. nao",
        "    sao usados aqui e nao foram instalados).",
        "  - torch.load com weights_only=False (padrao do torch >= 2.6; nada muda em versoes anteriores).",
        "  - pandarallel nao roda no Windows nativo: parallel_apply -> apply (mesmo resultado).",
        "  - classe ignorada: o process_wsi pula instancias do tipo Background; aqui ficam todas",
        "    (contagens.csv, coluna tipo_background, diz quantas ele pularia).",
        "  - saida no quadro de 1122 px; a volta para 2048 e do 09 (--escala-pred 2048/1122).",
        "",
        f"patches nesta rodada: {n_patches}",
        "tempo.csv: segundos por patch, da leitura do png a gravacao do geojson, depois de uma",
        "passada de aquecimento da GPU (carga do modelo fora).",
    ]
    Path(path).write_text("\n".join(linhas) + "\n", encoding="utf-8")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", required=True)
    ap.add_argument("--pesos", required=True)
    ap.add_argument("--entrada", required=True, help="pasta gerada pelo 08")
    ap.add_argument("--out", required=True)
    ap.add_argument("--lista", help="txt com um patch por linha; sem ela, todos")
    ap.add_argument("--max", type=int, help="so os N primeiros da lista (teste)")
    ap.add_argument("--gpu", type=int, default=0)
    args = ap.parse_args()

    pngs = {p.stem: p for p in Path(args.entrada).glob("*.png")}
    nomes = Path(args.lista).read_text("utf-8").split() if args.lista else sorted(pngs)
    faltam = [n for n in nomes if n not in pngs]
    if faltam:
        sys.exit(f"PARE: {len(faltam)} patches da lista nao estao em {args.entrada}, ex.: {faltam[:3]}")
    if args.max:
        nomes = nomes[:args.max]

    out = Path(args.out)
    pasta = out / "geojson_0p25"
    pasta.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s",
                        handlers=[logging.FileHandler(out / "inferencia.log", encoding="utf-8"),
                                  logging.StreamHandler(sys.stdout)])
    log = logging.getLogger("zero_shot")

    pendentes = [n for n in nomes if not (pasta / f"{n}.geojson").exists()]
    log.info(f"{len(nomes)} patches, {len(nomes) - len(pendentes)} ja feitos, {len(pendentes)} pendentes")
    if not pendentes:
        return

    familia, cd = importar_repo(Path(args.repo).resolve())
    t0 = time.perf_counter()
    inf = carregar_modelo(cd, args.pesos, args.gpu)
    inf.logger.setLevel(logging.WARNING)       # o CellPostProcessor fala a cada patch
    log.info(f"{familia} carregado em {time.perf_counter() - t0:.1f} s; mixed precision {inf.mixed_precision}")
    escrever_info(out / "INFO.txt", args, familia, inf, len(nomes))

    # aquecimento: a primeira passada inclui inicializacao do cuDNN
    inferir(cd, inf, np.full((1122, 1122, 3), 255, np.uint8))

    novos = {p: not (out / p).exists() for p in ("tempo.csv", "contagens.csv")}
    with open(out / "tempo.csv", "a", newline="", encoding="utf-8") as ft, \
         open(out / "contagens.csv", "a", newline="", encoding="utf-8") as fc:
        wt = csv.writer(ft)
        wc = csv.DictWriter(fc, ["patch", "antes_fusao", "depois_fusao", "tipo_background"])
        if novos["tempo.csv"]:
            wt.writerow(["patch", "segundos"])
        if novos["contagens.csv"]:
            wc.writeheader()
        for i, nome in enumerate(pendentes, 1):
            t = time.perf_counter()
            img = cv2.cvtColor(cv2.imread(str(pngs[nome]), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
            contornos, cont = inferir(cd, inf, img)
            tmp = pasta / f"{nome}.geojson.tmp"
            tmp.write_text(json.dumps(para_geojson(contornos)), encoding="utf-8")
            tmp.replace(pasta / f"{nome}.geojson")
            seg = time.perf_counter() - t
            wt.writerow([nome, f"{seg:.3f}"])
            wc.writerow(dict(patch=nome, **cont))
            ft.flush()
            fc.flush()
            log.info(f"{i}/{len(pendentes)} {nome}: {cont['depois_fusao']} nucleos "
                     f"({cont['antes_fusao']} antes da fusao, {cont['tipo_background']} tipo Background) "
                     f"{seg:.2f} s")


if __name__ == "__main__":
    main()
