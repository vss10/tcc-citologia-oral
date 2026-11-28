"""
12_inferir_hovernet.py — segmentacao zero-shot com o HoVer-Net (PanNuke, modo
fast) nos patches reamostrados pelo 08_preparar_zero_shot.py (0.25 um/px,
1122 x 1122).

Reproduz o modo tile do repositorio (run_infer.py tile -> infer/tile.py,
process_file_list) usando as funcoes dele, uma imagem por vez:

    janelas     _prepare_patching: entrada 256, saida 164, passo 164; borda com
                np.pad "reflect" (padrao do modo tile). O mapa da imagem inteira
                e montado antes do pos-processamento, entao nao ha fusao de
                borda nem nucleo partido entre janelas. 1122 px -> 7 x 7 janelas.
    rede        InferManager do repositorio (create_model fast, nr_types 6,
                checkpoint convertido do TF) e models/hovernet/run_desc.infer_step.
    pos-proc.   _post_process_patches -> models/hovernet/post_proc.process,
                parametros fixos no codigo (nada ajustado).

Diferencas em relacao ao run_infer.py tile (vao para o INFO.txt):
    - uma imagem por chamada, para medir tempo por patch e poder retomar; o
      process_file_list apaga a pasta de saida (rm_n_mkdir) e processa tudo.
    - DataLoader sem workers e pos-processamento no processo principal
      (Windows nativo); o resultado nao depende disso.
    - a classe prevista nao filtra nada (o process tambem nao filtra).

Saida em --out: geojson_0p25/<patch>.geojson no quadro de 1122 (lista de
Features Polygon, properties {}; contorno do cv2.findContours do process),
tempo.csv (patch, segundos), contagens.csv e INFO.txt. Retomavel: pula o patch
cujo geojson ja existe.

Uso:
    python 12_inferir_hovernet.py --repo repos/hover_net \\
        --pesos pesos/hovernet_fast_pannuke_type_tf2pytorch.tar \\
        --entrada dados/zero_shot_0p25 --lista listas/zero_shot_9L_500.txt \\
        --out resultados/zero_shot/hovernet [--max 5]
"""

import argparse
import csv
import hashlib
import json
import logging
import os
import platform
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import torch

# run_infer.py para o checkpoint PanNuke (README e run_tile.sh)
MODO, NR_TYPES = "fast", 6
JANELA, SAIDA = 256, 164
BATCH = 128                     # padrao do run_infer.py; 49 janelas cabem numa passada


def importar_repo(repo):
    os.chdir(repo)              # config.py, type_info.json etc. sao lidos relativos a raiz
    sys.path.insert(0, str(repo))
    from dataloader.infer_loader import SerializeFileList
    from infer import tile
    return tile, SerializeFileList


def inferir(tile, Serialize, infer, img, nome):
    """contornos (quadro da imagem) e o dicionario de instancias do process"""
    src_shape = img.shape
    tela, patch_info, topo = tile._prepare_patching(img, JANELA, SAIDA, True)
    patch_info = np.concatenate([patch_info, np.zeros((len(patch_info), 1), np.int32)], axis=-1)
    patch_info = [np.squeeze(p) for p in np.split(patch_info, len(patch_info), axis=0)]
    loader = torch.utils.data.DataLoader(Serialize([tela], patch_info, JANELA),
                                         num_workers=0, batch_size=BATCH, drop_last=False)
    saidas = []
    for dados, info in loader:
        out = infer.run_step(dados)
        info = info.numpy()
        n = out.shape[0]
        saidas.extend([np.squeeze(i), o] for i, o in zip(np.split(info, n, axis=0),
                                                       np.split(out, n, axis=0)))
    image_info = {"src_shape": src_shape, "name": nome,
                  "src_image": tela[topo[0]:topo[0] + src_shape[0], topo[1]:topo[1] + src_shape[1]]}
    _, _, _, inst, _ = tile._post_process_patches(
        infer.post_proc_func, {"nr_types": infer.nr_types, "return_centroids": True},
        saidas, image_info, {"draw_dot": False, "type_colour": infer.type_info_dict, "line_thickness": 2})
    return [v["contour"].tolist() for v in inst.values()], inst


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


def escrever_info(path, args, n_patches):
    try:
        driver = subprocess.run(["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
                                capture_output=True, text=True).stdout.strip()
    except OSError:
        driver = "?"
    linhas = [
        f"HoVer-Net zero-shot — {datetime.now():%Y-%m-%d %H:%M}",
        f"comando: {' '.join(sys.argv)}",
        "",
        f"repositorio: github.com/vqdang/hover_net  commit {commit_do_repo(args.repo)}",
        f"pesos: {Path(args.pesos).name}  SHA256 {sha256(args.pesos)}",
        f"  link do README (PanNuke checkpoint); modo {MODO}, nr_types {NR_TYPES}, type_info.json do repositorio",
        "",
        f"python {platform.python_version()}  torch {torch.__version__}  CUDA {torch.version.cuda}  "
        f"cuDNN {torch.backends.cudnn.version()}",
        f"GPU {torch.cuda.get_device_name(0)}  driver {driver}",
        f"numpy {versao('numpy')}  scipy {versao('scipy')}  scikit-image {versao('skimage')}  "
        f"opencv {cv2.__version__}",
        "",
        "entrada: dados/zero_shot_0p25 (08_preparar_zero_shot.py, INTER_AREA 2048 -> 1122, 0.24989 um/px)",
        "  o modelo recebe uint8 RGB e divide por 255 dentro do forward; sem outra normalizacao.",
        "precisao: fp32 (o infer_step converte para float32; nao ha autocast no repositorio)",
        "",
        "janelas (igual ao modo tile do repositorio, infer/tile.py):",
        f"  _prepare_patching: entrada {JANELA}, saida {SAIDA}, passo {SAIDA}; padding 'reflect'",
        f"  ({(JANELA - SAIDA) // 2} px em cima/esquerda, o resto embaixo/direita); 1122 px -> 7 x 7 janelas.",
        "  o mapa da imagem inteira e montado antes do pos-processamento: nao ha fusao de borda.",
        "  (o protocolo pede padding branco quando o tiling e nosso; aqui o tiling e o de fabrica.)",
        "",
        "pos-processamento (de fabrica, fixo no codigo, nada ajustado):",
        "  models/hovernet/post_proc.process: np >= 0.5, remove_small_objects 10, Sobel ksize 21,",
        "  marcador overall >= 0.4 + abertura 5x5 + remove_small_objects 10, watershed;",
        "  contorno = cv2.findContours sobre o mapa de instancias. A classe nao filtra nada.",
        "  nenhum INTER_NEAREST/cv2.resize no caminho do modo tile (grep: so no train_loader e no",
        "  leitor de WSI).",
        "",
        "mudancas em relacao ao repositorio:",
        f"  - torch {torch.__version__}: o README instala torch 1.6.0 + CUDA 10.2, que nao suporta a",
        "    RTX 40xx (sm_89). Python 3.10 em vez de 3.6.12; numpy 1.23.5, scipy 1.8.1,",
        "    scikit-image 0.19.3 (os pins de 2020 nao tem wheel para Python 3.10).",
        "  - uma imagem por vez (tempo por patch, retomavel); DataLoader sem workers e",
        "    pos-processamento no processo principal (Windows). Batch 128 (padrao do run_infer.py).",
        "  - tempo inclui o overlay que o _post_process_patches desenha (descartado), como no repositorio.",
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
    args = ap.parse_args()
    # o repositorio exige rodar da raiz dele; caminhos daqui em diante sao absolutos
    for k in ("repo", "pesos", "entrada", "out", "lista"):
        if getattr(args, k):
            setattr(args, k, str(Path(getattr(args, k)).resolve()))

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

    tile, Serialize = importar_repo(args.repo)
    t0 = time.perf_counter()
    infer = tile.InferManager(method={"model_args": {"nr_types": NR_TYPES, "mode": MODO},
                                      "model_path": args.pesos},
                              type_info_path="type_info.json")
    log.info(f"HoVer-Net carregado em {time.perf_counter() - t0:.1f} s")
    escrever_info(out / "INFO.txt", args, len(nomes))

    # aquecimento: a primeira passada inclui inicializacao do cuDNN
    inferir(tile, Serialize, infer, np.full((1122, 1122, 3), 255, np.uint8), "aquecimento")

    novos = {p: not (out / p).exists() for p in ("tempo.csv", "contagens.csv")}
    with open(out / "tempo.csv", "a", newline="", encoding="utf-8") as ft, \
         open(out / "contagens.csv", "a", newline="", encoding="utf-8") as fc:
        wt = csv.writer(ft)
        wc = csv.DictWriter(fc, ["patch", "nucleos", "tipo_0"])
        if novos["tempo.csv"]:
            wt.writerow(["patch", "segundos"])
        if novos["contagens.csv"]:
            wc.writeheader()
        for i, nome in enumerate(pendentes, 1):
            t = time.perf_counter()
            img = cv2.cvtColor(cv2.imread(str(pngs[nome]), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
            contornos, inst = inferir(tile, Serialize, infer, img, nome)
            tmp = pasta / f"{nome}.geojson.tmp"
            tmp.write_text(json.dumps(para_geojson(contornos)), encoding="utf-8")
            tmp.replace(pasta / f"{nome}.geojson")
            seg = time.perf_counter() - t
            n0 = sum(v["type"] == 0 for v in inst.values())
            wt.writerow([nome, f"{seg:.3f}"])
            wc.writerow(dict(patch=nome, nucleos=len(contornos), tipo_0=n0))
            ft.flush()
            fc.flush()
            log.info(f"{i}/{len(pendentes)} {nome}: {len(contornos)} nucleos ({n0} tipo 0) {seg:.2f} s")


if __name__ == "__main__":
    main()
