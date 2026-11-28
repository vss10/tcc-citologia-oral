"""
verificar_carga.py — confere, na CPU e sem treinar, que um checkpoint da PanNuke carrega no
modelo de ajuste fino (9 classes de nucleo, 1 tecido) pelo mesmo caminho do treinar.py
(construir_modelo), e que a saida tem a forma certa. Rode antes do treino
(ex.: o SAM-H leva ~1 min e ~7 GB de RAM).

Uso:
    python verificar_carga.py --modelo cellvit_sam_h --repo C:\\TCC\\repos\\CellViT --pesos C:\\TCC\\pesos\\CellViT-SAM-H-x40.pth
    python verificar_carga.py --modelo nulite_h --repo C:\\TCC\\repos\\NuLite --pesos C:\\TCC\\pesos\\NuLite-H-Weights.pth
"""

import argparse
import logging
import sys
import time
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
import comum_treino as ct  # noqa: E402
import treinar  # noqa: E402

import torch  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--modelo", required=True)
    ap.add_argument("--repo", required=True)
    ap.add_argument("--pesos", required=True)
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", stream=sys.stdout)
    log = logging.getLogger("carga")
    conf = yaml.safe_load((Path(__file__).resolve().parent / "configs" / f"{args.modelo}.yaml").read_text(encoding="utf-8"))
    cl = ct.classes()
    conf["data"]["num_nuclei_classes"] = len(cl["ids"])
    conf["data"]["num_tissue_classes"] = 1
    conf["model"]["backbone"] = conf["treino_tcc"]["backbone"]
    familia = conf["treino_tcc"]["familia"]
    mods = treinar.importar_repo(args.repo, familia)
    t = time.time()
    model, info = treinar.construir_modelo(familia, mods, conf, args.pesos, log)
    log.info(f"construido e carregado em {time.time() - t:.0f} s: {info}")
    ck = torch.load(args.pesos, map_location="cpu")["model_state_dict"]
    sd = model.state_dict()
    iguais = sum(1 for k in info_iguais(sd, ck) if torch.equal(sd[k], ck[k]))
    log.info(f"tensores identicos ao checkpoint: {iguais} (esperado {info['carregados']})")
    assert iguais == info["carregados"], "peso carregado difere do arquivo"
    model.eval()
    with torch.no_grad():
        out = model(torch.zeros(1, 3, 256, 256))
    formas = {k: tuple(v.shape) for k, v in out.items() if torch.is_tensor(v)}
    log.info(f"saida para 1 x 3 x 256 x 256: {formas}")
    assert formas["nuclei_type_map"] == (1, len(cl["ids"]), 256, 256)
    assert formas["tissue_types"] == (1, 1)
    log.info("OK")


def info_iguais(sd, ck):
    return [k for k in sd if k in ck and sd[k].shape == ck[k].shape]


if __name__ == "__main__":
    main()
