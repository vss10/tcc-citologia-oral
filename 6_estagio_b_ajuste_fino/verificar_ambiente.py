"""
verificar_ambiente.py — confere se o ambiente conda tem tudo o que o treino e a inferencia
importam, antes de gastar tempo de GPU. Imprime o pip install exato do que faltar (versoes
dos requirements.txt do CellViT/NuLite) e, no fim, importa os modulos do repositorio pelo
mesmo caminho do treinar.py.

Uso (no ambiente de cada modelo):
    python verificar_ambiente.py --familia cellvit --repo C:\\TCC\\repos\\CellViT
    python verificar_ambiente.py --familia nulite --repo C:\\TCC\\repos\\NuLite
"""

import argparse
import importlib
import sys
from pathlib import Path

# modulo -> pacote pip com a versao dos requirements do repositorio
COMUNS = {
    "numpy": None, "scipy": None, "cv2": None, "skimage": None, "pandas": None, "PIL": None,
    "yaml": "PyYAML==6.0", "shapely": None,
    "albumentations": "albumentations==1.3.0",
    "torchmetrics": "torchmetrics==0.11.4",
    "torchinfo": "torchinfo==1.8.0",
    "natsort": "natsort==8.4.0",
    "numba": "numba==0.60.0",
    "sklearn": "scikit-learn==1.2.1",
    "matplotlib": "matplotlib==3.7.1",
    "tqdm": "tqdm==4.65.0",
    "einops": "einops==0.6.1",
    "pydantic": "pydantic==1.10.4",
    "ujson": "ujson==5.8.0",
    "geojson": "geojson==3.0.0",
    "torchvision": None,
}
NULITE = {"timm": "timm==1.0.3", "huggingface_hub": "huggingface_hub==0.23.4"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--familia", choices=["cellvit", "nulite"], required=True)
    ap.add_argument("--repo", required=True)
    args = ap.parse_args()

    import torch
    print(f"python {sys.version.split()[0]}  torch {torch.__version__}  CUDA {torch.version.cuda}  "
          f"GPU {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'NENHUMA'}")
    if torch.cuda.is_available():
        print(f"  memoria da GPU: {torch.cuda.get_device_properties(0).total_memory / 2**30:.1f} GB")
    faltam, versoes = [], []
    mods = dict(COMUNS, **(NULITE if args.familia == "nulite" else {}))
    for mod, pip in mods.items():
        try:
            m = importlib.import_module(mod)
            versoes.append(f"{mod} {getattr(m, '__version__', '?')}")
        except Exception as e:  # noqa: BLE001
            faltam.append((mod, pip, f"{type(e).__name__}: {e}"))
    print("  " + "  ".join(versoes))
    if faltam:
        print("\nFALTAM:")
        for mod, pip, err in faltam:
            print(f"  {mod}: {err}")
        pips = [p for _, p, _ in faltam if p]
        if pips:
            # trava o que ja esta instalado: sem isso o pip pode trocar numpy/torch por dependencia
            from importlib import metadata
            travas = []
            for dist in ("numpy", "scipy", "torch", "torchvision", "opencv-python-headless", "opencv-python",
                         "scikit-image", "pandas", "Pillow", "shapely"):
                try:
                    travas.append(f"{dist}=={metadata.version(dist)}")
                except metadata.PackageNotFoundError:
                    pass
            print("\nInstale (com o ambiente ativado; as travas no fim impedem o pip de trocar o que ja funciona):\n"
                  "  python -m pip install " + " ".join(pips + travas))
        sem = [m for m, p, _ in faltam if not p]
        if sem:
            print(f"  {sem}: faziam parte da inferencia que ja rodou; algo mudou no ambiente, confira.")
        sys.exit(1)

    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import treinar
    m = treinar.importar_repo(args.repo, args.familia)
    print(f"\nrepositorio {m.repo} (commit {treinar.commit_do_repo(m.repo)}): "
          f"{m.Experimento.__name__}, {m.Trainer.__name__} importados")
    import inferir_teste
    cd, _ = inferir_teste.importar(args.repo, args.familia)
    print(f"inferencia: {cd.__name__} importado")
    print("OK")


if __name__ == "__main__":
    main()
