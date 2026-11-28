"""
04b_montar_anotacao.py — escolhe os patches de uma lamina para corrigir no QuPath
e monta a pasta de anotacao pronta para uso.

Entrada: a extracao da lamina inteira (CellViT, resolucao nativa) e a
pre-anotacao feita pelo inferencia_continua.sh (pool_ft2/geojson). Escolhe os
patches com mais nucleos previstos, ate --teto por patch, ate somar --alvo
objetos. O teto tira os campos de grumo e detrito, onde o modelo acha 40+
"nucleos" e a correcao e lenta. Foi o criterio da 13NF.

Monta:
    <out>/imagens/          png dos patches escolhidos
    <out>/pre_anotacao/     geojson da pre-anotacao
    <out>/corrigido/        vazio: destino do 2_exportar.groovy
    <out>/scripts_qupath/   os .groovy de qupath/ (modelos ao lado deste script) com os caminhos desta pasta
    <out>/selecao.csv       patch, nucleos previstos, posicao na WSI
    <out>/LEIA.txt          passo a passo no QuPath

e confere o que o 1_importar.groovy vai ler: todo png com geojson, geojson em
lista, poligonos validos e dentro do patch.

--apagar-resto apaga os png da extracao, so depois de tudo copiado e conferido
sem problema: os escolhidos ja estao em <out>/imagens e o resto nao vai ser
usado. A pre-anotacao e os metadados ficam: com eles da para escolher mais
patches depois e reextrair so esses direto do .svs.

--permitidos: a mesma lista passada ao inferencia_continua.sh. So esses patches
precisam estar pre-anotados e so eles entram na selecao (1L: 4000 de 9055;
5L: 1496 de 9960, sem placa de celulas e sem patch de borda incompleto).
Depois do --apagar-resto nao rode de novo: nao ha mais png para copiar.

Uso:
    python 04b_montar_anotacao.py --lamina 27L \\
        --extracao <CellViT>/output/preprocessing_cytology_nativo/27L \\
        --out ../../anotacao/27L --alvo 3100 --teto 25 --apagar-resto
"""

import argparse
import csv
import json
import shutil
import sys
from pathlib import Path

import numpy as np
from PIL import Image
from shapely.geometry import shape

TEMPLATES = Path(__file__).resolve().parent / "qupath"
MARCA = '"EDITE_AQUI'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lamina", required=True)
    ap.add_argument("--extracao", required=True,
                    help="pasta da lamina na saida do CellViT (patches/, pool_ft2/, "
                         "patch_metadata.json)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--alvo", type=int, default=3100,
                    help="objetos pre-anotados no total; 3100 ~ 2000 / 0.65")
    ap.add_argument("--teto", type=int, default=25)
    ap.add_argument("--modelo", default="unet_ft2.pth", help="so para o LEIA.txt")
    ap.add_argument("--apagar-resto", action="store_true")
    ap.add_argument("--permitidos", help="um <nome>.png por linha (inferencia_continua.sh)")
    ap.add_argument("--mpp", type=float, default=0.136905,
                    help="pixel da lamina, vai para o 0_pixelsize.groovy (5L: 0.2505)")
    args = ap.parse_args()

    ext = Path(args.extracao)
    out = Path(args.out).resolve()
    pool = ext / "pool_ft2" / "geojson"

    # ---- 0. so com a lamina inteira (ou a lista de permitidos) pre-anotada ----
    pngs = {p.stem for p in (ext / "patches").glob("*.png")}
    n_extraidos = len(pngs)
    if not n_extraidos:
        sys.exit(f"PARE: nenhum png em {ext / 'patches'} (ja apagados?); nao vou mexer em {out}")
    if args.permitidos:
        pngs &= {Path(n).stem for n in Path(args.permitidos).read_text("utf-8").split()}
    cont ={f.stem: len(json.load(open(f, encoding="utf-8"))) for f in pool.glob("*.geojson")}
    faltam = pngs - set(cont)
    if faltam:
        sys.exit(f"PARE: {len(faltam)} patches ainda sem pre-anotacao em {pool}")
    if args.permitidos:
        cont = {k: v for k, v in cont.items() if k in pngs}
    if (out / "corrigido").exists() and any((out / "corrigido").iterdir()):
        sys.exit(f"PARE: {out / 'corrigido'} ja tem correcoes; nao vou sobrescrever")

    # ---- 1. selecao: mais densos primeiro, ate o teto ----
    cand = sorted(((v, k) for k, v in cont.items() if 0 < v <= args.teto), reverse=True)
    sel, tot = [], 0
    for v, k in cand:
        if tot >= args.alvo:
            break
        sel.append((v, k))
        tot += v

    # ---- 2. copia ----
    for d in ("imagens", "pre_anotacao", "corrigido", "scripts_qupath"):
        (out / d).mkdir(parents=True, exist_ok=True)
    for d in ("imagens", "pre_anotacao"):
        for f in (out / d).glob("*"):
            f.unlink()
    for v, k in sel:
        shutil.copy2(ext / "patches" / f"{k}.png", out / "imagens" / f"{k}.png")
        shutil.copy2(pool / f"{k}.geojson", out / "pre_anotacao" / f"{k}.geojson")

    # ---- 3. scripts do QuPath com os caminhos desta pasta ----
    destino = {"1_importar": (out / "pre_anotacao").as_posix(),
               "2_exportar": (out / "corrigido").as_posix(),
               "3_progresso": (out / "corrigido").as_posix()}
    for g in sorted(TEMPLATES.glob("*.groovy")):
        txt = g.read_text(encoding="utf-8")
        if g.stem in destino:
            linhas = txt.splitlines(keepends=True)
            for i, ln in enumerate(linhas):
                if ln.lstrip().startswith("def DIR_") and MARCA in ln:
                    linhas[i] = ln[:ln.index('"')] + f'"{destino[g.stem]}"\n'
            txt = "".join(linhas)
            if any(ln.lstrip().startswith("def DIR_") and "EDITE_AQUI" in ln
                   for ln in txt.splitlines()):
                sys.exit(f"PARE: nao consegui preencher o caminho de {g.name}")
        if g.stem == "0_pixelsize":
            txt = (txt.replace("setPixelSizeMicrons(0.136905, 0.136905)",
                               f"setPixelSizeMicrons({args.mpp}, {args.mpp})")
                      .replace("pixel = 0.136905 um", f"pixel = {args.mpp} um"))
            if f"setPixelSizeMicrons({args.mpp}, {args.mpp})" not in txt:
                sys.exit(f"PARE: nao consegui preencher o pixel de {g.name}")
        (out / "scripts_qupath" / g.name).write_text(txt, encoding="utf-8")

    # ---- 4. confere o que o 1_importar.groovy vai ler ----
    tamanhos, invalidos, fora, nao_lista, sem_par = set(), 0, 0, 0, 0
    for v, k in sel:
        g = out / "pre_anotacao" / f"{k}.geojson"
        if not g.exists():
            sem_par += 1
            continue
        with Image.open(out / "imagens" / f"{k}.png") as im:
            W, H = im.size
        tamanhos.add((W, H))
        feats = json.load(open(g, encoding="utf-8"))
        if not isinstance(feats, list):
            nao_lista += 1
            continue
        for f in feats:
            s = shape(f["geometry"])
            invalidos += not s.is_valid
            x0, y0, x1, y1 = s.bounds
            fora += x0 < 0 or y0 < 0 or x1 > W or y1 > H
    # poligono invalido nao bloqueia: e contorno que se toca num ponto, o QuPath
    # importa (13NF tinha 8) e a correcao refaz o contorno de qualquer jeito
    problemas = sem_par + nao_lista + fora

    # ---- 5. selecao.csv e LEIA.txt ----
    meta = {}
    mp = ext / "patch_metadata.json"
    if mp.exists():
        meta = {Path(m["filename"]).stem: m for m in json.load(open(mp, encoding="utf-8"))}
    with open(out / "selecao.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["patch", "n_previstos", "wsi_x_level0", "wsi_y_level0", "foreground_fraction"])
        for v, k in sel:
            m = meta.get(k, {})
            w.writerow([k, v, m.get("x_level0", ""), m.get("y_level0", ""),
                        round(m["foreground_fraction"], 4) if "foreground_fraction" in m else ""])

    universo = f"os {len(cont)} patches da lamina"
    if args.permitidos:
        universo = (f"os {len(cont)} patches pre-anotados (de {n_extraidos} extraidos; os\n"
                    f"demais ficaram de fora na triagem pela miniatura)")
    (out / "LEIA.txt").write_text(f"""LAMINA {args.lamina} — anotacao
{'=' * (len(args.lamina) + 17)}

{len(sel)} patches, {tot} nucleos pre-anotados pelo modelo {args.modelo}.
Meta: 2000 nucleos corrigidos (ha margem para apagar ate ~35%).

Escolhidos entre {universo}: os mais produtivos (ate {args.teto}
nucleos por patch), espalhados pela lamina inteira. Lista em selecao.csv.

PASSO A PASSO NO QUPATH
-----------------------
1. File > Project > Create project  -> pasta VAZIA nova (ex.: qupath/projetos/{args.lamina})
2. Add images -> arraste a pasta  imagens/  -> Brightfield (other) -> Import
3. Automate > Script editor > File > Open:
     scripts_qupath/0_pixelsize.groovy   -> Run > Run for project (todas)
     scripts_qupath/1_importar.groovy    -> Run > Run for project (todas)
4. Corrija. Imagem ruim (desfocada, bolha, sobreposicao): remova do projeto.
   Imagem boa sem nenhum nucleo: apague os objetos e exporte vazia.
5. Fim de cada sessao:
     scripts_qupath/2_exportar.groovy    -> Run > Run for project (so as da sessao)
6. Para saber onde parou:
     scripts_qupath/3_progresso.groovy   -> Ctrl+R

Os scripts ja estao com os caminhos desta pasta. Abra sempre por File > Open.
As correcoes vao para  corrigido/.
""", encoding="utf-8")

    # ---- 6. resumo ----
    n = np.array([v for v, _ in sel])
    linhas_sel = np.array([int(k.split("_")[1]) for _, k in sel])
    linhas_tot = np.array([int(k.split("_")[1]) for k in cont])
    h, _ = np.histogram(linhas_sel, bins=8, range=(linhas_tot.min(), linhas_tot.max() + 1))
    tc = np.array(list(cont.values()))
    print(f"lamina {args.lamina}: {len(cont)} patches, {tc.sum()} objetos previstos, "
          f"{(tc > 0).sum()} com algum, {(tc > args.teto).sum()} acima do teto")
    print(f"selecao: {len(sel)} patches, {tot} objetos "
          f"(min {n.min()}, mediana {int(np.median(n))}, max {n.max()})")
    print(f"  patches por oitavo da lamina: {list(h)}")
    print(f"  mantendo 78%: ~{int(tot * 0.78)} nucleos | mantendo 65%: ~{int(tot * 0.65)}")
    print(f"\nconferencia: tamanhos {sorted(tamanhos)}, sem geojson {sem_par}, "
          f"nao-lista {nao_lista}, poligonos invalidos {invalidos}, fora do patch {fora}")
    for g in sorted((out / "scripts_qupath").glob("*.groovy")):
        for ln in g.read_text(encoding="utf-8").splitlines():
            if ln.lstrip().startswith(("def DIR_", "setPixelSizeMicrons")):
                print(f"  {g.name}: {ln.strip()}")

    if args.apagar_resto:
        if problemas:
            print("\nNAO apaguei o resto: a conferencia achou problema")
            return
        escolhidos = {k for _, k in sel}
        livre, apagados = 0, 0
        for p in (ext / "patches").glob("*.png"):
            if p.stem in escolhidos and not (out / "imagens" / p.name).exists():
                continue                  # escolhido sem copia: nunca deveria acontecer
            livre += p.stat().st_size
            p.unlink()
            apagados += 1
        print(f"\napagados {apagados} png da extracao ({livre / 1e9:.1f} GB); os escolhidos "
              f"ficam em {out / 'imagens'}; pre-anotacao e metadados mantidos")


if __name__ == "__main__":
    main()
