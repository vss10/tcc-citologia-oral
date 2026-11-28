"""
02b_preanotar_unet.py — pre-anotacao com a U-Net++ propria (unet_plus_best.pth).

Alternativa ao 02_preanotar.py para laminas onde o Cellpose nao serve. Em 9L o
canal nuclear do masklib nao funciona (coloracao monocromatica: nucleo e
citoplasma tem o mesmo matiz e diferem so em concentracao de corante), e o
Cellpose superssegmenta detrito. A U-Net treinada em citologia bucal e o melhor
detector disponivel — desde que a imagem esteja na RESOLUCAO NATIVA do scanner,
que e a escala em que ela foi treinada (nucleos de ~41 px).

Saidas (mesma convencao do 02_preanotar.py):
    out/labels/<stem>_nuc.png     uint16, instancias
    out/geojson/<stem>.geojson    para importar no QuPath (array puro)
    out/qc/<stem>.jpg             overlay para conferencia
    out/medidas.csv               morfometria nuclear
    out/treino/                   opcional (--para-treino): png + geojson no
                                  formato FeatureCollection que o train_seg.py le

Uso:
    python 02b_preanotar_unet.py --patches patches_nativo/ --out anot/ \\
        --modelo unet_plus_best.pth --mpp 0.136905 \\
        --metadata patch_metadata.json
"""

import argparse
import csv
import json
import shutil
from pathlib import Path

import cv2
import numpy as np
import torch
from skimage import measure, morphology, segmentation
from scipy import ndimage as ndi

import masklib as M

# Normalizacao ImageNet — tem que ser identica a do treino (train_seg.py)
MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)


def carregar(caminho, dev):
    import segmentation_models_pytorch as smp

    ck = torch.load(caminho, map_location=dev)
    modelo = getattr(smp, ck.get("arch", "UnetPlusPlus"))(
        encoder_name=ck.get("encoder_name", "efficientnet-b1"),
        encoder_weights=None,
        in_channels=ck.get("in_channels", 3),
        classes=ck.get("classes", 1),
    )
    modelo.load_state_dict(ck.get("model_state_dict", ck), strict=True)
    print(f"U-Net: {ck.get('arch')} / {ck.get('encoder_name')} "
          f"(epoca {ck.get('epoch')}, val_dice {ck.get('val_dice', float('nan')):.4f})")
    return modelo.to(dev).eval(), int(ck.get("patch_size", 256))


def probabilidade(modelo, bgr, janela, passo, dev, lote=16):
    """Sliding window com media nas sobreposicoes. Batelado para nao arrastar."""
    H, W = bgr.shape[:2]
    soma = np.zeros((H, W), np.float32)
    cont = np.zeros((H, W), np.float32)

    ys = list(range(0, max(H - janela, 0) + 1, passo))
    xs = list(range(0, max(W - janela, 0) + 1, passo))
    if ys[-1] + janela < H:
        ys.append(H - janela)
    if xs[-1] + janela < W:
        xs.append(W - janela)
    coords = [(y, x) for y in ys for x in xs]

    for i in range(0, len(coords), lote):
        bloco = coords[i:i + lote]
        pilha = []
        for y, x in bloco:
            p = cv2.cvtColor(bgr[y:y+janela, x:x+janela], cv2.COLOR_BGR2RGB)
            p = (p.astype(np.float32) / 255.0 - MEAN) / STD
            pilha.append(torch.from_numpy(p).permute(2, 0, 1))
        with torch.no_grad():
            saida = torch.sigmoid(modelo(torch.stack(pilha).to(dev)))
        saida = saida.squeeze(1).cpu().numpy()
        for (y, x), pr in zip(bloco, saida):
            soma[y:y+janela, x:x+janela] += pr
            cont[y:y+janela, x:x+janela] += 1

    return soma / np.maximum(cont, 1e-6)


def instancias(prob, limiar, min_px, separar, ws_altura=0.60):
    """Binariza e rotula. `separar` aplica watershed para partir nucleos colados."""
    binm = morphology.remove_small_objects(prob >= limiar, min_px)
    if not separar or not binm.any():
        return measure.label(binm).astype(np.uint16)

    # watershed na transformada de distancia: sementes = maximos locais
    dist = ndi.distance_transform_edt(binm)
    # raio minimo esperado do nucleo, para nao criar semente dentro de um so
    raio = max(2, int(np.sqrt(min_px / np.pi)))
    picos = morphology.h_maxima(dist, h=max(1.0, raio * ws_altura))
    marcadores = measure.label(picos)
    if marcadores.max() <= 1:
        return measure.label(binm).astype(np.uint16)
    lbl = segmentation.watershed(-dist, marcadores, mask=binm)
    return lbl.astype(np.uint16)


def filtrar_sem_citoplasma(rgb, nuc, min_frac, desnudo_px):
    """Descarta deteccoes que nao tem citoplasma corado em volta.

    Nucleo em citologia esfoliativa esta dentro de uma escamosa. Um ponto
    escuro isolado no fundo branco e detrito — foi o falso positivo mais
    comum em 9L. Excecao: nucleo desnudo e legitimo e tambem nao tem
    citoplasma, entao objetos grandes (>= desnudo_px) passam de qualquer jeito.

    Trabalha na caixa delimitadora: dilatar a imagem inteira por nucleo custa
    segundos por patch e da o mesmo resultado.
    """
    if min_frac <= 0:
        return nuc
    corado = M.rgb_to_od(rgb)[..., 0] > 0.15
    H, W = nuc.shape
    saida = nuc.copy()
    for pr in measure.regionprops(nuc.astype(np.int32)):
        if pr.area >= desnudo_px:
            continue
        raio = np.sqrt(pr.area / np.pi)
        pad = max(3, int(raio * 1.5)) + 2
        y0, x0, y1, x1 = pr.bbox
        y0, x0 = max(y0 - pad, 0), max(x0 - pad, 0)
        y1, x1 = min(y1 + pad, H), min(x1 + pad, W)
        m = nuc[y0:y1, x0:x1] == pr.label
        anel = morphology.binary_dilation(
            m, morphology.disk(max(2, int(raio * 1.5)))) & ~m
        if anel.any() and corado[y0:y1, x0:x1][anel].mean() < min_frac:
            saida[nuc == pr.label] = 0
    return saida


def filtrar_morfometria(rgb, nuc, circ_min, od_min):
    """Descarta deteccoes que nao parecem nucleo pela forma e pela densidade.

    Os limiares nao foram inventados: saem das 570 pre-anotacoes que o anotador
    revisou nos primeiros 86 patches, comparando o que ele MANTEVE com o que
    APAGOU. Poder de separacao medido (AUC): circularidade 0.76, densidade
    optica media 0.72, solidez 0.72, diametro 0.57 — por isso o diametro sozinho
    nao resolvia. Em validacao cruzada de duas dobras a regra preserva ~85% dos
    nucleos verdadeiros e remove ~58% dos falsos positivos.
    """
    if circ_min <= 0 and od_min <= 0:
        return nuc
    od = M.rgb_to_od(rgb)[..., 0]
    saida = nuc.copy()
    for pr in measure.regionprops(nuc.astype(np.int32)):
        per = pr.perimeter if pr.perimeter > 0 else 1.0
        circ = min(1.0, 4 * np.pi * pr.area / (per ** 2))
        if circ < circ_min:
            saida[nuc == pr.label] = 0
            continue
        if od_min > 0 and float(od[nuc == pr.label].mean()) < od_min:
            saida[nuc == pr.label] = 0
    return saida


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--patches", required=True)
    ap.add_argument("--out", default="anot_unet")
    ap.add_argument("--modelo", required=True, help="unet_plus_best.pth")
    ap.add_argument("--mpp", type=float, default=None,
                    help="micrometros por pixel DOS PATCHES (nativo = 0.136905)")
    ap.add_argument("--metadata", default=None,
                    help="patch_metadata.json do pre-processamento; sem isso as "
                         "coordenadas na WSI saem zeradas")
    ap.add_argument("--janela", type=int, default=256,
                    help="tem que bater com o patch_size do treino")
    ap.add_argument("--passo", type=int, default=128)
    ap.add_argument("--limiar", type=float, default=0.5)
    ap.add_argument("--min-nuc-px", type=int, default=400,
                    help="area minima em pixels. DEPENDE DA RESOLUCAO: a 0.137 "
                         "um/px um nucleo de 5 um tem ~1050 px, e 400 px "
                         "equivalem a 3.1 um. A 0.25 um/px divida por 3.3. "
                         "Medido em 9L: 60 deixa passar 35%% de detrito; 400 leva "
                         "a mediana de 4.0 para 5.0 um. Cuidado ao subir mais se "
                         "o desfecho for micronucleo")
    ap.add_argument("--separar-colados", action="store_true",
                    help="watershed para partir nucleos que se tocam. CUIDADO: em "
                         "9L fragmentou ~13%% dos nucleos em vez de separar "
                         "vizinhos, porque os nucleos ja vem isolados. So use se "
                         "o QC mostrar nucleos colados virando uma instancia so")
    ap.add_argument("--ws-altura", type=float, default=0.60,
                    help="agressividade do watershed: fracao do raio minimo usada "
                         "como altura no h_maxima. Menor = parte mais. 0.35 "
                         "fragmentou em 9L; 0.60 e mais conservador")
    ap.add_argument("--escala", type=float, default=1.0,
                    help="reescala antes de segmentar. Use 1.0 em patches nativos; "
                         "~2.2 se os patches estiverem a 0.25 um/px")
    ap.add_argument("--exigir-citoplasma", type=float, default=0.30,
                    help="fracao minima do anel ao redor que precisa ter material "
                         "corado. Mata o detrito escuro solto no fundo branco, que "
                         "foi o falso positivo mais comum em 9L (remove 22%% das "
                         "deteccoes e leva a mediana de 4.84 para 5.24 um). "
                         "0 desliga o filtro")
    ap.add_argument("--desnudo-um", type=float, default=5.0,
                    help="acima deste diametro o objeto passa mesmo sem citoplasma "
                         "em volta: nucleo desnudo e achado legitimo em citologia")
    ap.add_argument("--circ-min", type=float, default=0.70,
                    help="circularidade minima. Aprendido das correcoes: e a "
                         "variavel que melhor separa nucleo de cristal (AUC 0.76). "
                         "0 desliga")
    ap.add_argument("--od-min", type=float, default=0.40,
                    help="densidade optica media minima (AUC 0.72). Cristal e "
                         "refringente e palido; nucleo e denso. 0 desliga")
    ap.add_argument("--lote", type=int, default=16)
    ap.add_argument("--para-treino", action="store_true",
                    help="tambem escreve out/treino/ no formato do train_seg.py")
    ap.add_argument("--lista", default=None,
                    help="txt com um nome de arquivo por linha; processa so esses, "
                         "evitando copiar milhares de patches para uma pasta nova")
    ap.add_argument("--limite", type=int, default=0,
                    help="processa apenas os N primeiros patches (teste)")
    args = ap.parse_args()

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("dispositivo:", dev)
    modelo, ps_treino = carregar(args.modelo, dev)
    if args.janela != ps_treino:
        print(f"AVISO: --janela {args.janela} difere do patch_size do treino "
              f"({ps_treino}). Sem um bom motivo, use {ps_treino}.")

    out = Path(args.out)
    for sub in ("labels", "geojson", "qc"):
        (out / sub).mkdir(parents=True, exist_ok=True)
    if args.para_treino:
        (out / "treino").mkdir(parents=True, exist_ok=True)

    # coordenadas na WSI: o nome do patch e 9L_<row>_<col>, que nao carrega x/y.
    # O patch_metadata.json do pre-processamento carrega.
    coords = {}
    if args.metadata and Path(args.metadata).exists():
        for m in json.load(open(args.metadata, encoding="utf-8")):
            coords[Path(m["filename"]).stem] = (m.get("x_level0", 0), m.get("y_level0", 0))
        print(f"coordenadas carregadas para {len(coords)} patches")
    else:
        print("AVISO: sem --metadata, wsi_x/wsi_y vao sair zerados no CSV")

    if args.lista:
        nomes = [l.strip() for l in Path(args.lista).read_text(encoding="utf-8").splitlines() if l.strip()]
        files = [Path(args.patches) / n for n in nomes]
        files = [f for f in files if f.exists()]
        print(f"lista com {len(nomes)} nomes -> {len(files)} encontrados")
    else:
        files = sorted(Path(args.patches).glob("*.png"))
    if args.limite:
        files = files[:args.limite]
    if not files:
        raise SystemExit("nenhum .png encontrado")
    print(f"{len(files)} patches\n")

    linhas = []
    total_nuc = 0
    for i, f in enumerate(files, 1):
        bgr = cv2.imread(str(f))
        if bgr is None:
            print(f"  [erro] nao consegui ler {f.name}")
            continue
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

        if args.escala != 1.0:
            grande = cv2.resize(bgr, None, fx=args.escala, fy=args.escala,
                                interpolation=cv2.INTER_CUBIC)
            prob = probabilidade(modelo, grande, args.janela, args.passo, dev, args.lote)
            prob = cv2.resize(prob, (bgr.shape[1], bgr.shape[0]),
                              interpolation=cv2.INTER_LINEAR)
        else:
            prob = probabilidade(modelo, bgr, args.janela, args.passo, dev, args.lote)

        nuc = instancias(prob, args.limiar, args.min_nuc_px,
                         args.separar_colados, args.ws_altura)
        if args.exigir_citoplasma > 0:
            if args.mpp:
                desnudo_px = np.pi * (args.desnudo_um / args.mpp / 2) ** 2
            else:
                desnudo_px = np.inf   # sem mpp nao da para converter: nao isenta
            nuc = filtrar_sem_citoplasma(rgb, nuc, args.exigir_citoplasma, desnudo_px)
        nuc = filtrar_morfometria(rgb, nuc, args.circ_min, args.od_min)
        nuc = measure.label(nuc).astype(np.uint16)   # IDs sem buracos
        n = len(set(np.unique(nuc)) - {0})
        total_nuc += n

        stem = f.stem
        cv2.imwrite(str(out / "labels" / f"{stem}_nuc.png"), nuc)

        feats = M.nuclei_to_geojson(nuc, offset=(0, 0))
        M.write_geojson(feats, out / "geojson" / f"{stem}.geojson", as_list=True)

        cv2.imwrite(
            str(out / "qc" / f"{stem}.jpg"),
            cv2.cvtColor(M.overlay(rgb, nuc, None), cv2.COLOR_RGB2BGR),
            [cv2.IMWRITE_JPEG_QUALITY, 85],
        )

        if args.para_treino:
            shutil.copy2(f, out / "treino" / f.name)
            M.write_geojson(feats, out / "treino" / f"{stem}.geojson", as_list=False)

        ox, oy = coords.get(stem, (0, 0))
        for d in M.nucleus_morphometry(rgb, nuc, args.mpp):
            linhas.append(dict(patch=stem, wsi_x=ox, wsi_y=oy, **d))

        if i % 25 == 0 or i == len(files):
            print(f"  {i}/{len(files)}  ({total_nuc} nucleos, "
                  f"{total_nuc/max(i,1):.1f} por patch)")

    if linhas:
        with open(out / "medidas.csv", "w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=list(linhas[0].keys()))
            w.writeheader()
            w.writerows(linhas)

    (out / "params.json").write_text(json.dumps(vars(args), indent=2), encoding="utf-8")
    print(f"\npronto. {total_nuc} nucleos em {len(files)} patches.")
    print(f"Confira {out}/qc/ ANTES de corrigir. Se a pre-anotacao estiver "
          "sistematicamente ruim, ajuste --limiar ou --escala em vez de "
          "corrigir centenas de patches na mao.")


if __name__ == "__main__":
    main()
