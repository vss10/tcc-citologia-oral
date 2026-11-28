"""
preparar_dados.py — monta, para uma configuracao (c1 ou c2), os dados no formato que o
treino do CellViT e do NuLite le (PanNukeDataset: dataset_config.yaml + fold<N>/images/*.png
+ fold<N>/labels/*.npy com {"inst_map", "type_map"} + types.csv + cell_count.csv).

Decisoes (docs/DESENHO.md e comum/classes.json):
    resolucao   todo campo vai a 0,25 um/px. 9L e 13NF: 2048 -> 1122 px com cv2.INTER_AREA
                (igual ao 08_preparar_zero_shot.py). 5L (0,2505 um/px) entra sem reamostrar
                (diferenca < 1 %).
    mascaras    rasterizadas direto na escala de destino: vertices levados para o quadro novo
                com x' = (x + 0.5) * f - 0.5 (centro de pixel com centro de pixel, como o
                cv2.resize) e preenchidos com precisao de 1/16 px (fillPoly com shift=4).
                Nenhum resize de mascara, nenhum INTER_NEAREST. Sobreposicao: o ultimo
                poligono vence, buraco = 0 (igual ao 09).
    classes     type_map com os ids de classes.json (0 fundo, 1 OA, 2 NA, ... 8 MN); o
                nome do id 0 no dataset_config.yaml e "Background" porque o codigo do
                CellViT procura esse nome.
    recortes    256 x 256 cobrindo o campo inteiro: posicoes 0, 256, 512, 768 e a ultima
                alinhada a borda (866 no campo de 1122, 864 no de 1120): 25 por campo,
                nenhum pixel perdido.
    divisao     validacao = 20 % dos campos de cada lamina de treino, sorteados por lamina
                com semente 42 (random.Random(42).shuffle da lista ordenada de campos).
                --fracao F mantem so a fracao F dos campos de TREINO de cada lamina (mesma
                permutacao, semente 43: a fracao 0,25 esta contida na 0,5, que esta na 1,0);
                validacao e teste nao mudam.
    positivos   todo recorte com pelo menos um pixel de nucleo.
    negativos   recortes sem nucleo, os mais corados primeiro (fracao de pixels com cinza
                < 215, o mesmo criterio do 07_finetune_unet.py), ate --razao-neg negativos
                por positivo em cada lamina e fold (padrao 0,5, o mesmo do 07: negativos
                = 1/3 dos recortes). O ranking e por lamina, entre todos os recortes vazios
                dos campos daquele fold (inclui os campos sem nucleo, que sao o cristal,
                bolha e detrito que o anotador limpou).
    campos      a lamina de teste vai inteira, campo a campo (sem recorte), para a inferencia:
    inteiros    teste/campos/<patch>.png no quadro de 0,25 um/px, teste/lista.txt e
                teste/conjunto.json (fator de volta e pastas do GT por lamina). Os campos de
                validacao saem do mesmo jeito em val/ (para escolher, na validacao, o modo de
                classificacao com ou sem NA, sem olhar o teste).

Saida (--saida/<config>[_fNNN]):
    dataset_config.yaml  weight_config.yaml  divisao.json  contagens.json  resumo.txt
    fold0/ (treino)  fold1/ (validacao): images/ labels/ types.csv cell_count.csv
    teste/ e val/: campos/*.png  lista.txt  conjunto.json
    _progresso/          um json por campo ja processado (permite retomar)

Deterministico e retomavel: rodar de novo pula o que ja existe; se a divisao gravada nao
bater com a recalculada, para.

Uso:
    python preparar_dados.py --config c1 --dados C:\\TCC\\dados --saida C:\\TCC\\dados\\treino_pannuke
    python preparar_dados.py --config c2 --dados C:\\TCC\\dados --saida C:\\TCC\\dados\\treino_pannuke
    python preparar_dados.py --config c1 ... --fracao 0.5      (curva de aprendizado, opcional)
"""

import argparse
import csv
import json
import multiprocessing as mp
import os
import random
import shutil
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
import comum_treino as ct  # noqa: E402

LADO = 256
SHIFT = 4                 # fillPoly com 1/16 px de precisao
LIMIAR_CORADO = 215       # cinza < 215 = material corado (07_finetune_unet.py)
TOL_MPP = 0.01            # diferenca relativa abaixo disso: nao reamostra


def posicoes(n, lado=LADO):
    """0, lado, 2*lado, ... e a ultima alinhada a borda"""
    if n < lado:
        raise SystemExit(f"PARE: campo com {n} px, menor que o recorte de {lado}")
    p = list(range(0, n - lado + 1, lado))
    if p[-1] != n - lado:
        p.append(n - lado)
    return p


def tamanho_alvo(w, h, mpp, mpp_alvo):
    if abs(mpp - mpp_alvo) / mpp_alvo < TOL_MPP:
        return w, h
    return round(w * mpp / mpp_alvo), round(h * mpp / mpp_alvo)


def ler_campo(png, mpp, mpp_alvo):
    """(imagem BGR no quadro de 0,25 um/px, fx, fy, (w, h) original)"""
    im = cv2.imread(str(png), cv2.IMREAD_COLOR)
    if im is None:
        raise SystemExit(f"PARE: nao consegui ler {png}")
    h, w = im.shape[:2]
    nw, nh = tamanho_alvo(w, h, mpp, mpp_alvo)
    if (nw, nh) != (w, h):
        im = cv2.resize(im, (nw, nh), interpolation=cv2.INTER_AREA)
    return im, nw / w, nh / h, (w, h)


def rasterizar_alvo(feats, shape, fx, fy):
    """mapa de instancias int32 no quadro de destino; rotulo n = n-esima Feature poligonal.
    Devolve (inst, origem) com origem[n] = indice da Feature."""
    inst = np.zeros(shape, np.int32)
    origem = {}
    n = 0
    esc = np.array([fx, fy], np.float64)
    for idx, f in enumerate(feats):
        g = f.get("geometry")
        if not g or g["type"] not in ("Polygon", "MultiPolygon"):
            continue
        n += 1
        origem[n] = idx
        polys = [g["coordinates"]] if g["type"] == "Polygon" else g["coordinates"]
        for rings in polys:
            for i, r in enumerate(rings):
                xy = (np.asarray(r, np.float64)[:, :2] + 0.5) * esc - 0.5
                pts = np.round(xy * (1 << SHIFT)).astype(np.int32)
                cv2.fillPoly(inst, [pts], n if i == 0 else 0, lineType=cv2.LINE_8, shift=SHIFT)
    return inst, origem


def salvar_par(pasta, nome, img_bgr, inst, tipo):
    """png + npy {"inst_map", "type_map"} (formato do prepare_pannuke.py), gravacao atomica"""
    png = pasta / "images" / f"{nome}.png"
    npy = pasta / "labels" / f"{nome}.npy"
    tmp = png.with_name(png.stem + ".tmp.png")
    if not cv2.imwrite(str(tmp), img_bgr):
        raise SystemExit(f"PARE: falha gravando {tmp}")
    os.replace(tmp, png)
    tmpn = npy.with_name(npy.stem + ".tmp.npy")
    with open(tmpn, "wb") as f:
        np.save(f, {"inst_map": inst.astype(np.int32), "type_map": tipo.astype(np.int32)})
    os.replace(tmpn, npy)


def processar_campo(tarefa):
    """grava os recortes positivos do campo e devolve o registro (com os candidatos a
    negativo, que so sao gravados depois do ranking por lamina)"""
    (campo, lamina, fold, png, gj, mpp, mpp_alvo, rot_campo, codigos, pasta_fold,
     arq_prog) = tarefa
    pasta_fold = Path(pasta_fold)
    img, fx, fy, (w0, h0) = ler_campo(png, mpp, mpp_alvo)
    h, w = img.shape[:2]
    feats = ct.ler_feats(gj)
    inst, origem = rasterizar_alvo(feats, (h, w), fx, fy)
    lut = np.zeros(max(origem, default=0) + 1, np.int32)
    for n, idx in origem.items():
        lut[n] = codigos[rot_campo[idx]]
    tipo = lut[inst]

    nucleos = Counter(rot_campo[idx] for idx in origem.values())
    visiveis = Counter(rot_campo[origem[n]] for n in np.unique(inst) if n)
    positivos, candidatos = [], []
    cinza = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    for y in posicoes(h):
        for x in posicoes(w):
            ic = inst[y:y + LADO, x:x + LADO]
            if ic.any():
                ids, rem = np.unique(ic, return_inverse=True)
                if ids[0] != 0:                                     # recorte sem fundo
                    ids, rem = np.concatenate([[0], ids]), rem + 1
                ic2 = rem.reshape(ic.shape).astype(np.int32)        # rotulos 1..k contiguos
                tc = tipo[y:y + LADO, x:x + LADO]
                nome = f"{campo}_y{y:04d}_x{x:04d}"
                salvar_par(pasta_fold, nome, img[y:y + LADO, x:x + LADO], ic2, tc)
                cont = Counter(rot_campo[origem[int(n)]] for n in ids[1:])
                pix = Counter({codigos_inv: int(v) for codigos_inv, v in
                               zip(*np.unique(tc[tc > 0], return_counts=True))})
                positivos.append(dict(nome=nome, y=y, x=x, contagem=dict(cont),
                                      pixels={str(k): v for k, v in pix.items()}))
            else:
                score = float((cinza[y:y + LADO, x:x + LADO] < LIMIAR_CORADO).mean())
                candidatos.append([y, x, round(score, 6)])
    reg = dict(campo=campo, lamina=lamina, fold=fold, tamanho_original=[w0, h0],
               tamanho_alvo=[w, h], nucleos=dict(nucleos), visiveis=dict(visiveis),
               positivos=positivos, candidatos_neg=candidatos)
    tmp = Path(arq_prog).with_suffix(".tmp")
    tmp.write_text(json.dumps(reg), encoding="utf-8")
    os.replace(tmp, arq_prog)
    return campo


def gravar_negativos(tarefa):
    campo, png, mpp, mpp_alvo, recortes, pasta_fold = tarefa
    pasta_fold = Path(pasta_fold)
    img = None
    for y, x, nome in recortes:
        if (pasta_fold / "images" / f"{nome}.png").exists() and \
                (pasta_fold / "labels" / f"{nome}.npy").exists():
            continue
        if img is None:
            img, _, _, _ = ler_campo(png, mpp, mpp_alvo)
        vazio = np.zeros((LADO, LADO), np.int32)
        salvar_par(pasta_fold, nome, img[y:y + LADO, x:x + LADO], vazio, vazio)
    return campo


def preparar_teste(tarefa):
    campo, png, mpp, mpp_alvo, destino = tarefa
    destino = Path(destino)
    if destino.exists():
        return campo
    im = cv2.imread(str(png), cv2.IMREAD_COLOR)
    h, w = im.shape[:2]
    nw, nh = tamanho_alvo(w, h, mpp, mpp_alvo)
    tmp = destino.with_name(destino.stem + ".tmp.png")
    if (nw, nh) == (w, h):
        shutil.copyfile(png, tmp)                 # 5L: o proprio png, byte a byte
    else:
        cv2.imwrite(str(tmp), cv2.resize(im, (nw, nh), interpolation=cv2.INTER_AREA))
    os.replace(tmp, destino)
    return campo


def dividir(campos_por_lamina, frac_val, semente, fracao):
    """{lamina: {"treino": [...], "validacao": [...]}} deterministico"""
    div = {}
    for lam, campos in campos_por_lamina.items():
        ordem = sorted(campos)
        rnd = random.Random(semente)
        embaralhado = ordem[:]
        rnd.shuffle(embaralhado)
        n_val = int(round(frac_val * len(ordem)))
        val = sorted(embaralhado[:n_val])
        conj_val = set(val)
        treino = [c for c in ordem if c not in conj_val]
        if fracao < 1.0:
            perm = treino[:]
            random.Random(semente + 1).shuffle(perm)
            treino = sorted(perm[:int(round(fracao * len(perm)))])
        div[lam] = {"treino": treino, "validacao": val}
    return div


def rodar(pool, fn, tarefas, rotulo):
    if not tarefas:
        return
    t0 = time.time()
    it = pool.imap_unordered(fn, tarefas, chunksize=4) if pool else map(fn, tarefas)
    for i, _ in enumerate(it, 1):
        if i % 100 == 0 or i == len(tarefas):
            print(f"  {rotulo}: {i}/{len(tarefas)}  ({time.time() - t0:.0f} s)", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("--config", required=True, choices=["c1", "c2"])
    ap.add_argument("--dados", required=True,
                    help="pasta com patches_<L> (ou dataset_<L>/patches_<L>) e os rotulos")
    ap.add_argument("--saida", required=True, help="cria <saida>/<config>[_fNNN]")
    ap.add_argument("--patches", action="append", help="LAMINA=pasta (sobrepoe a busca)")
    ap.add_argument("--rotulos", action="append", help="LAMINA=csv (sobrepoe a busca)")
    ap.add_argument("--fracao", type=float, default=1.0,
                    help="fracao dos campos de treino de cada lamina (curva de aprendizado)")
    ap.add_argument("--razao-neg", type=float, default=0.5,
                    help="negativos por recorte positivo, por lamina e fold (padrao 0,5)")
    ap.add_argument("--workers", type=int, default=max(1, min(8, (os.cpu_count() or 2) - 2)))
    ap.add_argument("--aceitar-contagens", action="store_true",
                    help="nao parar se as contagens diferirem da tabela do DESENHO.md")
    ap.add_argument("--classes", default=str(ct.CLASSES_JSON))
    args = ap.parse_args()

    if not 0 < args.fracao <= 1:
        sys.exit("PARE: --fracao tem que estar em (0, 1]")
    cl = ct.classes(args.classes)
    conf = cl["configuracoes"][args.config]
    mpp_alvo = cl["mpp_modelo"]
    laminas_treino, lamina_teste = conf["treino"], conf["teste"]
    sufixo = "" if args.fracao == 1.0 else f"_f{int(round(args.fracao * 100)):03d}"
    out = Path(args.saida) / f"{args.config}{sufixo}"
    over_p = ct.pares_chave_valor(args.patches, "--patches")
    over_r = ct.pares_chave_valor(args.rotulos, "--rotulos")

    # ---- leitura e conferencia das laminas
    fontes, rotulos, campos = {}, {}, {}
    print(f"config {args.config}: treino {laminas_treino}, teste {lamina_teste}; saida {out}")
    for lam in laminas_treino + [lamina_teste]:
        pasta, csvp = ct.achar_lamina(args.dados, lam, over_p.get(lam), over_r.get(lam))
        fontes[lam] = (pasta, csvp)
        rot = ct.ler_rotulos(csvp)
        pngs = sorted(pasta.glob("*.png"))
        sem_gj = [p.stem for p in pngs if not p.with_suffix(".geojson").exists()]
        if sem_gj:
            sys.exit(f"PARE: {lam}: {len(sem_gj)} png sem geojson, ex.: {sem_gj[:3]}")
        n_nuc, faltam, lados = 0, [], set()
        por_campo = {}
        for p in pngs:
            feats = ct.ler_feats(p.with_suffix(".geojson"))
            lista = []
            for i, f in enumerate(feats):
                c = rot.get((p.stem, i))
                if c is None:
                    faltam.append((p.stem, i))
                lista.append(c)
            por_campo[p.stem] = lista
            n_nuc += len(feats)
        if faltam:
            sys.exit(f"PARE: {lam}: {len(faltam)} nucleos sem rotulo em {csvp}, ex.: {faltam[:3]}")
        desconhecidas = {c for lst in por_campo.values() for c in lst} - set(cl["codigos"])
        if desconhecidas:
            sys.exit(f"PARE: {lam}: classes fora de classes.json: {desconhecidas}")
        for p in pngs[:3] + pngs[-3:]:
            im = cv2.imread(str(p), cv2.IMREAD_UNCHANGED)
            lados.add(im.shape[:2])
        esp = ct.ESPERADO.get(lam)
        lado = next(iter(lados))[0] if len(lados) == 1 else None
        ok = esp is None or (len(pngs), n_nuc, lado) == esp
        print(f"  {lam}: {pasta}  {len(pngs)} campos, {n_nuc} nucleos, lado {lado} px, "
              f"mpp {cl['mpp_laminas'][lam]}  -> {'confere com o DESENHO' if ok else 'DIFERENTE do DESENHO ' + str(esp)}")
        if not ok and not args.aceitar_contagens:
            sys.exit("PARE: contagens diferentes da tabela do DESENHO.md (dados errados ou "
                     "desatualizados?). Confira; para seguir mesmo assim, --aceitar-contagens")
        rotulos[lam] = por_campo
        campos[lam] = [p.stem for p in pngs]

    # ---- divisao
    div = dividir({l: campos[l] for l in laminas_treino}, float(cl["validacao"]["fracao"]),
                  int(cl["validacao"]["semente"]), args.fracao)
    registro_div = dict(config=args.config, fracao=args.fracao,
                        validacao=cl["validacao"], semente_fracao=int(cl["validacao"]["semente"]) + 1,
                        teste=lamina_teste, laminas=div)
    out.mkdir(parents=True, exist_ok=True)
    arq_div = out / "divisao.json"
    if arq_div.exists():
        antigo = json.loads(arq_div.read_text(encoding="utf-8"))
        if antigo["laminas"] != div:
            sys.exit(f"PARE: {arq_div} tem outra divisao; apague a pasta {out} para refazer")
    else:
        arq_div.write_text(json.dumps(registro_div, indent=1, ensure_ascii=False), encoding="utf-8")
    for lam, d in div.items():
        print(f"  divisao {lam}: {len(d['treino'])} campos de treino, {len(d['validacao'])} de validacao")

    folds = {"fold0": "treino", "fold1": "validacao"}
    for f in folds:
        (out / f / "images").mkdir(parents=True, exist_ok=True)
        (out / f / "labels").mkdir(parents=True, exist_ok=True)
    prog = out / "_progresso"
    prog.mkdir(exist_ok=True)

    codigos = cl["codigos"]
    tarefas = []
    for lam in laminas_treino:
        pasta = fontes[lam][0]
        for fold, parte in folds.items():
            for campo in div[lam][parte]:
                arq = prog / f"{campo}.json"
                if arq.exists():
                    continue
                tarefas.append((campo, lam, fold, str(pasta / f"{campo}.png"),
                                str(pasta / f"{campo}.geojson"), cl["mpp_laminas"][lam], mpp_alvo,
                                rotulos[lam][campo], codigos, str(out / fold), str(arq)))
    n_campos = sum(len(div[l][p]) for l in laminas_treino for p in folds.values())
    print(f"\nrecortes positivos: {n_campos} campos, {n_campos - len(tarefas)} ja feitos")

    ctx = mp.get_context("spawn")
    pool = ctx.Pool(args.workers) if args.workers > 1 else None
    try:
        rodar(pool, processar_campo, tarefas, "campos")

        # ---- negativos: ranking por lamina e fold
        regs = {}
        for lam in laminas_treino:
            for fold, parte in folds.items():
                for campo in div[lam][parte]:
                    regs[campo] = json.loads((prog / f"{campo}.json").read_text(encoding="utf-8"))
        escolhidos = {}
        tarefas_neg = []
        for lam in laminas_treino:
            for fold, parte in folds.items():
                rs = [regs[c] for c in div[lam][parte]]
                n_pos = sum(len(r["positivos"]) for r in rs)
                cand = [(-s, r["campo"], y, x) for r in rs for y, x, s in r["candidatos_neg"]]
                cand.sort()
                n_neg = min(len(cand), int(round(args.razao_neg * n_pos)))
                sel = cand[:n_neg]
                escolhidos[(lam, fold)] = dict(n_pos=n_pos, n_candidatos=len(cand), n_neg=n_neg,
                                               score_min=(-sel[-1][0] if sel else None),
                                               score_max=(-sel[0][0] if sel else None))
                por_campo = defaultdict(list)
                for s, campo, y, x in sel:
                    por_campo[campo].append((y, x, f"{campo}_y{y:04d}_x{x:04d}"))
                for campo, rec in sorted(por_campo.items()):
                    tarefas_neg.append((campo, str(fontes[lam][0] / f"{campo}.png"),
                                        cl["mpp_laminas"][lam], mpp_alvo, rec, str(out / fold)))
                (out / fold / f"negativos_{lam}.json").write_text(
                    json.dumps({c: [r[2] for r in v] for c, v in sorted(por_campo.items())}, indent=0),
                    encoding="utf-8")
        print(f"\nnegativos: {sum(len(t[4]) for t in tarefas_neg)} recortes em {len(tarefas_neg)} campos")
        rodar(pool, gravar_negativos, tarefas_neg, "negativos")

        # ---- campos inteiros no quadro de 0,25 um/px: lamina de teste e campos de validacao
        # (a validacao inteira serve para escolher o modo de classificacao, com ou sem NA,
        # sem olhar o teste)
        conjuntos = {"teste": {lamina_teste: campos[lamina_teste]},
                     "val": {l: div[l]["validacao"] for l in laminas_treino}}
        for nome_c, por_lam in conjuntos.items():
            dest = out / nome_c / "campos"
            dest.mkdir(parents=True, exist_ok=True)
            tarefas_c = [(c, str(fontes[l][0] / f"{c}.png"), cl["mpp_laminas"][l], mpp_alvo,
                          str(dest / f"{c}.png"))
                         for l, cs in por_lam.items() for c in cs if not (dest / f"{c}.png").exists()]
            n_c = sum(len(cs) for cs in por_lam.values())
            print(f"\n{nome_c} {'+'.join(por_lam)}: {n_c} campos inteiros, {n_c - len(tarefas_c)} ja feitos")
            rodar(pool, preparar_teste, tarefas_c, nome_c)
    finally:
        if pool:
            pool.close()
            pool.join()

    # ---- metadados dos conjuntos de campos inteiros (conjunto.json)
    info_conj = {}
    for nome_c, por_lam in conjuntos.items():
        lams = {}
        todos = []
        for l, cs in por_lam.items():
            im = cv2.imread(str(fontes[l][0] / f"{cs[0]}.png"), cv2.IMREAD_UNCHANGED)
            h0, w0 = im.shape[:2]
            nw, nh = tamanho_alvo(w0, h0, cl["mpp_laminas"][l], mpp_alvo)
            lams[l] = dict(n_campos=len(cs), n_nucleos=sum(len(rotulos[l][c]) for c in cs),
                           mpp_origem=cl["mpp_laminas"][l], tamanho_origem=[w0, h0],
                           tamanho_alvo=[nw, nh], reamostrado=(nw, nh) != (w0, h0),
                           escala_volta=f"{w0}/{nw}", fator_volta=[w0 / nw, h0 / nh],
                           gt_patches=str(fontes[l][0].resolve()),
                           gt_rotulos=str(fontes[l][1].resolve()))
            todos += cs
        (out / nome_c / "lista.txt").write_text("\n".join(todos) + "\n", encoding="utf-8")
        info = dict(conjunto=nome_c, config=args.config, mpp_alvo=mpp_alvo, laminas=lams,
                    n_campos=len(todos), campos="campos/", lista="lista.txt",
                    lamina_do_campo="prefixo do nome do patch antes do primeiro '_'",
                    volta="x_orig = (x + 0.5) * fator_volta - 0.5 (centro de pixel com centro de pixel)")
        (out / nome_c / "conjunto.json").write_text(json.dumps(info, indent=1, ensure_ascii=False),
                                                   encoding="utf-8")
        info_conj[nome_c] = info

    # ---- types.csv, cell_count.csv, yaml, contagens
    ids_cls = [i for i in sorted(cl["ids"]) if i > 0]
    cod_cls = [cl["ids"][i] for i in ids_cls]
    contagens = {}
    for fold, parte in folds.items():
        imgs = sorted(p.stem for p in (out / fold / "images").glob("*.png") if ".tmp" not in p.name)
        labs = {p.stem for p in (out / fold / "labels").glob("*.npy") if ".tmp" not in p.name}
        faltam = [i for i in imgs if i not in labs]
        if faltam:
            sys.exit(f"PARE: {fold}: {len(faltam)} imagens sem label, ex.: {faltam[:3]}")
        cont_crop = {}
        n_pos = 0
        nuc = Counter()
        vis = Counter()
        inst_crops = Counter()
        pix = Counter()
        por_lam = {}
        for lam in laminas_treino:
            c_nuc = Counter()
            for campo in div[lam][parte]:
                r = regs[campo]
                c_nuc.update(r["nucleos"])
                vis.update(r["visiveis"])
                for p in r["positivos"]:
                    cont_crop[p["nome"]] = p["contagem"]
                    inst_crops.update(p["contagem"])
                    pix.update({cl["ids"][int(k)]: v for k, v in p["pixels"].items()})
                    n_pos += 1
            nuc.update(c_nuc)
            e = escolhidos[(lam, fold)]
            por_lam[lam] = dict(campos=len(div[lam][parte]), recortes_pos=e["n_pos"],
                                recortes_neg=e["n_neg"], candidatos_neg=e["n_candidatos"],
                                corado_neg_min=e["score_min"], corado_neg_max=e["score_max"],
                                nucleos=dict(sorted(c_nuc.items())))
        n_total = len(imgs)
        if n_total != n_pos + sum(escolhidos[(l, fold)]["n_neg"] for l in laminas_treino):
            sys.exit(f"PARE: {fold}: {n_total} imagens na pasta, esperado "
                     f"{n_pos} positivos + negativos; pasta suja de outra rodada?")
        with open(out / fold / "types.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["img", "type"])
            for i in imgs:
                w.writerow([f"{i}.png", ct.TECIDO])
        with open(out / fold / "cell_count.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["Image"] + cod_cls)
            for i in imgs:
                c = cont_crop.get(i, {})
                w.writerow([f"{i}.png"] + [c.get(k, 0) for k in cod_cls])
        contagens[fold] = dict(parte=parte, recortes=n_total, recortes_pos=n_pos,
                               recortes_neg=n_total - n_pos,
                               nucleos_por_classe={k: nuc.get(k, 0) for k in cod_cls},
                               nucleos_visiveis_por_classe={k: vis.get(k, 0) for k in cod_cls},
                               instancias_em_recortes_por_classe={k: inst_crops.get(k, 0) for k in cod_cls},
                               pixels_por_classe={k: pix.get(k, 0) for k in cod_cls},
                               por_lamina=por_lam)

    nuclei_types = {"Background": 0, **{cl["ids"][i]: i for i in ids_cls}}
    (out / "dataset_config.yaml").write_text(
        yaml.safe_dump({"tissue_types": {ct.TECIDO: 0}, "nuclei_types": nuclei_types},
                       sort_keys=False, allow_unicode=True), encoding="utf-8")
    (out / "weight_config.yaml").write_text(
        yaml.safe_dump({"tissue": {ct.TECIDO: contagens["fold0"]["recortes"]}}), encoding="utf-8")
    meta = dict(config=args.config, fracao=args.fracao, razao_neg=args.razao_neg,
                lado=LADO, mpp_alvo=mpp_alvo, criterio_neg=f"fracao de cinza < {LIMIAR_CORADO}",
                laminas_treino=laminas_treino, lamina_teste=lamina_teste,
                fontes={l: [str(a), str(b)] for l, (a, b) in fontes.items()}, folds=contagens)
    (out / "contagens.json").write_text(json.dumps(meta, indent=1, ensure_ascii=False), encoding="utf-8")

    # ---- resumo
    linhas = [f"Dados de treino {args.config}{sufixo}  ({out})",
              f"treino: {' + '.join(laminas_treino)}   teste: {lamina_teste}   fracao de treino: {args.fracao}",
              f"recortes {LADO} px a {mpp_alvo} um/px; negativos: ate {args.razao_neg} por positivo, "
              f"mais corados primeiro", ""]
    cab = f"{'fold':<16}{'recortes':>9}{'pos':>7}{'neg':>7}   " + "".join(f"{k:>6}" for k in cod_cls)
    for fold, c in contagens.items():
        linhas.append(f"{fold} ({c['parte']})")
        linhas.append("  " + cab)
        for lam, pl in c["por_lamina"].items():
            linhas.append(f"  {lam:<16}{'':>9}{pl['recortes_pos']:>7}{pl['recortes_neg']:>7}   "
                          + "".join(f"{pl['nucleos'].get(k, 0):>6}" for k in cod_cls)
                          + f"   ({pl['campos']} campos; corado dos negativos "
                            f"{pl['corado_neg_min'] if pl['corado_neg_min'] is not None else '-'}"
                            f"-{pl['corado_neg_max'] if pl['corado_neg_max'] is not None else '-'})")
        linhas.append(f"  {'total':<16}{c['recortes']:>9}{c['recortes_pos']:>7}{c['recortes_neg']:>7}   "
                      + "".join(f"{c['nucleos_por_classe'][k]:>6}" for k in cod_cls) + "   nucleos (campo)")
        linhas.append(f"  {'':<16}{'':>9}{'':>7}{'':>7}   "
                      + "".join(f"{c['instancias_em_recortes_por_classe'][k]:>6}" for k in cod_cls)
                      + "   instancias nos recortes (nucleo cortado conta em cada recorte)")
        linhas.append("")
    for nome_c, info in info_conj.items():
        for l, li in info["laminas"].items():
            linhas.append(f"{nome_c} (campos inteiros): {l}, {li['n_campos']} campos, {li['n_nucleos']} nucleos, "
                          f"{li['tamanho_origem'][0]} -> {li['tamanho_alvo'][0]} px "
                          f"({'reamostrado INTER_AREA' if li['reamostrado'] else 'sem reamostrar'}), "
                          f"volta {li['escala_volta']}")
    txt = "\n".join(linhas) + "\n"
    (out / "resumo.txt").write_text(txt, encoding="utf-8")
    print("\n" + txt)


if __name__ == "__main__":
    main()
