"""
avaliar_classificacao.py — avalia a classificacao BMCyt das previsoes do inferir_teste.py
contra o GT (geojson + rotulos_<L>.csv), campo a campo, no quadro do png original.

Pareamento: o mesmo do 09_avaliar_segmentacao.py (rasterizacao com np.round, o ultimo
poligono vence; par = IoU > 0,5, unico acima de 0,5). So os pares entram nas metricas de
classe; nucleo nao pareado entra na segmentacao (09) e nas contagens.

Modos (os dois saem dos mesmos geojson):
    com NA (padrao)  classe prevista = properties.classe_id (argmax entre as 8 classes de
                     nucleo; NA e classe prevista, DESENHO.md)
    --sem-na         classe prevista = argmax de properties.probs entre as classes de nucleo
                     sem o NA; o resultado binario NA x analisavel nao existe neste modo

Metricas
    F1-macro das classes analisaveis (METRICA DE ESCOLHA DO MODO): nos pares com GT
        analisavel (a especialista nao marcou NA), media do F1 das classes analisaveis (OA e
        anomalias) com >= --min-exemplos nucleos no GT do conjunto. Previsao NA num nucleo
        analisavel conta como erro da classe verdadeira, entao o numero e comparavel entre os
        dois modos.
    por classe (anomalias e OA): precisao, revocacao, F1 nos pares com GT analisavel; so
        para classes com >= --min-exemplos nucleos no GT; as demais so com contagens.
    F1-macro das anomalias (PN, CL, CR, BN, BR, MN com >= --min-exemplos).
    NA x analisavel (so com NA): nos pares, NA como classe positiva.
    matriz de confusao dos pares (mais nao pareados).
    contagem por lamina: GT x previsto por classe (todos os nucleos, pareados ou nao) e
        frequencia por 1000 nucleos analisaveis (GT: nao NA na anotacao; previsto: nao NA na
        previsao); erro relativo.
    erro de contagem por campo: MAE por classe (|previsto - GT| por campo, media nos campos).

Saida em --out/classificacao_<com_na|sem_na>/: resumo.txt, metricas.json, por_classe.csv,
confusao.csv, na_binario.csv, contagens_lamina.csv, erro_contagem.csv, por_campo.csv.

--escolher-modo (so no conjunto val): roda os dois modos, compara o F1-macro das classes
analisaveis e grava a escolha em --meta (meta.json da execucao): "modo_classificacao":
"com_na" | "sem_na" (empate fica com com_na, o padrao do DESENHO.md).
--meta sem --escolher-modo: usa o modo gravado no meta.json (para o teste).

Uso:
    python avaliar_classificacao.py --pred <execucao>\\inferencia_val\\geojson \\
        --dados C:\\TCC\\dados\\treino_pannuke\\c1 --conjunto val --out <execucao>\\avaliacao_val \\
        --escolher-modo --meta <execucao>\\meta.json
    python avaliar_classificacao.py --pred <execucao>\\inferencia_teste\\geojson \\
        --dados C:\\TCC\\dados\\treino_pannuke\\c1 --conjunto teste --out <execucao>\\avaliacao_teste \\
        --meta <execucao>\\meta.json
"""

import argparse
import csv
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
import comum_treino as ct  # noqa: E402
import metricas_inst as mi  # noqa: E402


def div(a, b):
    return a / b if b else float("nan")


def r4(v):
    if isinstance(v, (float, np.floating)):
        return None if np.isnan(v) else round(float(v), 4)
    return v


def classe_prevista(f, cl, sem_na):
    p = f.get("properties") or {}
    if p.get("classe_id") is None:
        sys.exit("PARE: previsao sem classe (zero-shot?). Este avaliador e so para modelos ajustados.")
    if not sem_na:
        return int(p["classe_id"])
    probs = p.get("probs")
    if not probs:
        sys.exit("PARE: --sem-na pede properties.probs (gere de novo com o inferir_teste.py atual)")
    vet = np.array([probs[cl["ids"][i]] for i in sorted(cl["ids"])])
    return int(mi.classe_de_medias(vet, cl["codigos"]["NA"], sem_na=True)[0])


def ler_conjunto(args, cl):
    """[(patch, lamina, png, geojson_gt)], {lamina: rotulos}"""
    gts, rots = {}, {}
    nomes = None
    if args.dados:
        pasta_c = Path(args.dados) / args.conjunto
        info = json.loads((pasta_c / "conjunto.json").read_text(encoding="utf-8"))
        for l, li in info["laminas"].items():
            gts[l], rots[l] = Path(li["gt_patches"]), Path(li["gt_rotulos"])
        nomes = (pasta_c / info["lista"]).read_text(encoding="utf-8").split()
    gts.update({k: Path(v) for k, v in ct.pares_chave_valor(args.gt, "--gt").items()})
    rots.update({k: Path(v) for k, v in ct.pares_chave_valor(args.rotulos, "--rotulos").items()})
    if args.lista:
        nomes = Path(args.lista).read_text(encoding="utf-8").split()
    if not gts:
        sys.exit("PARE: passe --dados/--conjunto ou --gt L=pasta --rotulos L=csv")
    if nomes is None:
        nomes = sorted(p.stem for g in gts.values() for p in g.glob("*.png"))
    itens = []
    for n in nomes:
        l = n.split("_")[0]
        if l not in gts or l not in rots:
            sys.exit(f"PARE: {n}: sem pasta/rotulos da lamina {l}")
        png = gts[l] / f"{n}.png"
        if not png.exists() or not png.with_suffix(".geojson").exists():
            sys.exit(f"PARE: falta {png} ou o geojson dele")
        itens.append((n, l, png, png.with_suffix(".geojson")))
    return itens, {l: ct.ler_rotulos(p) for l, p in rots.items()}


def avaliar(itens, rotulos, pred_dir, cl, sem_na, min_ex):
    C = len(cl["ids"])
    id_na = cl["codigos"]["NA"]
    conf = np.zeros((C, C), np.int64)            # pares: linha GT, coluna previsto
    nao_par_gt = np.zeros(C, np.int64)           # GT sem par, por classe
    nao_par_pr = np.zeros(C, np.int64)           # previsto sem par, por classe
    tp = fp = fn = 0
    por_campo = []
    for n, l, png, gj in itens:
        arq = pred_dir / f"{n}.geojson"
        if not arq.exists():
            sys.exit(f"PARE: sem previsao para {n} em {pred_dir} (inferencia incompleta?)")
        with Image.open(png) as im:
            w, h = im.size
        fg = ct.ler_feats(gj)
        fp_ = ct.ler_feats(arq)
        lg, og = ct.rasterizar_09(fg, (h, w))
        lp, op = ct.rasterizar_09(fp_, (h, w))
        cls_g_feat = [cl["codigos"][rotulos[l][(n, i)]] for i in range(len(fg))]
        cls_p_feat = [classe_prevista(f, cl, sem_na) for f in fp_]
        cg = {k: cls_g_feat[i] for k, i in og.items()}
        cp = {k: cls_p_feat[i] for k, i in op.items()}
        pares, ids_g, ids_p = mi.parear(lg, lp)
        pg = set(pares[:, 0].astype(int).tolist()) if len(pares) else set()
        pp = set(pares[:, 1].astype(int).tolist()) if len(pares) else set()
        for g, p, _ in pares:
            conf[cg[int(g)], cp[int(p)]] += 1
        for g in ids_g:
            if int(g) not in pg:
                nao_par_gt[cg[int(g)]] += 1
        for p in ids_p:
            if int(p) not in pp:
                nao_par_pr[cp[int(p)]] += 1
        tp += len(pares)
        fp += len(ids_p) - len(pares)
        fn += len(ids_g) - len(pares)
        por_campo.append(dict(patch=n, lamina=l, gt=Counter(cls_g_feat), pred=Counter(cls_p_feat)))

    nomes = cl["ids"]
    n_gt = np.zeros(C, np.int64)
    for c in por_campo:
        for k, v in c["gt"].items():
            n_gt[k] += v
    analisaveis = [c for c in range(1, C) if c != id_na]
    anomalias = [cl["codigos"][a] for a in cl["anomalias"]]
    linhas_classe = []
    sub = conf[np.ix_(analisaveis, range(C))]
    f1_an = []
    for c in analisaveis:
        tp_c = conf[c, c]
        prev = sub[:, c].sum()
        verd = conf[c, :].sum()
        p, r = div(tp_c, prev), div(tp_c, verd)
        f1 = 0.0 if not tp_c else 2 * p * r / (p + r)
        reporta = n_gt[c] >= min_ex
        linhas_classe.append(dict(classe=nomes[c], n_gt_conjunto=int(n_gt[c]), pares_gt=int(verd),
                                  pares_previstos=int(prev), acertos=int(tp_c),
                                  precisao=r4(p) if reporta else None, revocacao=r4(r) if reporta else None,
                                  f1=r4(f1) if reporta else None,
                                  previsto_na=int(conf[c, id_na]),
                                  metricas="sim" if reporta else f"nao (< {min_ex} no GT; so contagens)"))
        if reporta and c in anomalias:
            f1_an.append(f1)
    f1_macro = mi.f1_macro_analisaveis(conf, n_gt, id_na, min_ex)
    classes_macro = [nomes[c] for c in analisaveis if n_gt[c] >= min_ex]

    na = None
    if not sem_na:
        a = conf[id_na, id_na]
        b = conf[id_na, :].sum() - a                       # GT NA, previsto analisavel
        c_ = conf[:, id_na].sum() - conf[0, id_na] - a     # GT analisavel, previsto NA
        d = conf[1:, 1:].sum() - a - b - c_
        p, r = div(a, a + c_), div(a, a + b)
        na = dict(pares=int(conf[1:, 1:].sum()), vp_na=int(a), fn_na=int(b), fp_na=int(c_), vn=int(d),
                  precisao_na=r4(p), revocacao_na=r4(r), f1_na=r4(2 * p * r / (p + r) if a else 0.0),
                  especificidade=r4(div(d, d + c_)), acuracia=r4(div(a + d, a + b + c_ + d)))

    # contagens por lamina e erro de contagem por campo
    laminas = sorted({c["lamina"] for c in por_campo})
    cont_lam = []
    for l in laminas + (["TOTAL"] if len(laminas) > 1 else []):
        cs = [c for c in por_campo if l == "TOTAL" or c["lamina"] == l]
        g = Counter()
        p_ = Counter()
        for c in cs:
            g.update(c["gt"])
            p_.update(c["pred"])
        an_g = sum(v for k, v in g.items() if k != id_na)
        an_p = sum(v for k, v in p_.items() if k != id_na)
        for k in range(1, C):
            fg_ = div(1000 * g[k], an_g) if k != id_na else None
            fpd = div(1000 * p_[k], an_p) if k != id_na else None
            cont_lam.append(dict(lamina=l, classe=nomes[k], gt=g[k], previsto=p_[k],
                                 erro_relativo=r4(div(p_[k] - g[k], g[k])),
                                 por_mil_analisaveis_gt=r4(fg_) if fg_ is not None else None,
                                 por_mil_analisaveis_previsto=r4(fpd) if fpd is not None else None,
                                 erro_relativo_por_mil=r4(div(fpd - fg_, fg_)) if fg_ else None))
        cont_lam.append(dict(lamina=l, classe="todos", gt=sum(g.values()), previsto=sum(p_.values()),
                             erro_relativo=r4(div(sum(p_.values()) - sum(g.values()), sum(g.values())))))
        cont_lam.append(dict(lamina=l, classe="analisaveis", gt=an_g, previsto=an_p,
                             erro_relativo=r4(div(an_p - an_g, an_g))))
    erro = []
    for k in list(range(1, C)) + ["todos", "analisaveis"]:
        def val(cnt):
            if k == "todos":
                return sum(cnt.values())
            if k == "analisaveis":
                return sum(v for kk, v in cnt.items() if kk != id_na)
            return cnt[k]
        dif = [val(c["pred"]) - val(c["gt"]) for c in por_campo]
        erro.append(dict(classe=nomes[k] if isinstance(k, int) else k, campos=len(dif),
                         mae_por_campo=r4(float(np.mean(np.abs(dif)))) if dif else None,
                         vies_medio_por_campo=r4(float(np.mean(dif))) if dif else None,
                         gt_medio_por_campo=r4(float(np.mean([val(c["gt"]) for c in por_campo]))) if dif else None))

    seg = dict(tp=tp, fp=fp, fn=fn, precisao=r4(div(tp, tp + fp)), revocacao=r4(div(tp, tp + fn)),
               f1=r4(div(tp, tp + 0.5 * fp + 0.5 * fn)))
    return dict(modo="sem_na" if sem_na else "com_na", campos=len(por_campo),
                f1_macro_analisaveis=r4(f1_macro), classes_no_f1_macro=classes_macro,
                f1_macro_anomalias=r4(float(np.mean(f1_an))) if f1_an else None,
                acuracia_pares_analisaveis=r4(div(np.trace(conf[np.ix_(analisaveis, analisaveis)]),
                                                  sub.sum())),
                deteccao=seg, na_binario=na, por_classe=linhas_classe, confusao=conf,
                nao_par_gt=nao_par_gt, nao_par_pr=nao_par_pr, contagens_lamina=cont_lam,
                erro_contagem=erro, por_campo=por_campo, n_gt=n_gt)


def gravar(res, out, cl, args, pred_dir):
    out.mkdir(parents=True, exist_ok=True)
    nomes = cl["ids"]
    C = len(nomes)

    def csv_dicts(nome, linhas):
        if not linhas:
            return
        cols = []
        for l in linhas:
            cols += [k for k in l if k not in cols]
        with open(out / nome, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, cols)
            w.writeheader()
            w.writerows(linhas)

    csv_dicts("por_classe.csv", res["por_classe"])
    csv_dicts("contagens_lamina.csv", res["contagens_lamina"])
    csv_dicts("erro_contagem.csv", res["erro_contagem"])
    if res["na_binario"]:
        csv_dicts("na_binario.csv", [res["na_binario"]])
    with open(out / "confusao.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["GT \\ previsto"] + [nomes[c] for c in range(1, C)] + ["nao_pareado"])
        for a in range(1, C):
            w.writerow([nomes[a]] + [int(res["confusao"][a, b]) for b in range(1, C)] + [int(res["nao_par_gt"][a])])
        w.writerow(["nao_pareado"] + [int(res["nao_par_pr"][b]) for b in range(1, C)] + [""])
    with open(out / "por_campo.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["patch", "lamina"] + [f"gt_{nomes[c]}" for c in range(1, C)]
                   + [f"prev_{nomes[c]}" for c in range(1, C)])
        for c in res["por_campo"]:
            w.writerow([c["patch"], c["lamina"]] + [c["gt"][k] for k in range(1, C)]
                       + [c["pred"][k] for k in range(1, C)])
    js = {k: v for k, v in res.items() if k not in ("confusao", "nao_par_gt", "nao_par_pr", "por_campo", "n_gt")}
    js["confusao_pares"] = res["confusao"][1:, 1:].tolist()
    js["previsoes"] = str(pred_dir)
    (out / "metricas.json").write_text(json.dumps(js, indent=1, ensure_ascii=False), encoding="utf-8")

    L = [f"Classificacao — modo {res['modo']}  ({res['campos']} campos; previsoes {pred_dir})",
         f"pareamento IoU > 0,5 (09): {res['deteccao']}",
         "",
         f"F1-MACRO DAS CLASSES ANALISAVEIS (a metrica que escolhe o modo, na validacao): "
         f"{res['f1_macro_analisaveis']}"
         f"   classes com >= {args.min_exemplos} no GT: {', '.join(res['classes_no_f1_macro'])}",
         f"F1-macro das anomalias: {res['f1_macro_anomalias']}   acuracia nos pares analisaveis: "
         f"{res['acuracia_pares_analisaveis']}",
         "",
         f"{'classe':<7}{'n GT':>6}{'pares':>7}{'prev':>6}{'acert':>7}{'prec':>8}{'rev':>8}{'F1':>8}{'->NA':>6}"]
    for c in res["por_classe"]:
        fmt = lambda v: f"{v:>8.3f}" if isinstance(v, float) else f"{'-':>8}"
        L.append(f"{c['classe']:<7}{c['n_gt_conjunto']:>6}{c['pares_gt']:>7}{c['pares_previstos']:>6}"
                 f"{c['acertos']:>7}{fmt(c['precisao'])}{fmt(c['revocacao'])}{fmt(c['f1'])}{c['previsto_na']:>6}")
    if res["na_binario"]:
        L += ["", f"NA x analisavel (pares): {res['na_binario']}"]
    L += ["", "contagens (todos os nucleos) e frequencia por 1000 analisaveis:",
          f"{'lamina':<7}{'classe':<12}{'GT':>6}{'prev':>6}{'err rel':>9}{'GT/1000':>9}{'prev/1000':>10}"]
    for c in res["contagens_lamina"]:
        g, p = c.get("por_mil_analisaveis_gt"), c.get("por_mil_analisaveis_previsto")
        L.append(f"{c['lamina']:<7}{c['classe']:<12}{c['gt']:>6}{c['previsto']:>6}"
                 f"{(c['erro_relativo'] if c['erro_relativo'] is not None else float('nan')):>9.3f}"
                 f"{(g if g is not None else float('nan')):>9.1f}{(p if p is not None else float('nan')):>10.1f}")
    L += ["", "erro de contagem por campo (MAE):  " + "  ".join(
        f"{e['classe']} {e['mae_por_campo']}" for e in res["erro_contagem"])]
    txt = "\n".join(L) + "\n"
    (out / "resumo.txt").write_text(txt, encoding="utf-8")
    return txt


def main():
    ap = argparse.ArgumentParser(description="avaliacao da classificacao BMCyt")
    ap.add_argument("--pred", required=True, help="pasta de geojson do inferir_teste.py")
    ap.add_argument("--out", required=True)
    ap.add_argument("--dados", help="pasta do preparar_dados.py (ex. ...\\c1)")
    ap.add_argument("--conjunto", choices=["teste", "val"], default="teste")
    ap.add_argument("--gt", action="append", help="LAMINA=pasta com png+geojson (sobrepoe --dados)")
    ap.add_argument("--rotulos", action="append", help="LAMINA=rotulos_<L>.csv (sobrepoe --dados)")
    ap.add_argument("--lista", help="txt com um patch por linha")
    ap.add_argument("--sem-na", action="store_true", help="classe = argmax sem o NA")
    ap.add_argument("--escolher-modo", action="store_true",
                    help="(validacao) roda os dois modos e grava a escolha em --meta")
    ap.add_argument("--meta", help="meta.json da execucao")
    ap.add_argument("--min-exemplos", type=int, default=10)
    ap.add_argument("--classes", default=str(ct.CLASSES_JSON))
    args = ap.parse_args()

    cl = ct.classes(args.classes)
    itens, rotulos = ler_conjunto(args, cl)
    pred_dir = Path(args.pred)
    out = Path(args.out)

    if args.escolher_modo:
        if args.conjunto != "val" or not args.dados:
            sys.exit("PARE: --escolher-modo so com --dados ... --conjunto val (a escolha nao pode olhar o teste)")
        if args.sem_na:
            sys.exit("PARE: --escolher-modo ja roda os dois modos")
        res = {}
        for sem_na in (False, True):
            r = avaliar(itens, rotulos, pred_dir, cl, sem_na, args.min_exemplos)
            print(gravar(r, out / f"classificacao_{r['modo']}", cl, args, pred_dir))
            res[r["modo"]] = r["f1_macro_analisaveis"]
        a, b = res["com_na"], res["sem_na"]
        escolha = "sem_na" if (b is not None and (a is None or b > a)) else "com_na"
        reg = dict(modo_classificacao=escolha, f1_macro_val=res, classes_no_f1_macro=r["classes_no_f1_macro"],
                   escolhido_em=f"validacao ({args.dados}, {len(itens)} campos)", previsoes=str(pred_dir))
        (out / "escolha_modo.json").write_text(json.dumps(reg, indent=1, ensure_ascii=False), encoding="utf-8")
        print("=" * 70)
        print(f"F1-macro das classes analisaveis na VALIDACAO:  com NA {a}   sem NA {b}")
        print(f"modo escolhido: {escolha}" + ("  (empate -> com_na)" if a == b else ""))
        if args.meta:
            mp = Path(args.meta)
            meta = json.loads(mp.read_text(encoding="utf-8"))
            meta.update(modo_classificacao=escolha, escolha_modo=reg)
            mp.write_text(json.dumps(meta, indent=1, ensure_ascii=False), encoding="utf-8")
            print(f"gravado em {mp}")
        return

    sem_na = args.sem_na
    if args.meta:
        meta = json.loads(Path(args.meta).read_text(encoding="utf-8"))
        modo = meta.get("modo_classificacao")
        if modo is None:
            sys.exit("PARE: o meta.json ainda nao tem modo_classificacao; rode antes com --escolher-modo na validacao")
        if args.sem_na and modo != "sem_na":
            sys.exit(f"PARE: --sem-na, mas o meta.json escolheu {modo}")
        sem_na = modo == "sem_na"
    r = avaliar(itens, rotulos, pred_dir, cl, sem_na, args.min_exemplos)
    print(gravar(r, out / f"classificacao_{r['modo']}", cl, args, pred_dir))


if __name__ == "__main__":
    main()
