"""
metricas_inst.py — pareamento de instancias e classe por instancia, usados na validacao
do treino (treinar.py), na inferencia (inferir_teste.py) e na avaliacao
(avaliar_classificacao.py). So numpy.

    parear()             pares (gt, pred) com IoU > 0.5, como o comparar() do
                         09_avaliar_segmentacao.py (acima de 0,5 o par e unico)
    medias_por_instancia()  media do softmax do ramo NC sobre os pixels de cada instancia
    classe_de_medias()   argmax da media entre as classes de nucleo (fundo fora; com
                         sem_na=True tambem sem o NA)
    classe_majoritaria() classe do GT de cada instancia (moda do type_map)
    Acumulador           soma TP/FP/FN/IoU binarios e por classe e a matriz de confusao dos
                         pares; resumo() da bPQ, F1, PQ por classe, mPQ+ e F1-macro
"""

import numpy as np

LIMIAR_IOU = 0.5


def parear(gt, pr, limiar=LIMIAR_IOU):
    """gt, pr: mapas de rotulo int (0 = fundo). Devolve (pares, ids_gt, ids_pred) com
    pares = array (k, 3): id_gt, id_pred, iou. Instancia toda encoberta nao conta."""
    gt = np.asarray(gt, np.int64)
    pr = np.asarray(pr, np.int64)
    ag = np.bincount(gt.ravel())
    ap = np.bincount(pr.ravel())
    ids_g = np.flatnonzero(ag[1:]) + 1
    ids_p = np.flatnonzero(ap[1:]) + 1
    m = (gt > 0) & (pr > 0)
    if not m.any():
        return np.zeros((0, 3)), ids_g, ids_p
    base = len(ap)
    cod, inter = np.unique(gt[m] * base + pr[m], return_counts=True)
    g, p = cod // base, cod % base
    iou = inter / (ag[g] + ap[p] - inter)
    sel = iou > limiar
    return np.stack([g[sel], p[sel], iou[sel]], 1), ids_g, ids_p


def medias_por_instancia(inst, probs):
    """inst (H, W) int; probs (C, H, W) softmax. Devolve (ids, medias (n, C))."""
    inst = np.asarray(inst, np.int64)
    ids = np.unique(inst)
    ids = ids[ids > 0]
    if not len(ids):
        return ids, np.zeros((0, probs.shape[0]))
    lin = inst.ravel()
    n = int(lin.max()) + 1
    cont = np.bincount(lin, minlength=n).astype(np.float64)
    med = np.stack([np.bincount(lin, weights=probs[c].ravel().astype(np.float64), minlength=n)
                    for c in range(probs.shape[0])], 1)
    return ids, med[ids] / cont[ids, None]


def classe_de_medias(medias, id_na=None, sem_na=False):
    """argmax das medias entre as classes 1..C-1 (o fundo nunca e escolhido: a instancia ja
    foi detectada como nucleo pelo ramo NP); sem_na tira tambem o NA"""
    m = np.array(medias, np.float64, copy=True)
    if m.ndim == 1:
        m = m[None]
    m[:, 0] = -np.inf
    if sem_na and id_na is not None:
        m[:, id_na] = -np.inf
    return m.argmax(1)


def classe_majoritaria(inst, tipo):
    """{id: classe} pela moda do type_map dentro de cada instancia do GT"""
    inst = np.asarray(inst, np.int64).ravel()
    tipo = np.asarray(tipo, np.int64).ravel()
    sel = inst > 0
    if not sel.any():
        return {}
    nt = int(tipo.max()) + 1
    cod, n = np.unique(inst[sel] * nt + tipo[sel], return_counts=True)
    ids, cls = cod // nt, cod % nt
    out = {}
    for i, c, k in sorted(zip(ids, cls, n), key=lambda t: (t[0], -t[2], t[1])):
        out.setdefault(int(i), int(c))
    return out


def div(a, b):
    return a / b if b else float("nan")


class Acumulador:
    """Acumula, recorte a recorte (ou campo a campo), o pareamento binario e por classe.
    Classe c (1..C-1): TP_c = pares com GT c e previsao c; FP_c = previsoes c fora disso;
    FN_c = GT c fora disso (equivale a parear so as instancias da classe c, porque acima de
    IoU 0,5 o par e unico)."""

    def __init__(self, n_classes, id_na=None):
        self.C = n_classes
        self.id_na = id_na
        self.tp = self.fp = self.fn = 0
        self.soma_iou = 0.0
        self.n_gt = np.zeros(n_classes, np.int64)
        self.n_pred = np.zeros(n_classes, np.int64)
        self.tp_c = np.zeros(n_classes, np.int64)
        self.iou_c = np.zeros(n_classes)
        self.conf = np.zeros((n_classes, n_classes), np.int64)   # linhas GT, colunas previsao

    def adicionar(self, inst_gt, cls_gt, inst_pr, cls_pr):
        """cls_gt, cls_pr: {id: classe}"""
        pares, ids_g, ids_p = parear(inst_gt, inst_pr)
        tp = len(pares)
        self.tp += tp
        self.fp += len(ids_p) - tp
        self.fn += len(ids_g) - tp
        self.soma_iou += float(pares[:, 2].sum()) if tp else 0.0
        for g in ids_g:
            self.n_gt[cls_gt[int(g)]] += 1
        for p in ids_p:
            self.n_pred[cls_pr[int(p)]] += 1
        for g, p, iou in pares:
            a, b = cls_gt[int(g)], cls_pr[int(p)]
            self.conf[a, b] += 1
            if a == b:
                self.tp_c[a] += 1
                self.iou_c[a] += iou

    def resumo(self, min_exemplos=10, nomes=None):
        nomes = nomes or {c: str(c) for c in range(self.C)}
        f1 = div(self.tp, self.tp + 0.5 * self.fp + 0.5 * self.fn)
        sq = div(self.soma_iou, self.tp)
        r = dict(nucleos_gt=int(self.n_gt[1:].sum()), previstos=int(self.n_pred[1:].sum()),
                 tp=self.tp, fp=self.fp, fn=self.fn,
                 precisao=div(self.tp, self.tp + self.fp), revocacao=div(self.tp, self.tp + self.fn),
                 f1_det=f1, sq=sq, bpq=(f1 * sq if self.tp else 0.0))
        pqs, f1s = [], []
        for c in range(1, self.C):
            tp, ng, npd = self.tp_c[c], self.n_gt[c], self.n_pred[c]
            fp, fn = npd - tp, ng - tp
            f1c = div(tp, tp + 0.5 * fp + 0.5 * fn)
            pq = (f1c * div(self.iou_c[c], tp)) if tp else (0.0 if ng else float("nan"))
            r[f"pq_{nomes[c]}"] = pq
            r[f"n_gt_{nomes[c]}"] = int(ng)
            if ng >= min_exemplos:
                pqs.append(pq)
        r["mpq_mais"] = float(np.mean(pqs)) if pqs else float("nan")
        r["classes_no_mpq"] = int(len(pqs))
        # classificacao nos pares: acuracia e F1-macro das classes analisaveis (GT nao NA),
        # previsao NA num GT analisavel conta como erro da classe verdadeira
        tot = self.conf[1:, 1:].sum()
        r["acuracia_pares"] = div(np.trace(self.conf[1:, 1:]), tot)
        r["f1_macro_analisaveis"] = f1_macro_analisaveis(self.conf, self.n_gt, self.id_na,
                                                         min_exemplos)
        return r


def f1_macro_analisaveis(conf, n_gt, id_na, min_exemplos=10):
    """F1-macro nos pares com GT analisavel (GT != NA), nas classes analisaveis com
    >= min_exemplos nucleos no GT. Linhas da matriz = GT, colunas = previsao. Uma previsao NA
    (ou de outra classe) num GT da classe c e erro de c (revocacao); precisao de c = pares
    corretos / pares previstos c com GT analisavel."""
    conf = np.asarray(conf)
    C = conf.shape[0]
    linhas = [c for c in range(1, C) if c != id_na]
    sub = conf[np.ix_(linhas, range(C))]          # so GT analisavel
    f1s = []
    for c in linhas:
        if n_gt[c] < min_exemplos:
            continue
        tp = conf[c, c]
        prev = sub[:, c].sum()
        verd = conf[c, :].sum()
        p, rv = div(tp, prev), div(tp, verd)
        f1s.append(0.0 if not tp else 2 * p * rv / (p + rv))
    return float(np.mean(f1s)) if f1s else float("nan")
