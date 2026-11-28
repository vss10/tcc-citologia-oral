"""
07_finetune_unet.py — fine-tuning da U-Net++ com as correcoes do QuPath.

Diferenca central em relacao ao train_seg.py: ele DESCARTA recortes sem nucleo
(min_mask_pixels=50). Aqui isso seria fatal. O falso positivo dominante em 9L e
material cristalino e detrito, e o que ensina o modelo a nao marcar cristal sao
justamente os recortes VAZIOS de um patch que o anotador limpou. Sem negativos
o modelo so aprende "como e um nucleo", nunca "o que nao e".

Aqui os negativos entram numa proporcao controlada (--frac-neg), priorizando os
mais dificeis: recorte vazio mas com MUITO material corado (cristal, dobra,
queratina) vale mais que recorte de fundo branco, que nao ensina nada.

Uso:
    python 07_finetune_unet.py --dados treino_ft --ckpt unet_plus_best.pth \\
        --out unet_ft.pth --epocas 30
"""

import argparse
import json
import random
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)


def geojson_para_mascara(caminho, h, w):
    d = json.load(open(caminho, encoding="utf-8"))
    feats = d.get("features", d) if isinstance(d, dict) else d
    m = np.zeros((h, w), np.uint8)
    for f in feats:
        g = f.get("geometry") or {}
        tipo = g.get("type")
        if tipo == "Polygon":
            polys = [g["coordinates"]]
        elif tipo == "MultiPolygon":
            polys = g["coordinates"]
        else:
            continue
        for poly in polys:
            if not poly:
                continue
            ext = np.round(np.array(poly[0], np.float64)).astype(np.int32)
            cv2.fillPoly(m, [ext], 1)
            for buraco in poly[1:]:
                cv2.fillPoly(m, [np.round(np.array(buraco, np.float64)).astype(np.int32)], 0)
    return m


def recortes(img, msk, lado, passo, frac_neg):
    """Positivos: todo recorte com nucleo.

    Negativos: os mais CORADOS entre os vazios. Fundo branco nao ensina nada;
    cristal e dobra sao exatamente onde o modelo erra hoje.
    """
    H, W = img.shape[:2]
    pos, neg = [], []
    for y in range(0, max(H - lado, 0) + 1, passo):
        for x in range(0, max(W - lado, 0) + 1, passo):
            mp = msk[y:y + lado, x:x + lado]
            ip = img[y:y + lado, x:x + lado]
            if mp.sum() >= 50:
                pos.append((ip.copy(), mp.copy()))
            else:
                cinza = cv2.cvtColor(ip, cv2.COLOR_BGR2GRAY)
                neg.append((float((cinza < 215).mean()), ip.copy(), mp.copy()))
    neg.sort(key=lambda t: -t[0])
    n_neg = int(round(len(pos) * frac_neg)) if pos else min(len(neg), 8)
    return pos, [(a, b) for _, a, b in neg[:n_neg]]


class DS(Dataset):
    def __init__(self, pares, lado, passo, frac_neg, aug):
        self.aug = aug
        self.itens = []
        n_pos = n_neg = 0
        for img_p, gj_p in pares:
            bgr = cv2.imread(str(img_p))
            if bgr is None:
                continue
            m = geojson_para_mascara(gj_p, bgr.shape[0], bgr.shape[1])
            p, n = recortes(bgr, m, lado, passo, frac_neg)
            self.itens += p + n
            n_pos += len(p)
            n_neg += len(n)
        print(f"    {n_pos} recortes com nucleo + {n_neg} negativos dificeis "
              f"= {len(self.itens)}")

    def __len__(self):
        return len(self.itens)

    def __getitem__(self, i):
        bgr, m = self.itens[i]
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        m = m.astype(np.float32)
        if self.aug:
            if random.random() > 0.5:
                rgb, m = np.fliplr(rgb).copy(), np.fliplr(m).copy()
            if random.random() > 0.5:
                rgb, m = np.flipud(rgb).copy(), np.flipud(m).copy()
            k = random.randint(0, 3)
            if k:
                rgb, m = np.rot90(rgb, k).copy(), np.rot90(m, k).copy()
            if random.random() > 0.5:
                rgb = np.clip(rgb * random.uniform(0.85, 1.15)
                              + random.uniform(-0.05, 0.05), 0.0, 1.0)
            # escala +-25%: lamina nova pode ter nucleo de tamanho diferente
            if random.random() > 0.5:
                s = random.uniform(0.75, 1.25)
                h, w = rgb.shape[:2]
                r2 = cv2.resize(rgb, None, fx=s, fy=s, interpolation=cv2.INTER_LINEAR)
                m2 = cv2.resize(m, None, fx=s, fy=s, interpolation=cv2.INTER_NEAREST)
                if s > 1:
                    y0, x0 = (r2.shape[0] - h) // 2, (r2.shape[1] - w) // 2
                    rgb, m = r2[y0:y0 + h, x0:x0 + w], m2[y0:y0 + h, x0:x0 + w]
                else:
                    py, px = h - r2.shape[0], w - r2.shape[1]
                    rgb = cv2.copyMakeBorder(r2, 0, py, 0, px, cv2.BORDER_REFLECT)
                    m = cv2.copyMakeBorder(m2, 0, py, 0, px, cv2.BORDER_CONSTANT, value=0)
        rgb = (rgb - MEAN) / STD
        return (torch.from_numpy(np.ascontiguousarray(rgb)).permute(2, 0, 1),
                torch.from_numpy(np.ascontiguousarray(m)).unsqueeze(0))


class Perda(nn.Module):
    """BCE em TODOS os recortes + Dice SO nos que tem nucleo.

    Por que o Dice nao pode entrar nos recortes vazios: com alvo todo zero, o
    termo vira 1 - 1/(pred.sum() + 1), que e minimizado empurrando pred.sum()
    para zero. Com metade do lote vazia esse empurrao domina e o modelo colapsa
    para "nao existe nucleo em lugar nenhum" — foi exatamente o que aconteceu na
    primeira tentativa (val_dice exatamente 0.5000). O sinal negativo continua
    chegando, mas pela BCE, que e bem comportada em alvo vazio.
    """

    def __init__(self, pos_weight=10.0, w_dice=0.7):
        super().__init__()
        # Nucleo ocupa 0.1-0.3% dos pixels do patch. Sem pos_weight a BCE
        # minimiza prevendo zero em tudo, e foi o que aconteceu: o modelo caiu
        # de dice 0.88 para 0.00 em uma epoca.
        self.bce = nn.BCEWithLogitsLoss(
            pos_weight=torch.tensor(float(pos_weight)))
        self.w_dice = w_dice

    def forward(self, logits, alvo):
        if self.bce.pos_weight.device != logits.device:
            self.bce.pos_weight = self.bce.pos_weight.to(logits.device)
        bce = self.bce(logits, alvo)
        b = alvo.size(0)
        pr = torch.sigmoid(logits).view(b, -1)
        al = alvo.view(b, -1)
        tem = al.sum(1) > 0
        if tem.any():
            # Dice AGRUPADO sobre os positivos do lote, como no treino original.
            # Por amostra ele fica ruidoso demais com nucleo tao pequeno.
            p, a = pr[tem].reshape(-1), al[tem].reshape(-1)
            dice = 1 - (2 * (p * a).sum() + 1) / (p.sum() + a.sum() + 1)
        else:
            dice = logits.sum() * 0.0
        return (1 - self.w_dice) * bce + self.w_dice * dice


def avaliar(logits, alvo, thr=0.5):
    """Devolve (soma_dice_pos, n_pos, soma_objetos_espurios, n_neg).

    Separar as duas coisas e essencial: misturar positivos e negativos numa
    metrica so produz o 0.5 enganoso. Aqui `dice_pos` mede qualidade no nucleo
    real e `fp_obj` conta quantos objetos o modelo inventa num recorte vazio,
    que e exatamente o erro que estamos tentando matar.
    """
    b = alvo.size(0)
    p = (torch.sigmoid(logits) >= thr).float()
    pf = p.view(b, -1)
    af = alvo.view(b, -1)
    tem = af.sum(1) > 0
    sd = n_pos = 0.0
    if tem.any():
        d = (2 * (pf[tem] * af[tem]).sum(1) + 1e-7) / (pf[tem].sum(1) + af[tem].sum(1) + 1e-7)
        sd = float(d.sum())
        n_pos = int(tem.sum())
    s_fp = n_neg = 0.0
    vazio = ~tem
    if vazio.any():
        import cv2 as _cv
        pn = p[vazio].squeeze(1).detach().cpu().numpy().astype(np.uint8)
        for m in pn:
            n_cc, _ = _cv.connectedComponents(m, connectivity=8)
            s_fp += max(0, n_cc - 1)
        n_neg = int(vazio.sum())
    return sd, n_pos, s_fp, n_neg


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dados", required=True, help="pasta com pares png+geojson")
    ap.add_argument("--ckpt", required=True, help="checkpoint de partida")
    ap.add_argument("--out", default="unet_ft.pth")
    ap.add_argument("--epocas", type=int, default=30)
    ap.add_argument("--lote", type=int, default=8)
    ap.add_argument("--lr", type=float, default=3e-5,
                    help="bem menor que o treino do zero: isto e fine-tuning de "
                         "um modelo que ja funciona, e lr alto o destroi")
    ap.add_argument("--pos-weight", type=float, default=10.0,
                    help="peso da classe nucleo na BCE. Nucleo e 0.1-0.3%% dos "
                         "pixels; sem isto a rede colapsa para prever zero")
    ap.add_argument("--w-dice", type=float, default=0.7,
                    help="peso do Dice na perda. Alto porque o Dice e o termo "
                         "robusto a desbalanceamento")
    ap.add_argument("--lado", type=int, default=256)
    ap.add_argument("--passo", type=int, default=128)
    ap.add_argument("--frac-neg", type=float, default=0.5,
                    help="negativos dificeis por positivo. Suba se o modelo "
                         "continuar marcando cristal; baixe se ele parar de "
                         "achar nucleo")
    ap.add_argument("--val", type=float, default=0.2)
    ap.add_argument("--semente", type=int, default=42)
    ap.add_argument("--acum", type=int, default=4,
                    help="acumulacao de gradiente. Lote efetivo = lote * acum. "
                         "Numa GTX 1650 (4 GB) lote 8 estoura; use lote 2 acum 4")
    ap.add_argument("--amp", action="store_true",
                    help="liga precisao mista (fp16). Desligada por padrao: "
                         "economiza memoria mas adiciona uma variavel a mais "
                         "quando o treino esta instavel")
    args = ap.parse_args()

    import segmentation_models_pytorch as smp

    random.seed(args.semente)
    np.random.seed(args.semente)
    torch.manual_seed(args.semente)

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("dispositivo:", dev)

    d = Path(args.dados)
    pares = [(d / f"{g.stem}.png", g) for g in sorted(d.glob("*.geojson"))
             if (d / f"{g.stem}.png").exists()]
    if not pares:
        raise SystemExit("nenhum par png+geojson em " + str(d))

    rnd = random.Random(args.semente)
    rnd.shuffle(pares)
    corte = max(1, int(len(pares) * args.val))
    val_p, tr_p = pares[:corte], pares[corte:]
    print(f"{len(pares)} patches -> treino {len(tr_p)} / validacao {len(val_p)}")
    print("  treino:")
    tr = DS(tr_p, args.lado, args.passo, args.frac_neg, True)
    print("  validacao:")
    va = DS(val_p, args.lado, args.lado, args.frac_neg, False)

    ck = torch.load(args.ckpt, map_location=dev)
    net = getattr(smp, ck["arch"])(encoder_name=ck["encoder_name"],
                                   encoder_weights=None,
                                   in_channels=ck["in_channels"],
                                   classes=ck["classes"])
    net.load_state_dict(ck["model_state_dict"], strict=True)
    net = net.to(dev)
    print(f"partindo de {args.ckpt} "
          f"(val_dice original {ck.get('val_dice', float('nan')):.4f})")

    dl_t = DataLoader(tr, batch_size=args.lote, shuffle=True, num_workers=0,
                      pin_memory=True)
    dl_v = DataLoader(va, batch_size=args.lote, shuffle=False, num_workers=0,
                      pin_memory=True)
    opt = torch.optim.Adam(net.parameters(), lr=args.lr, weight_decay=1e-5)
    sch = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="max", factor=0.5,
                                                     patience=4)
    crit = Perda(pos_weight=args.pos_weight, w_dice=args.w_dice)

    usar_amp = args.amp and dev.type == "cuda"
    escala = torch.cuda.amp.GradScaler(enabled=usar_amp)
    print(f"lote {args.lote} x acum {args.acum} = efetivo {args.lote * args.acum}"
          f"   amp={'sim' if usar_amp else 'nao'}")

    def medir():
        net.eval()
        sd = np_ = sfp = nn_ = 0.0
        with torch.no_grad():
            for x, y in dl_v:
                with torch.cuda.amp.autocast(enabled=usar_amp):
                    o = net(x.to(dev))
                a, b_, c, d_ = avaliar(o.float(), y.to(dev))
                sd += a; np_ += b_; sfp += c; nn_ += d_
        return sd / max(np_, 1), sfp / max(nn_, 1)

    d0, f0 = medir()
    print(f"ANTES do treino:  dice_nucleo={d0:.4f}  falsos/recorte_vazio={f0:.2f}")
    if d0 < 0.3:
        raise SystemExit("o modelo de partida ja vai mal nesta validacao — "
                         "confira as mascaras antes de treinar")
    melhor, sem_melhora = d0 - 0.10 * f0, 0
    print(f"  score de partida: {melhor:.4f}  (so salva se superar)")

    for ep in range(1, args.epocas + 1):
        net.train()
        soma = 0.0
        opt.zero_grad()
        for passo_i, (x, y) in enumerate(dl_t):
            x, y = x.to(dev), y.to(dev)
            with torch.cuda.amp.autocast(enabled=usar_amp):
                perda = crit(net(x), y)
            escala.scale(perda / args.acum).backward()
            if (passo_i + 1) % args.acum == 0 or (passo_i + 1) == len(dl_t):
                escala.unscale_(opt)
                nn.utils.clip_grad_norm_(net.parameters(), 1.0)
                escala.step(opt)
                escala.update()
                opt.zero_grad()
            soma += perda.item() * x.size(0)
            del x, y, perda
        dice_pos, fp_obj = medir()
        # score penaliza objeto espurio: e o erro que estamos tentando matar
        score = dice_pos - 0.10 * fp_obj
        sch.step(score)
        marca = ""
        if score > melhor:
            melhor, sem_melhora = score, 0
            salvar = {k: v for k, v in ck.items() if k != "model_state_dict"}
            salvar.update({"model_state_dict": net.state_dict(), "epoch": ep,
                           "val_dice": dice_pos, "fp_por_recorte_vazio": fp_obj,
                           "score": score, "finetuned_de": str(args.ckpt),
                           "n_patches_treino": len(tr_p)})
            torch.save(salvar, args.out)
            marca = "  <- salvo"
        else:
            sem_melhora += 1
        print(f"epoca {ep:03d}/{args.epocas}  loss={soma / max(len(tr), 1):.4f}  "
              f"dice_nucleo={dice_pos:.4f}  falsos/recorte_vazio={fp_obj:.2f}"
              f"  score={score:.4f}{marca}")
        if sem_melhora >= 8:
            print("early stopping")
            break

    print(f"\nmelhor score: {melhor:.4f}  ->  {args.out}")
    print("Agora regere as pre-anotacoes dos patches que faltam com "
          "02b_preanotar_unet.py --modelo " + args.out)


if __name__ == "__main__":
    main()
