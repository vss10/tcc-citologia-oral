"""
train_segmentation.py

Treina U-Net++ com encoder EfficientNet-B1 do zero para segmentação
de núcleos em imagens citológicas 2048×2048.

Estratégia:
  - Patches 256×256 extraídos via sliding window (stride 256 no treino)
  - Rasterização dos polígonos GeoJSON em máscaras binárias
  - Split 80/20 por imagem (sem vazamento)
  - Loss: 0.5 * BCE + 0.5 * Dice
  - LR scheduler: ReduceLROnPlateau
  - Early stopping por val_dice

Estrutura esperada do dataset:
    data_dir/
        imagem1.png  +  imagem1.geojson
        imagem2.png  +  imagem2.geojson
        ...

Uso:
    python train_segmentation.py \
        --data_dir  /caminho/para/dataset \
        --output_dir ./seg_output \
        --epochs 40 \
        --batch_size 8 \
        --lr 1e-3 \
        --patch_size 256 \
        --stride 256
"""

import argparse
import json
import random
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
import segmentation_models_pytorch as smp
from shapely.geometry import shape
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm


# ══════════════════════════════════════════════════════════
# Reprodutibilidade
# ══════════════════════════════════════════════════════════

def seed_everything(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


# ══════════════════════════════════════════════════════════
# GeoJSON → máscara binária
# ══════════════════════════════════════════════════════════

def geojson_to_mask(geojson_path: Path, height: int, width: int) -> np.ndarray:
    with open(geojson_path) as f:
        data = json.load(f)

    mask = np.zeros((height, width), dtype=np.uint8)

    for feat in data.get("features", []):
        try:
            poly = shape(feat["geometry"])
        except Exception:
            continue

        polys = [poly] if poly.geom_type == "Polygon" \
                else list(poly.geoms) if poly.geom_type == "MultiPolygon" \
                else []

        for p in polys:
            coords = np.array(p.exterior.coords, dtype=np.int32)
            cv2.fillPoly(mask, [coords], 1)

    return mask


# ══════════════════════════════════════════════════════════
# Extração de patches
# ══════════════════════════════════════════════════════════

def extract_patches(image: np.ndarray, mask: np.ndarray,
                    patch_size: int, stride: int,
                    min_mask_pixels: int = 50):
    """
    Extrai pares (patch_img, patch_mask).
    Descarta patches com menos de min_mask_pixels de núcleo.
    """
    H, W = image.shape[:2]
    patches = []

    ys = list(range(0, H - patch_size + 1, stride))
    xs = list(range(0, W - patch_size + 1, stride))

    if not ys or ys[-1] + patch_size < H:
        ys.append(max(0, H - patch_size))
    if not xs or xs[-1] + patch_size < W:
        xs.append(max(0, W - patch_size))

    for y in ys:
        for x in xs:
            img_p  = image[y:y + patch_size, x:x + patch_size]
            mask_p = mask[y:y + patch_size, x:x + patch_size]

            if int(mask_p.sum()) < min_mask_pixels:
                continue

            patches.append((img_p.copy(), mask_p.copy()))

    return patches


# ══════════════════════════════════════════════════════════
# Dataset
# ══════════════════════════════════════════════════════════

# Normalização ImageNet (mesmo usada pelo encoder pré-treinado)
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD  = np.array([0.229, 0.224, 0.225], dtype=np.float32)


class NucleusDataset(Dataset):
    def __init__(self, pairs: list, patch_size: int, stride: int,
                 augment: bool = False):
        self.augment = augment
        self.patches = []

        print(f"  Extraindo patches de {len(pairs)} imagens "
              f"(patch={patch_size}px, stride={stride}px)...")

        for img_path, gj_path in tqdm(pairs, leave=False):
            img_bgr = cv2.imread(str(img_path))
            if img_bgr is None:
                print(f"  [AVISO] Não consegui ler {img_path.name}, pulando.")
                continue

            H, W = img_bgr.shape[:2]
            mask  = geojson_to_mask(gj_path, H, W)
            ps    = extract_patches(img_bgr, mask, patch_size, stride)
            self.patches.extend(ps)

        print(f"  Total de patches com núcleos: {len(self.patches)}")

    def __len__(self):
        return len(self.patches)

    def __getitem__(self, idx):
        img_bgr, mask = self.patches[idx]

        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        mask    = mask.astype(np.float32)

        if self.augment:
            img_rgb, mask = self._augment(img_rgb, mask)

        # Normalização ImageNet
        img_rgb = (img_rgb - MEAN) / STD

        img_t  = torch.from_numpy(img_rgb).permute(2, 0, 1)
        mask_t = torch.from_numpy(mask).unsqueeze(0)
        return img_t, mask_t

    @staticmethod
    def _augment(img: np.ndarray, mask: np.ndarray):
        # Flip horizontal
        if random.random() > 0.5:
            img  = np.fliplr(img).copy()
            mask = np.fliplr(mask).copy()
        # Flip vertical
        if random.random() > 0.5:
            img  = np.flipud(img).copy()
            mask = np.flipud(mask).copy()
        # Rotação 90°
        k = random.randint(0, 3)
        if k:
            img  = np.rot90(img,  k).copy()
            mask = np.rot90(mask, k).copy()
        # Brilho / contraste leve
        if random.random() > 0.5:
            alpha = random.uniform(0.85, 1.15)
            beta  = random.uniform(-0.05, 0.05)
            img   = np.clip(img * alpha + beta, 0.0, 1.0)
        # Gaussian blur leve
        if random.random() > 0.7:
            img = cv2.GaussianBlur(img, (3, 3), 0)
        return img, mask


# ══════════════════════════════════════════════════════════
# Modelo
# ══════════════════════════════════════════════════════════

def build_model(device: torch.device) -> nn.Module:
    model = smp.UnetPlusPlus(
        encoder_name    = "efficientnet-b1",
        encoder_weights = "imagenet",
        in_channels     = 3,
        classes         = 1,
        activation      = None,   # sigmoid aplicado dentro da loss
    )
    total = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Parâmetros treináveis: {total:,}")
    return model.to(device)


# ══════════════════════════════════════════════════════════
# Loss e métricas
# ══════════════════════════════════════════════════════════

class DiceLoss(nn.Module):
    def __init__(self, smooth=1.0):
        super().__init__()
        self.smooth = smooth

    def forward(self, logits, targets):
        probs   = torch.sigmoid(logits).view(-1)
        targets = targets.view(-1)
        inter   = (probs * targets).sum()
        return 1.0 - (2.0 * inter + self.smooth) / \
               (probs.sum() + targets.sum() + self.smooth)


class CombinedLoss(nn.Module):
    def __init__(self, bce_weight=0.5, dice_weight=0.5):
        super().__init__()
        self.bce  = nn.BCEWithLogitsLoss()
        self.dice = DiceLoss()
        self.bce_w  = bce_weight
        self.dice_w = dice_weight

    def forward(self, logits, targets):
        return self.bce_w * self.bce(logits, targets) + \
               self.dice_w * self.dice(logits, targets)


def dice_score(logits, targets, threshold=0.5, smooth=1e-7):
    pred    = (torch.sigmoid(logits) >= threshold).float().view(logits.size(0), -1)
    targets = targets.view(targets.size(0), -1)
    inter   = (pred * targets).sum(dim=1)
    denom   = pred.sum(dim=1) + targets.sum(dim=1)
    return float(((2 * inter + smooth) / (denom + smooth)).mean())


def iou_score(logits, targets, threshold=0.5, smooth=1e-7):
    pred    = (torch.sigmoid(logits) >= threshold).float().view(logits.size(0), -1)
    targets = targets.view(targets.size(0), -1)
    inter   = (pred * targets).sum(dim=1)
    union   = pred.sum(dim=1) + targets.sum(dim=1) - inter
    return float(((inter + smooth) / (union + smooth)).mean())


# ══════════════════════════════════════════════════════════
# Treino / Validação
# ══════════════════════════════════════════════════════════

def run_epoch(model, loader, criterion, optimizer, device, is_train: bool,
             accum_steps: int = 1):
    """
    accum_steps > 1 ativa gradient accumulation: acumula gradientes de
    `accum_steps` mini-batches antes de dar optimizer.step(), simulando
    um batch efetivo de (batch_size * accum_steps) sem gastar mais VRAM.
    """
    model.train() if is_train else model.eval()

    total_loss, dices, ious = 0.0, [], []
    ctx = torch.enable_grad() if is_train else torch.no_grad()

    if is_train:
        optimizer.zero_grad()

    with ctx:
        for step, (imgs, masks) in enumerate(tqdm(
                loader, leave=False, desc="  train" if is_train else "  val  ")):
            imgs, masks = imgs.to(device), masks.to(device)

            logits = model(imgs)
            loss   = criterion(logits, masks)

            if is_train:
                # Normaliza a loss pelo número de passos acumulados
                (loss / accum_steps).backward()

                is_last_batch = (step + 1) == len(loader)
                if (step + 1) % accum_steps == 0 or is_last_batch:
                    nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                    optimizer.step()
                    optimizer.zero_grad()

            total_loss += loss.item() * imgs.size(0)
            dices.append(dice_score(logits, masks))
            ious.append(iou_score(logits, masks))

    n = len(loader.dataset)
    return total_loss / n, float(np.mean(dices)), float(np.mean(ious))


# ══════════════════════════════════════════════════════════
# Main
# ══════════════════════════════════════════════════════════

def main(args):
    seed_everything(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Dispositivo: {device}")
    if device.type == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)}")
        print(f"VRAM: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # ── Encontra pares ───────────────────────────────────
    data_dir = Path(args.data_dir)
    geojson_files = sorted(data_dir.rglob("*.geojson"))

    pairs = []
    for gj in geojson_files:
        for ext in [".png", ".jpg", ".jpeg", ".tif", ".tiff"]:
            img = gj.with_suffix(ext)
            if img.exists():
                pairs.append((img, gj))
                break

    if not pairs:
        raise FileNotFoundError(f"Nenhum par imagem+geojson encontrado em {data_dir}")

    print(f"\nPares encontrados: {len(pairs)}")

    # ── Split por imagem ─────────────────────────────────
    train_pairs, val_pairs = train_test_split(
        pairs, test_size=args.val_size, random_state=42, shuffle=True)
    print(f"Treino: {len(train_pairs)} imagens | Val: {len(val_pairs)} imagens")

    # ── Datasets e DataLoaders ───────────────────────────
    print("\nPreparando dataset de treino:")
    train_ds = NucleusDataset(train_pairs, args.patch_size, args.stride, augment=True)

    print("\nPreparando dataset de validação:")
    val_ds   = NucleusDataset(val_pairs, args.patch_size,
                              stride=args.patch_size,   # sem overlap na val
                              augment=False)

    train_loader = DataLoader(train_ds, batch_size=args.batch_size,
                              shuffle=True,  num_workers=0, pin_memory=True)
    val_loader   = DataLoader(val_ds,   batch_size=args.batch_size,
                              shuffle=False, num_workers=0, pin_memory=True)

    # ── Modelo ───────────────────────────────────────────
    print("\nConstruindo modelo...")
    model = build_model(device)

    # ── Otimizador e scheduler ───────────────────────────
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=1e-5)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="max", factor=0.5, patience=5, verbose=True)

    criterion = CombinedLoss(bce_weight=0.5, dice_weight=0.5)

    # ── Loop de treino ───────────────────────────────────
    best_val_dice   = 0.0
    epochs_no_improve = 0
    history = []

    print(f"\nIniciando treino: {args.epochs} épocas | "
          f"batch={args.batch_size} x accum={args.accum_steps} "
          f"(efetivo={args.batch_size * args.accum_steps}) | "
          f"lr={args.lr} | patch={args.patch_size}px\n")

    for epoch in range(1, args.epochs + 1):
        t0 = time.time()

        train_loss, train_dice, train_iou = run_epoch(
            model, train_loader, criterion, optimizer, device,
            is_train=True, accum_steps=args.accum_steps)

        val_loss, val_dice, val_iou = run_epoch(
            model, val_loader, criterion, optimizer, device,
            is_train=False, accum_steps=1)

        scheduler.step(val_dice)
        elapsed = time.time() - t0

        print(f"Época {epoch:03d}/{args.epochs} | "
              f"train_loss={train_loss:.4f} dice={train_dice:.4f} iou={train_iou:.4f} | "
              f"val_loss={val_loss:.4f}  dice={val_dice:.4f}  iou={val_iou:.4f} | "
              f"{elapsed/60:.1f}min")

        history.append(dict(
            epoch=epoch,
            train_loss=train_loss, train_dice=train_dice, train_iou=train_iou,
            val_loss=val_loss,     val_dice=val_dice,     val_iou=val_iou,
        ))

        # Salva melhor modelo
        if val_dice > best_val_dice:
            best_val_dice = val_dice
            epochs_no_improve = 0
            torch.save({
                "model_state_dict": model.state_dict(),
                "epoch": epoch,
                "val_dice": val_dice,
                "val_iou": val_iou,
                "arch": "UnetPlusPlus",
                "encoder_name": "efficientnet-b1",
                "in_channels": 3,
                "classes": 1,
                "patch_size": args.patch_size,
            }, output_dir / "unet_best.pth")
            print(f"  ✓ Melhor modelo salvo (val_dice={val_dice:.4f})")
        else:
            epochs_no_improve += 1

        # Early stopping
        if epochs_no_improve >= args.patience:
            print(f"\nEarly stopping na época {epoch} "
                  f"(sem melhora por {args.patience} épocas).")
            break

    # Salva histórico
    with open(output_dir / "history.json", "w") as f:
        json.dump(history, f, indent=2)

    print(f"\nTreino concluído.")
    print(f"Melhor val_dice: {best_val_dice:.4f}")
    print(f"Modelo salvo em: {output_dir / 'unet_best.pth'}")


# ══════════════════════════════════════════════════════════
# Args
# ══════════════════════════════════════════════════════════

if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument("--data_dir",    required=True,
                        help="Pasta com pares .png + .geojson")
    parser.add_argument("--output_dir",  default="./seg_output")

    parser.add_argument("--epochs",      type=int,   default=40)
    parser.add_argument("--batch_size",  type=int,   default=8,
                        help="Batch size físico (reduza se der OOM)")
    parser.add_argument("--accum_steps", type=int,   default=1,
                        help="Gradient accumulation: batch efetivo = "
                             "batch_size * accum_steps (padrão: 1, sem accumulation)")
    parser.add_argument("--lr",          type=float, default=1e-3)
    parser.add_argument("--val_size",    type=float, default=0.2)
    parser.add_argument("--patience",    type=int,   default=10,
                        help="Early stopping: épocas sem melhora")

    parser.add_argument("--patch_size",  type=int,   default=256)
    parser.add_argument("--stride",      type=int,   default=256,
                        help="Stride do sliding window no treino")

    args = parser.parse_args()
    main(args)