# =============================================================================
# ShiftGuard10 — ensemble_inference.py
#
# Generates predictions from three models (v2, v3, v4) using 50-pass
# Test-Time Augmentation, and averages their probabilities to produce a 
# highly robust final submission.
# =============================================================================

import os, io, random, time, warnings
from pathlib import Path
import numpy as np
import pandas as pd
from PIL import Image, ImageOps, ImageEnhance, ImageFilter

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.amp import autocast
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms


# ── 0. GPU / Config Setup ─────────────────────────────────────────────────────
DEVICE    = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
NUM_GPUS  = torch.cuda.device_count()
USE_MULTI = NUM_GPUS > 1

class CFG:
    num_classes  = 10
    batch_size   = int(os.environ.get("SHIFTGUARD_BATCH", "256"))
    num_workers  = int(os.environ.get("SHIFTGUARD_WORKERS", "0"))
    tta_n        = int(os.environ.get("SHIFTGUARD_TTA", "50"))

    ckpt_paths = [Path(p) for p in os.environ.get(
        "SHIFTGUARD_CHECKPOINTS", "checkpoints/best_model.pth:checkpoints/best_model_v3.pth:checkpoints/best_model_v4.pth"
    ).split(os.pathsep)]

    base_dir = Path(os.environ.get("SHIFTGUARD_DATA", "/kaggle/input/competitions/shift-guard-10-robust-image-classification-challenge" if Path("/kaggle/input").exists() else "data"))
    out_dir = Path(os.environ.get("SHIFTGUARD_OUT", "/kaggle/working" if Path("/kaggle/working").exists() else "outputs"))

    test_dir   = base_dir / 'test_images'
    sample_sub = base_dir / 'sample_submission.csv'

CLASSES = ['airplane','automobile','bird','cat','deer',
           'dog','frog','horse','ship','truck']
CLS2IDX = {c: i for i, c in enumerate(CLASSES)}
IDX2CLS = {i: c for c, i in CLS2IDX.items()}
MEAN    = [0.4914, 0.4822, 0.4465]
STD     = [0.2470, 0.2435, 0.2616]

# ── 1. Augmentations & TTA ────────────────────────────────────────────────────
def gaussian_noise(img, std_range=(0.02, 0.12)):
    arr = np.array(img, dtype=np.float32) / 255.
    std = random.uniform(*std_range)
    arr = np.clip(arr + np.random.randn(*arr.shape) * std, 0, 1)
    return Image.fromarray((arr * 255).astype(np.uint8))

def augmix_pil(image, severity=2, width=2, alpha=1.):
    def _int(l, maxv): return int(l * maxv / 10)
    def _flt(l, maxv): return float(l) * maxv / 10.
    ops = [
        lambda img, l: ImageOps.autocontrast(img),
        lambda img, l: ImageOps.equalize(img),
        lambda img, l: ImageOps.posterize(img, max(1, 4 - _int(l, 4))),
        lambda img, l: ImageOps.solarize(img, 256 - _int(l, 256)),
        lambda img, l: ImageEnhance.Color(img).enhance(_flt(l, 1.8) + 0.1),
        lambda img, l: ImageEnhance.Contrast(img).enhance(_flt(l, 1.8) + 0.1),
        lambda img, l: ImageEnhance.Brightness(img).enhance(_flt(l, 1.8) + 0.1),
        lambda img, l: ImageEnhance.Sharpness(img).enhance(_flt(l, 1.8) + 0.1)
    ]
    ws  = np.float32(np.random.dirichlet([alpha] * width))
    m   = np.float32(np.random.beta(alpha, alpha))
    mix = np.zeros_like(np.array(image), dtype=np.float32)
    for i in range(width):
        img_aug = image.copy()
        for _ in range(np.random.randint(1, 4)):
            img_aug = random.choice(ops)(img_aug, np.random.randint(1, severity + 1))
        mix += ws[i] * np.array(img_aug, dtype=np.float32)
    return Image.fromarray(np.uint8(np.clip((1-m)*np.array(image, np.float32) + m*mix, 0, 255)))

def build_tta_transforms():
    tfms = []; to_norm = [transforms.ToTensor(), transforms.Normalize(MEAN, STD)]
    offsets = [(0,0),(0,8),(8,0),(8,8),(4,4),(2,6),(6,2),(0,4),(4,0),(4,8)]
    
    # Crop/Flips
    for flip in [False, True]:
        for r, c in offsets:
            ops = [transforms.RandomHorizontalFlip(p=1.0)] if flip else []
            ops += [transforms.Pad(4, padding_mode='reflect'),
                    transforms.Lambda(lambda img,r=r,c=c: transforms.functional.crop(img,r,c,32,32))] + to_norm
            tfms.append(transforms.Compose(ops))

    # Color Jitter
    jitter = transforms.ColorJitter(0.15, 0.15, 0.15)
    for flip in [False, True]:
        for r, c in offsets[:5]:
            ops = [transforms.RandomHorizontalFlip(p=1.0)] if flip else []
            ops += [jitter, transforms.Pad(4, padding_mode='reflect'),
                    transforms.Lambda(lambda img,r=r,c=c: transforms.functional.crop(img,r,c,32,32))] + to_norm
            tfms.append(transforms.Compose(ops))

    # Blur & Noise combinations
    for flip in [False, True]:
        for r, c in offsets[:5]:
            ops = [transforms.RandomHorizontalFlip(p=1.0)] if flip else []
            ops += [transforms.Lambda(lambda img: gaussian_noise(img, (0.01, 0.04)) if random.random()<0.5 else img.filter(ImageFilter.BoxBlur(1))),
                    transforms.Pad(4, padding_mode='reflect'),
                    transforms.Lambda(lambda img,r=r,c=c: transforms.functional.crop(img,r,c,32,32))] + to_norm
            tfms.append(transforms.Compose(ops))

    # AugMix passes
    for _ in range(10):
        tfms.append(transforms.Compose([
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.Lambda(lambda img: augmix_pil(img, severity=2, width=2)),
            transforms.ToTensor(), transforms.Normalize(MEAN, STD)
        ]))

    return tfms[:CFG.tta_n]

TTA_TRANSFORMS = build_tta_transforms()

# ── 2. Dataset Setup ──────────────────────────────────────────────────────────
class TestDataset(Dataset):
    def __init__(self, df, img_dir, tfm=None):
        self.df = df
        self.tfm = tfm
        self.paths = []
        for _, r in df.iterrows():
            p = img_dir / f"{str(r['id']).zfill(6)}.png"
            if not p.exists(): p = img_dir / f"{r['id']}.png"
            self.paths.append(p)
    def __len__(self): return len(self.df)
    def __getitem__(self, idx):
        img = Image.open(self.paths[idx]).convert('RGB')
        if self.tfm: img = self.tfm(img)
        return img


# ── 3. Model Architecture ─────────────────────────────────────────────────────
class DropPath(nn.Module):
    def __init__(self, p=0.1):
        super().__init__(); self.p = p
    def forward(self, x): return x

class _WideBlock(nn.Module):
    def __init__(self, in_ch, out_ch, stride, drop=0.3, drop_path=0.1):
        super().__init__()
        self.bn1   = nn.BatchNorm2d(in_ch)
        self.conv1 = nn.Conv2d(in_ch, out_ch, 3, stride, 1, bias=False)
        self.bn2   = nn.BatchNorm2d(out_ch)
        self.conv2 = nn.Conv2d(out_ch, out_ch, 3, 1, 1, bias=False)
        self.drop  = drop; self.dp = DropPath(drop_path)
        self.skip  = None if (in_ch == out_ch and stride == 1) else nn.Conv2d(in_ch, out_ch, 1, stride, 0, bias=False)
    def forward(self, x):
        h = F.relu(self.bn1(x)); out = F.relu(self.bn2(self.conv1(h)))
        if self.drop > 0 and self.training: out = F.dropout(out, p=self.drop, training=True)
        return self.dp(self.conv2(out)) + (self.skip(h) if self.skip else x)

class _WideGroup(nn.Module):
    def __init__(self, n, in_ch, out_ch, stride, drop=0.3, drop_path=0.1):
        super().__init__()
        layers = [_WideBlock(in_ch, out_ch, stride, drop, drop_path)]
        for _ in range(n - 1): layers.append(_WideBlock(out_ch, out_ch, 1, drop, drop_path))
        self.net = nn.Sequential(*layers)
    def forward(self, x): return self.net(x)

class WideResNet(nn.Module):
    def __init__(self, depth=28, width=10, num_classes=10, drop=0.3, drop_path=0.1):
        super().__init__()
        n = (depth - 4) // 6
        chs = [16, 16*width, 32*width, 64*width]
        self.conv0  = nn.Conv2d(3, chs[0], 3, 1, 1, bias=False)
        self.group1 = _WideGroup(n, chs[0], chs[1], 1, drop, drop_path)
        self.group2 = _WideGroup(n, chs[1], chs[2], 2, drop, drop_path)
        self.group3 = _WideGroup(n, chs[2], chs[3], 2, drop, drop_path)
        self.bn     = nn.BatchNorm2d(chs[3])
        self.fc     = nn.Linear(chs[3], num_classes)

    def forward(self, x):
        x = self.conv0(x)
        x = self.group1(x); x = self.group2(x); x = self.group3(x)
        return self.fc(F.adaptive_avg_pool2d(F.relu(self.bn(x)), 1).flatten(1))

# ── 4. Inference Engine ───────────────────────────────────────────────────────
@torch.no_grad()
def get_model_probs(ckpt_path, test_df):
    print(f"\nProcessing Model: {ckpt_path.name}")
    model = WideResNet(28, 10, CFG.num_classes, drop=0.3, drop_path=0.1).to(DEVICE)
    
    model.load_state_dict(torch.load(ckpt_path, map_location=DEVICE, weights_only=True))
    if USE_MULTI: model = nn.DataParallel(model)
    model.eval()

    all_pass_probs = []
    for i, tf in enumerate(TTA_TRANSFORMS, 1):
        dl = DataLoader(TestDataset(test_df, CFG.test_dir, tf), batch_size=CFG.batch_size, 
                        num_workers=CFG.num_workers, pin_memory=True, shuffle=False)
        pass_probs = []
        for imgs in dl:
            with autocast('cuda', enabled=DEVICE.type == 'cuda'):
                logits = model(imgs.to(DEVICE))
            pass_probs.append(F.softmax(logits.float(), 1).cpu().numpy())
        all_pass_probs.append(np.concatenate(pass_probs, 0))
        print(f"  TTA {i}/{CFG.tta_n}", end='\r')
    
    print(f"  ✅ Finished TTA for {ckpt_path.name}     ")
    return np.mean(all_pass_probs, 0) # Average across TTA passes

# ── 5. Main Execution ─────────────────────────────────────────────────────────
def main():
    CFG.out_dir.mkdir(parents=True, exist_ok=True)
    if not 1 <= CFG.tta_n <= 50:
        raise ValueError("SHIFTGUARD_TTA must be between 1 and 50")
    missing = [str(p) for p in CFG.ckpt_paths if not p.is_file()]
    if missing:
        raise FileNotFoundError("Missing ensemble checkpoints: " + ", ".join(missing))
    test_df = pd.read_csv(CFG.sample_sub)
    test_df.columns = [c.strip().lower() for c in test_df.columns]
    print("Starting Ensemble Inference...")
    t0 = time.time()
    
    ensemble_probs = np.zeros((len(test_df), CFG.num_classes))
    valid_models = 0
    
    for path in CFG.ckpt_paths:
        if path.exists():
            probs = get_model_probs(path, test_df) # shape: (7600, 10)
            ensemble_probs += probs
            valid_models += 1
        else:
            print(f"\n⚠️  WARNING: Could not find checkpoint at {path}")
            
    if valid_models == 0:
        raise FileNotFoundError("Could not find any of the checkpoint files! Check the paths in CFG.")
        
    # Average across all valid models
    ensemble_probs /= valid_models
    
    # Take final predictions
    pred_labels = [IDX2CLS[i] for i in ensemble_probs.argmax(1)]
    
    sub = pd.DataFrame({'id': test_df['id'], 'label': pred_labels})
    sub.to_csv(CFG.out_dir / 'submission_ensemble.csv', index=False)
    
    print(f"\n✅ submission_ensemble.csv saved! (Averaged {valid_models} models)")
    print(f"Total Inference Time: {(time.time()-t0)/60:.1f} mins")
    
    print("\nEnsemble Class Distribution:")
    print(sub['label'].value_counts().to_string())


if __name__ == "__main__":
    main()
