"""
Usage:
    python train_cls.py --model rep_small --batch batch1
    python train_cls.py --model rep_small --batch batch2
    python train_cls.py --model all --batch all
"""

import os, sys, argparse, json, time, random
from pathlib import Path
from datetime import datetime

import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import MultiStepLR
from torch.utils.data import DataLoader
from torchvision import datasets, transforms, models as tv_models

import numpy as np
from tqdm import tqdm

# ─── Paths ───
DATA_ROOT = Path(r'F:\gitcocde\datasets\rt_classify\classification2')
MODEL_DIR = Path(r'F:\gitcocde\exp2')
OUTPUT_DIR = Path(r'F:\gitcocde\exp2\runs')

NUM_CLASSES = 2
IMG_SIZE = 224
EPOCHS = 50
BATCH_SIZE = 32
NUM_WORKERS = 4

# ─── Random seed (reproducibility) ───
def set_seed(seed=42):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

set_seed(42)

# ─── Add model path once ───
if str(MODEL_DIR) not in sys.path:
    sys.path.insert(0, str(MODEL_DIR))

# ─── Model registry ───
MODEL_REGISTRY = {}

def register(name):
    def wrapper(fn):
        MODEL_REGISTRY[name] = fn
        return fn
    return wrapper

@register('mnv4_small')
def build_mnv4_small():
    import mnv4
    return mnv4.mobilenetv4_conv_small(num_classes=NUM_CLASSES)

@register('rep_small')
def build_rep_small():
    import RepMnv4
    return RepMnv4.mobilenetv4_rep_small_v2(num_classes=NUM_CLASSES)

@register('resnet18')
def build_resnet18():
    import ResNet as rn
    return rn.ResNet18(input_channels= 3,num_classes=NUM_CLASSES)

@register('resnet50')
def build_resnet50():
    import ResNet as rn
    return rn.ResNet50(num_classes=NUM_CLASSES)

@register('densenet121')
def build_densenet121():
    return tv_models.densenet121(weights=None, num_classes=NUM_CLASSES)

@register('resnext50')
def build_resnext50():
    return tv_models.resnext50_32x4d(weights=None, num_classes=NUM_CLASSES)

@register('effnetv2_s')
def build_effnetv2_s():
    import effnet
    return effnet.efficientnetv2_s(num_classes=NUM_CLASSES)

@register('ghostnet')
def build_ghostnet():
    import ghostnet
    return ghostnet.ghostnet(num_classes=NUM_CLASSES)


# ─── Data transforms ───
def get_transforms(is_train: bool):
    if is_train:
        return transforms.Compose([
            transforms.Resize((IMG_SIZE, IMG_SIZE)),
            transforms.RandomHorizontalFlip(p=0.1),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])
    else:
        return transforms.Compose([
            transforms.Resize((IMG_SIZE, IMG_SIZE)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])


def build_dataloaders(batch_name: str):
    root = DATA_ROOT / batch_name
    train_ds = datasets.ImageFolder(root / 'train', transform=get_transforms(True))
    val_ds   = datasets.ImageFolder(root / 'val',   transform=get_transforms(False))
    test_ds  = datasets.ImageFolder(root / 'test',  transform=get_transforms(False))

    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True,
                              num_workers=NUM_WORKERS, pin_memory=True)
    val_loader   = DataLoader(val_ds,   batch_size=BATCH_SIZE, shuffle=False,
                              num_workers=NUM_WORKERS, pin_memory=True)
    test_loader  = DataLoader(test_ds,  batch_size=BATCH_SIZE, shuffle=False,
                              num_workers=NUM_WORKERS, pin_memory=True)

    print(f'    train={len(train_ds)}  val={len(val_ds)}  test={len(test_ds)}  classes={train_ds.classes}')
    return train_loader, val_loader, test_loader


# ─── Training ───
def train_one_epoch(model, loader, criterion, optimizer, device):
    model.train()
    total_loss = 0
    correct = 0
    total = 0

    for images, targets in tqdm(loader, desc='  train', leave=False):
        images, targets = images.to(device, non_blocking=True), targets.to(device, non_blocking=True)

        outputs = model(images)
        loss = criterion(outputs, targets)

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()

        total_loss += loss.item() * images.size(0)
        _, preds = outputs.max(1)
        correct += preds.eq(targets).sum().item()
        total += images.size(0)

    return total_loss / total, correct / total * 100


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    total_loss = 0
    correct = 0
    total = 0
    criterion = nn.CrossEntropyLoss()

    for images, targets in tqdm(loader, desc='  eval', leave=False):
        images, targets = images.to(device, non_blocking=True), targets.to(device, non_blocking=True)
        outputs = model(images)
        loss = criterion(outputs, targets)

        total_loss += loss.item() * images.size(0)
        _, preds = outputs.max(1)
        correct += preds.eq(targets).sum().item()
        total += images.size(0)

    return total_loss / total, correct / total * 100


def train_model(model_name: str, batch_name: str, device):
    """Train a single model on a single batch. Returns (val_acc, test_acc)."""
    print(f'\n{"="*60}')
    print(f'  Model: {model_name}  |  Batch: {batch_name}')
    print(f'{"="*60}')

    # Build model
    build_fn = MODEL_REGISTRY[model_name]
    model = build_fn().to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f'  Parameters: {n_params:,}')

    # Data
    train_loader, val_loader, test_loader = build_dataloaders(batch_name)

    # Loss & optimizer (paper settings)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.SGD(model.parameters(), lr=0.001, momentum=0.9, weight_decay=0.0001)

    # Step decay at epochs 15 and 30 (×0.1)
    scheduler = MultiStepLR(optimizer, milestones=[15, 30], gamma=0.1)

    # Training loop
    best_val_acc = 0.0
    best_epoch = -1
    best_state = None  # Save best model weights

    for epoch in range(1, EPOCHS + 1):
        train_loss, train_acc = train_one_epoch(model, train_loader, criterion, optimizer, device)
        val_loss, val_acc = evaluate(model, val_loader, device)
        scheduler.step()

        current_lr = optimizer.param_groups[0]['lr']
        print(f'  Epoch {epoch:2d}/{EPOCHS} | lr={current_lr:.1e} | '
              f'train loss={train_loss:.4f} acc={train_acc:.2f}% | '
              f'val loss={val_loss:.4f} acc={val_acc:.2f}%')

        # Save best model
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_epoch = epoch
            best_state = model.state_dict().copy()

    # Load best model for test evaluation
    if best_state is not None:
        model.load_state_dict(best_state)
    _, test_acc = evaluate(model, test_loader, device)

    print(f'\n  >>> Best val acc: {best_val_acc:.2f}% (epoch {best_epoch})')
    print(f'  >>> Test acc: {test_acc:.2f}%')

    # Save best model weights
    out_dir = OUTPUT_DIR / datetime.now().strftime('%Y%m%d_%H%M%S')
    out_dir.mkdir(parents=True, exist_ok=True)
    save_path = out_dir / f'{model_name}_{batch_name}_best.pth'
    if best_state is not None:
        torch.save(best_state, save_path)
        print(f'  >>> Best model saved: {save_path}')

        # For deployment fusion, save fused model:
        # model.load_state_dict(best_state)
        # model.eval()
        # model.fuse()
        # torch.save(model.state_dict(), out_dir / f'{model_name}_{batch_name}_best_fused.pth')

    return best_val_acc, test_acc, n_params


def main():
    parser = argparse.ArgumentParser(description='Train classification models (fixed)')
    parser.add_argument('--model', type=str, default='rep_small',
                        choices=list(MODEL_REGISTRY.keys()) + ['all'],
                        help='model name (all = all registered models)')
    parser.add_argument('--batch', type=str, default='all',
                        choices=['batch1', 'batch2', 'all'],
                        help='batch to train on')
    parser.add_argument('--device', type=str, default='cuda')

    args = parser.parse_args()

    if args.device == 'cuda' and not torch.cuda.is_available():
        args.device = 'cpu'
    device = torch.device(args.device)
    print(f'Device: {device}  |  PyTorch {torch.__version__}')
    if device.type == 'cuda':
        print(f'  GPU: {torch.cuda.get_device_name(0)}')

    models_to_run = list(MODEL_REGISTRY.keys()) if args.model == 'all' else [args.model]
    batches_to_run = ['batch1', 'batch2'] if args.batch == 'all' else [args.batch]

    results = []

    for batch_name in batches_to_run:
        for model_name in models_to_run:
            val_acc, test_acc, n_params = train_model(model_name, batch_name, device)
            results.append({
                'model': model_name,
                'batch': batch_name,
                'val_acc': round(val_acc, 2),
                'test_acc': round(test_acc, 2),
                'params': n_params,
            })

    # ─── Summary ───
    print(f'\n{"="*70}')
    print(f'  SUMMARY')
    print(f'{"="*70}')
    print(f'  {"Model":<16} {"Batch":<8} {"Val Acc":>8} {"Test Acc":>8} {"Params":>10}')
    print(f'  {"─"*56}')
    for r in results:
        print(f'  {r["model"]:<16} {r["batch"]:<8} {r["val_acc"]:>7.2f}% {r["test_acc"]:>7.2f}% {r["params"]:>10,}')

    # Save results
    out_dir = OUTPUT_DIR / datetime.now().strftime('%Y%m%d_%H%M%S')
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / 'results.json', 'w') as f:
        json.dump(results, f, indent=2)
    print(f'\nResults saved to: {out_dir / "results.json"}')


if __name__ == '__main__':
    main()