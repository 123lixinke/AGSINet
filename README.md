# AGSINet

Image classification experiments with lightweight CNN architectures, plus ByteTrack (YOLOX) object tracking configs.

## Project Structure

```
AGSINet/
├── exp2/                          # Image classification experiments
│   ├── train_clsv2.py             # Unified training script (entry point)
│   ├── mnv4.py                    # MobileNetV4 (conv-only variants)
│   ├── effnet.py                  # EfficientNetV2 (MBConv)
│   ├── ghostnet.py                # GhostNet (Huawei)
│   ├── ResNet.py                  # Custom ResNet18 / ResNet50
│   ├── densenet.py                # DenseNet121 (torchvision)
│   ├── repmbv4.py                 # RepVGG-style UIB block
│   ├── RepMnv4.py                 # MobileNetV4-Rep v2 (structural reparameterization)
│   ├── pre.py                     # Seed & data transform helpers
│   └── runs/                      # Trained weights
│       ├── rep_small_batch1_best.pth
│       └── rep_small_batch2_best.pth
├── ByteTrack/                     # YOLOX experiment configs for object tracking
│   └── exps/
│       ├── default/               # Nano, YOLOv3, YOLOX-S/M/L/X
│       └── example/mot/           # Multi-object tracking configs
└── datasets/                      # Dataset directory (see link below)
    ├── yolo_label/                # YOLO label files
    ├── videos/                    # Tracking demo videos
    └── rt_classify/               # Classification images (train/val/test)
```

## Supported Models (Classification)

| Model | File | Params | Notes |
|---|---|---|---|
| rep_small | `RepMnv4.py` | ~1.4M | MobileNetV4 + RepVGG fusion |
| mnv4_small | `mnv4.py` | ~1.4M | Conv-only MobileNetV4 |
| effnetv2_s | `effnet.py` | ~21.5M | EfficientNetV2-S |
| ghostnet | `ghostnet.py` | ~5.2M | GhostNet |
| resnet18 | `ResNet.py` | ~11.2M | Custom ResNet18 |
| resnet50 | `ResNet.py` | ~23.5M | Custom ResNet50 |
| densenet121 | `densenet.py` | ~8.0M | torchvision DenseNet121 |
| resnext50 | `train_clsv2.py` | ~25.0M | torchvision ResNeXt50 |

## Dataset

Download datasets from Baidu Pan:

**Link:** https://pan.baidu.com/s/1g5jkdhmcPDZhjKCKL3wvcQ  
**Code:** fvrs

Place data in `datasets/rt_classify/` with the following structure:

```
datasets/rt_classify/
├── batch1/
│   ├── train/
│   ├── val/
│   └── test/
└── batch2/
    ├── train/
    ├── val/
    └── test/
```

## Usage

### Training

```bash
# Train a single model on one batch
python train_clsv2.py --model rep_small --batch batch1

# Train all models on both batches
python train_clsv2.py --model all --batch all

# Available models: rep_small, mnv4_small, effnetv2_s, ghostnet,
#                   resnet18, resnet50, densenet121, resnext50
# Available batches: batch1, batch2, all
```

Training logs and best weights are saved to `exp2/runs/`.

### Pretrained Weights

Pre-trained `rep_small` weights are included in `exp2/runs/`:
- `rep_small_batch1_best.pth`
- `rep_small_batch2_best.pth`

## Requirements

- Python 3.8+
- PyTorch 1.10+
- torchvision
- numpy
- tqdm
- scikit-learn (for DenseNet K-Fold)

## Notes

- RepVGG-style models (`rep_small`, `repmbv4.py`) use multi-branch training for better accuracy and can be fused into single-branch inference.
- Label files in `datasets/yolo_label/` are for object tracking tasks via ByteTrack.
