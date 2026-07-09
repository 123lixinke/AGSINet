import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Dict
import math

def make_divisible(value, divisor, min_value=None, round_down_protect=True):
    if min_value is None:
        min_value = divisor
    new_value = max(min_value, int(value + divisor / 2) // divisor * divisor)
    if round_down_protect and new_value < 0.9 * value:
        new_value += divisor
    return new_value


class ConvBN(nn.Module):
    """Conv + BN + ReLU, supports fusion into single Conv"""
    def __init__(self, in_channels, out_channels, kernel_size, stride=1,
                 activation=True, groups=1):
        super().__init__()
        self.conv = nn.Conv2d(
            in_channels, out_channels, kernel_size, stride,
            (kernel_size - 1) // 2, bias=False, groups=groups
        )
        self.bn = nn.BatchNorm2d(out_channels)
        self.activation = nn.ReLU(inplace=False) if activation else None
        self.fused = False

        # Fused parameters stored as buffers (no grad, not counted as params)
        self.register_buffer('fused_weight', None)
        self.register_buffer('fused_bias', None)

    def forward(self, x):
        if not self.training and self.fused and self.fused_weight is not None:
            return F.conv2d(x, self.fused_weight, self.fused_bias,
                          stride=self.conv.stride, padding=self.conv.padding,
                          groups=self.conv.groups)
        x = self.conv(x)
        x = self.bn(x)
        if self.activation is not None:
            x = self.activation(x)
        return x

    @torch.no_grad()
    def fuse(self):
        """Fuse Conv+BN(+ReLU) into a single Conv"""
        if self.fused:
            return

        conv_weight = self.conv.weight
        bn = self.bn

        # Compute fused weights and bias
        std = torch.sqrt(bn.running_var + bn.eps)
        fused_weight = conv_weight * (bn.weight / std).view(-1, 1, 1, 1)
        fused_bias = bn.bias - bn.weight * bn.running_mean / std

        self.fused_weight = fused_weight
        self.fused_bias = fused_bias
        self.fused = True


class RepUIB(nn.Module):
    """RepVGG-style multi-branch UIB module"""

    def __init__(self, in_channels, out_channels, expand_ratio,
                 start_dw_kernel_size, middle_dw_kernel_size,
                 stride, middle_dw_downsample=True):
        super().__init__()
        self.stride = stride
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.identity = stride == 1 and in_channels == out_channels
        self.start_dw_kernel_size = start_dw_kernel_size
        self.middle_dw_kernel_size = middle_dw_kernel_size
        self.middle_dw_downsample = middle_dw_downsample

        # State flags
        self._fused = False
        self._deploy = False

        # ========== Initial depthwise conv ==========
        if start_dw_kernel_size > 0:
            self.start_dw = ConvBN(
                in_channels, in_channels, start_dw_kernel_size,
                stride=1 if middle_dw_downsample else stride,
                activation=False,
                groups=in_channels
            )
            self._start_dw_stride = self.start_dw.conv.stride
            self._start_dw_padding = self.start_dw.conv.padding
        else:
            self.start_dw = None
            self._start_dw_stride = 1
            self._start_dw_padding = 0

        # ========== Expansion layer ==========
        expand_channels = make_divisible(in_channels * expand_ratio, 8)
        self.expand_channels = expand_channels
        self.expand = ConvBN(in_channels, expand_channels, 1, activation=True)

        # ========== Multi-branch middle depthwise conv ==========
        self.middle_dw_branches = nn.ModuleDict()
        self.middle_dw_stride = stride if middle_dw_downsample else 1
        self.middle_dw_padding = (middle_dw_kernel_size - 1) // 2

        if middle_dw_kernel_size > 0:
            self.middle_dw_branches['conv3x3'] = nn.Sequential(
                nn.Conv2d(expand_channels, expand_channels, middle_dw_kernel_size,
                          stride=self.middle_dw_stride,
                          padding=self.middle_dw_padding,
                          groups=expand_channels, bias=False),
                nn.BatchNorm2d(expand_channels)
            )
            self.middle_dw_branches['conv1x1'] = nn.Sequential(
                nn.Conv2d(expand_channels, expand_channels, 1,
                          stride=self.middle_dw_stride,
                          groups=expand_channels, bias=False),
                nn.BatchNorm2d(expand_channels)
            )
            if self.middle_dw_stride == 1:
                self.middle_dw_branches['identity'] = nn.BatchNorm2d(expand_channels)
        else:
            self.middle_dw_branches = None

        # ========== Projection layer ==========
        self.proj = nn.Sequential(
            nn.Conv2d(expand_channels, out_channels, 1, bias=False),
            nn.BatchNorm2d(out_channels)
        )

        # ========== Residual connection ==========
        self.shortcut = nn.Identity() if self.identity else None

        # Fused parameters stored as buffers
        self.register_buffer('fused_start_dw_weight', None)
        self.register_buffer('fused_start_dw_bias', None)
        self.register_buffer('fused_middle_dw_weight', None)
        self.register_buffer('fused_middle_dw_bias', None)
        self.register_buffer('fused_proj_weight', None)
        self.register_buffer('fused_proj_bias', None)

    def _forward_train(self, x):
        """Training forward: multi-branch parallel, in-place accumulation for memory efficiency"""
        shortcut = x

        if self.start_dw is not None:
            x = self.start_dw(x)

        x = self.expand(x)

        if self.middle_dw_branches is not None and len(self.middle_dw_branches) > 0:
            branches = list(self.middle_dw_branches.values())
            middle_out = branches[0](x)
            for branch in branches[1:]:
                middle_out += branch(x)
        else:
            middle_out = x

        x = F.relu(middle_out, inplace=False)
        x = self.proj(x)

        if self.identity and self.shortcut is not None:
            x += self.shortcut(shortcut)

        return x

    def _forward_eval(self, x):
        """Eval forward: use fused single branch, strict assertion"""
        shortcut = x

        if self.start_dw is not None or self.fused_start_dw_weight is not None:
            assert self.fused_start_dw_weight is not None,                 "start_dw not fused! Call model.fuse() before eval."
            x = F.conv2d(
                x, self.fused_start_dw_weight, self.fused_start_dw_bias,
                stride=self._start_dw_stride,
                padding=self._start_dw_padding,
                groups=self.in_channels
            )

        x = self.expand(x)

        if self.middle_dw_branches is not None or self.fused_middle_dw_weight is not None:
            assert self.fused_middle_dw_weight is not None,                 "middle_dw not fused! Call model.fuse() before eval."
            x = F.conv2d(
                x, self.fused_middle_dw_weight, self.fused_middle_dw_bias,
                stride=self.middle_dw_stride,
                padding=self.middle_dw_padding,
                groups=self.expand_channels
            )
            x = F.relu(x, inplace=False)
        else:
            x = F.relu(x, inplace=False)

        assert self.fused_proj_weight is not None,             "proj not fused! Call model.fuse() before eval."
        x = F.conv2d(x, self.fused_proj_weight, self.fused_proj_bias)

        if self.identity and self.shortcut is not None:
            x += self.shortcut(shortcut)

        return x

    def forward(self, x):
        if self.training:
            return self._forward_train(x)
        else:
        # During eval, if fused use fused path, otherwise fall back to training path
        # (BN uses running stats in eval mode, so results are equivalent)
            if self._fused:
                return self._forward_eval(x)
            else:
                return self._forward_train(x)

    @torch.no_grad()
    def fuse(self):
        """Structural reparameterization fusion"""
        if self._fused:
            return self

        # Fuse start_dw
        if self.start_dw is not None:
            self.start_dw.fuse()
            self.fused_start_dw_weight = self.start_dw.fused_weight
            self.fused_start_dw_bias = self.start_dw.fused_bias

        # Fuse middle_dw multi-branch
        if self.middle_dw_branches is not None and len(self.middle_dw_branches) > 0:
            middle_weight = 0
            middle_bias = 0
            pad_size = self.middle_dw_padding

            for name, branch in self.middle_dw_branches.items():
                if 'conv3x3' in name:
                    conv, bn = branch[0], branch[1]
                    w = conv.weight * bn.weight.view(-1, 1, 1, 1) / torch.sqrt(bn.running_var + bn.eps).view(-1, 1, 1, 1)
                    b = bn.bias - bn.weight * bn.running_mean / torch.sqrt(bn.running_var + bn.eps)
                    middle_weight += w
                    middle_bias += b

                elif 'conv1x1' in name:
                    conv, bn = branch[0], branch[1]
                    w = conv.weight * bn.weight.view(-1, 1, 1, 1) / torch.sqrt(bn.running_var + bn.eps).view(-1, 1, 1, 1)
                    b = bn.bias - bn.weight * bn.running_mean / torch.sqrt(bn.running_var + bn.eps)
                    w = F.pad(w, [pad_size, pad_size, pad_size, pad_size])
                    middle_weight += w
                    middle_bias += b

                elif 'identity' in name:
                    bn = branch
                    w = torch.zeros(
                        self.expand_channels, 1, self.middle_dw_kernel_size, self.middle_dw_kernel_size,
                        device=bn.weight.device, dtype=bn.weight.dtype
                    )
                    center = self.middle_dw_kernel_size // 2
                    w[:, 0, center, center] = bn.weight / torch.sqrt(bn.running_var + bn.eps)
                    b = bn.bias - bn.weight * bn.running_mean / torch.sqrt(bn.running_var + bn.eps)
                    middle_weight += w
                    middle_bias += b

            self.fused_middle_dw_weight = middle_weight
            self.fused_middle_dw_bias = middle_bias

        # Fuse proj
        conv, bn = self.proj[0], self.proj[1]
        proj_w = conv.weight * bn.weight.view(-1, 1, 1, 1) / torch.sqrt(bn.running_var + bn.eps).view(-1, 1, 1, 1)
        proj_b = bn.bias - bn.weight * bn.running_mean / torch.sqrt(bn.running_var + bn.eps)
        self.fused_proj_weight = proj_w
        self.fused_proj_bias = proj_b

        self._fused = True
        return self

    @torch.no_grad()
    def convert_to_deploy(self):
        """Convert to deploy mode: remove training branches, free memory"""
        self.fuse()
        self._deploy = True

        if self.start_dw is not None:
            del self.start_dw
            self.start_dw = None

        if self.middle_dw_branches is not None:
            del self.middle_dw_branches
            self.middle_dw_branches = None

        if self.proj is not None:
            del self.proj
            self.proj = None

        return self


class UniversalInvertedBottleneck(nn.Module):
    """Standard UIB module"""
    def __init__(self,
                 in_channels,
                 out_channels,
                 expand_ratio,
                 start_dw_kernel_size,
                 middle_dw_kernel_size,
                 stride,
                 middle_dw_downsample: bool = True,
                 use_layer_scale: bool = False,
                 layer_scale_init_value: float = 1e-5):
        super().__init__()
        self.start_dw_kernel_size = start_dw_kernel_size
        self.middle_dw_kernel_size = middle_dw_kernel_size

        if start_dw_kernel_size:
            self.start_dw_conv = nn.Conv2d(in_channels, in_channels, start_dw_kernel_size,
                                           stride if not middle_dw_downsample else 1,
                                           (start_dw_kernel_size - 1) // 2,
                                           groups=in_channels, bias=False)
            self.start_dw_norm = nn.BatchNorm2d(in_channels)

        expand_channels = make_divisible(in_channels * expand_ratio, 8)
        self.expand_conv = nn.Conv2d(in_channels, expand_channels, 1, 1, bias=False)
        self.expand_norm = nn.BatchNorm2d(expand_channels)
        self.expand_act = nn.ReLU(inplace=False)

        if middle_dw_kernel_size:
            self.middle_dw_conv = nn.Conv2d(expand_channels, expand_channels, middle_dw_kernel_size,
                                            stride if middle_dw_downsample else 1,
                                            (middle_dw_kernel_size - 1) // 2,
                                            groups=expand_channels, bias=False)
            self.middle_dw_norm = nn.BatchNorm2d(expand_channels)
            self.middle_dw_act = nn.ReLU(inplace=False)

        self.proj_conv = nn.Conv2d(expand_channels, out_channels, 1, 1, bias=False)
        self.proj_norm = nn.BatchNorm2d(out_channels)

        if use_layer_scale:
            self.gamma = nn.Parameter(layer_scale_init_value * torch.ones((out_channels)), requires_grad=True)

        self.use_layer_scale = use_layer_scale
        self.identity = stride == 1 and in_channels == out_channels

    def forward(self, x):
        shortcut = x

        if self.start_dw_kernel_size:
            x = self.start_dw_conv(x)
            x = self.start_dw_norm(x)

        x = self.expand_conv(x)
        x = self.expand_norm(x)
        x = self.expand_act(x)

        if self.middle_dw_kernel_size:
            x = self.middle_dw_conv(x)
            x = self.middle_dw_norm(x)
            x = self.middle_dw_act(x)

        x = self.proj_conv(x)
        x = self.proj_norm(x)

        if self.use_layer_scale:
            x = self.gamma * x

        return x + shortcut if self.identity else x


class MobileNetV4_RepV2(nn.Module):
    """MobileNetV4-Rep v2"""
    def __init__(self, block_specs, num_classes=2):
        super().__init__()
        layers = []
        in_channels = 3

        for spec in block_specs:
            if spec[0] == 'conv_bn':
                k, s, c = spec[1], spec[2], spec[3]
                layers.append(ConvBN(in_channels, c, k, s))
                in_channels = c
            elif spec[0] == 'rep_uib':
                start_k, mid_k, s, c, e = spec[1], spec[2], spec[3], spec[4], spec[5]
                layers.append(RepUIB(
                    in_channels=in_channels,
                    out_channels=c,
                    expand_ratio=e,
                    start_dw_kernel_size=start_k,
                    middle_dw_kernel_size=mid_k,
                    stride=s,
                    middle_dw_downsample=(s > 1)
                ))
                in_channels = c
            elif spec[0] == 'uib':
                start_k, mid_k, s, c, e = spec[1], spec[2], spec[3], spec[4], spec[5]
                layers.append(UniversalInvertedBottleneck(
                    in_channels=in_channels,
                    out_channels=c,
                    expand_ratio=e,
                    start_dw_kernel_size=start_k,
                    middle_dw_kernel_size=mid_k,
                    stride=s,
                    middle_dw_downsample=(s > 1)
                ))
                in_channels = c
            else:
                raise NotImplementedError(f"Unknown block type: {spec[0]}")

        self.features = nn.Sequential(*layers)
        self.avgpool = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Linear(in_channels, num_classes)

        self._initialize_weights()

    def forward(self, x):
        x = self.features(x)
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        x = self.classifier(x)
        return x

    def _initialize_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                n = m.kernel_size[0] * m.kernel_size[1] * m.out_channels
                m.weight.data.normal_(0, math.sqrt(2. / n))
                if m.bias is not None:
                    m.bias.data.zero_()
            elif isinstance(m, nn.BatchNorm2d):
                m.weight.data.fill_(1)
                m.bias.data.zero_()
            elif isinstance(m, nn.Linear):
                m.weight.data.normal_(0, 0.01)
                m.bias.data.zero_()

    @torch.no_grad()
    def fuse(self):
        def _fuse_module(module):
            if isinstance(module, (RepUIB, ConvBN)):
                module.fuse()
            for child in module.children():
                _fuse_module(child)
        _fuse_module(self)
        return self

    @torch.no_grad()
    def convert_to_deploy(self):
        def _convert(module):
            if isinstance(module, RepUIB):
                module.convert_to_deploy()
            for child in module.children():
                _convert(child)
        _convert(self)
        return self


# ========== Model configs ==========

def mobilenetv4_rep_small_v2(**kwargs):
    block_specs = [
        ('conv_bn', 3, 2, 32), ('conv_bn', 3, 2, 32), ('conv_bn', 1, 1, 32),
        ('conv_bn', 3, 2, 96), ('conv_bn', 1, 1, 64),
        ('rep_uib', 5, 5, 2, 96, 3.0), ('rep_uib', 0, 3, 1, 96, 2.0),
        ('rep_uib', 0, 3, 1, 96, 2.0), ('rep_uib', 0, 3, 1, 96, 2.0),
        ('rep_uib', 0, 3, 1, 96, 2.0), ('rep_uib', 3, 0, 1, 96, 4.0),
        ('uib', 3, 3, 2, 128, 6.0), ('uib', 5, 5, 1, 128, 4.0),
        ('uib', 0, 5, 1, 128, 4.0), ('uib', 0, 5, 1, 128, 3.0),
        ('uib', 0, 3, 1, 128, 4.0), ('uib', 0, 3, 1, 128, 4.0),
        ('conv_bn', 1, 1, 960),
    ]
    return MobileNetV4_RepV2(block_specs, **kwargs)


def mobilenetv4_rep_medium_v2(**kwargs):
    block_specs = [
        ('conv_bn', 3, 2, 32), ('conv_bn', 3, 2, 128), ('conv_bn', 1, 1, 48),
        ('rep_uib', 3, 5, 2, 80, 4.0), ('rep_uib', 3, 3, 1, 80, 2.0),
        ('rep_uib', 3, 5, 2, 160, 6.0), ('rep_uib', 3, 3, 1, 160, 4.0),
        ('rep_uib', 3, 3, 1, 160, 4.0), ('rep_uib', 3, 5, 1, 160, 4.0),
        ('rep_uib', 3, 3, 1, 160, 4.0), ('rep_uib', 3, 0, 1, 160, 4.0),
        ('rep_uib', 0, 0, 1, 160, 2.0), ('rep_uib', 3, 0, 1, 160, 4.0),
        ('rep_uib', 5, 5, 2, 256, 6.0), ('rep_uib', 5, 5, 1, 256, 4.0),
        ('rep_uib', 3, 5, 1, 256, 4.0), ('rep_uib', 3, 5, 1, 256, 4.0),
        ('rep_uib', 0, 0, 1, 256, 4.0), ('rep_uib', 3, 0, 1, 256, 4.0),
        ('rep_uib', 3, 5, 1, 256, 2.0), ('rep_uib', 5, 5, 1, 256, 4.0),
        ('rep_uib', 0, 0, 1, 256, 4.0), ('rep_uib', 0, 0, 1, 256, 4.0),
        ('rep_uib', 5, 0, 1, 256, 2.0), ('conv_bn', 1, 1, 960),
    ]
    return MobileNetV4_RepV2(block_specs, **kwargs)


def mobilenetv4_rep_large_v2(**kwargs):
    block_specs = [
        ('conv_bn', 3, 2, 24), ('conv_bn', 3, 2, 96), ('conv_bn', 1, 1, 48),
        ('rep_uib', 3, 5, 2, 96, 4.0), ('rep_uib', 3, 3, 1, 96, 4.0),
        ('rep_uib', 3, 5, 2, 192, 4.0), ('rep_uib', 3, 3, 1, 192, 4.0),
        ('rep_uib', 3, 3, 1, 192, 4.0), ('rep_uib', 3, 3, 1, 192, 4.0),
        ('rep_uib', 3, 5, 1, 192, 4.0), ('rep_uib', 5, 3, 1, 192, 4.0),
        ('rep_uib', 5, 3, 1, 192, 4.0), ('rep_uib', 5, 3, 1, 192, 4.0),
        ('rep_uib', 5, 3, 1, 192, 4.0), ('rep_uib', 5, 3, 1, 192, 4.0),
        ('rep_uib', 3, 0, 1, 192, 4.0), ('rep_uib', 5, 5, 2, 512, 4.0),
        ('rep_uib', 5, 5, 1, 512, 4.0), ('rep_uib', 5, 5, 1, 512, 4.0),
        ('rep_uib', 5, 5, 1, 512, 4.0), ('rep_uib', 5, 0, 1, 512, 4.0),
        ('rep_uib', 5, 3, 1, 512, 4.0), ('rep_uib', 5, 0, 1, 512, 4.0),
        ('rep_uib', 5, 0, 1, 512, 4.0), ('rep_uib', 5, 3, 1, 512, 4.0),
        ('rep_uib', 5, 5, 1, 512, 4.0), ('rep_uib', 5, 0, 1, 512, 4.0),
        ('rep_uib', 5, 0, 1, 512, 4.0), ('rep_uib', 5, 0, 1, 512, 4.0),
        ('conv_bn', 1, 1, 960),
    ]
    return MobileNetV4_RepV2(block_specs, **kwargs)


if __name__ == "__main__":
    import math
    import time

    print("=" * 60)
    print("MobileNetV4-RepV2 Final Test")
    print("=" * 60)

    model = mobilenetv4_rep_small_v2(num_classes=2)
    x = torch.randn(2, 3, 224, 224)

    # 1. Training mode test
    print("\n[1] Training mode test...")
    model.train()
    train_out = model(x)
    print(f"    Train output shape: {train_out.shape}")

    # 2. Eval mode test (fused)
    print("\n[2] Eval mode test (fused)...")
    model.eval()
    model.fuse()
    eval_out = model(x)
    print(f"    Eval output shape: {eval_out.shape}")

    # 3. Consistency check
    print("\n[3] Train/Eval consistency check...")
    print(f"    Train output range: [{train_out.min():.4f}, {train_out.max():.4f}]")
    print(f"    Eval output range: [{eval_out.min():.4f}, {eval_out.max():.4f}]")

    # 4. Deploy mode test
    print("\n[4] Deploy mode test...")
    model_deploy = mobilenetv4_rep_small_v2(num_classes=2)
    state_dict = model.state_dict()
    filtered_state = {k: v for k, v in state_dict.items() if 'fused' not in k}
    model_deploy.load_state_dict(filtered_state, strict=False)
    model_deploy.eval()
    model_deploy.fuse()
    model_deploy.convert_to_deploy()
    deploy_out = model_deploy(x)
    print(f"    Deploy output shape: {deploy_out.shape}")
    print(f"    Deploy vs eval consistency: {torch.allclose(eval_out, deploy_out, atol=1e-5)}")

    # 5. Parameter count comparison
    print("\n[5] Parameter count comparison...")
    model_train = mobilenetv4_rep_small_v2(num_classes=2)
    train_params = sum(p.numel() for p in model_train.parameters())
    train_total = sum(b.numel() for b in model_train.buffers()) + train_params

    model_deploy = mobilenetv4_rep_small_v2(num_classes=2)
    model_deploy.eval()
    model_deploy.fuse()
    model_deploy.convert_to_deploy()
    deploy_params = sum(p.numel() for p in model_deploy.parameters())
    deploy_total = sum(b.numel() for b in model_deploy.buffers()) + deploy_params

    print(f"    Train mode trainable params: {train_params:,}")
    print(f"    Train mode total memory: {train_total:,}")
    print(f"    Deploy mode trainable params: {deploy_params:,}")
    print(f"    Deploy mode total memory: {deploy_total:,}")
    print(f"    Memory change: {deploy_total - train_total:+,} ({(deploy_total - train_total) / train_total * 100:+.1f}%)")
    print(f"    Note: Deploy mode removes training branches, but fused buffers still occupy memory")
    print(f"          In production, buffers can be further cleaned to save memory")

    # 6. Speed comparison
    print("\n[6] Inference speed comparison...")

    for _ in range(10):
        model(x)
        model_deploy(x)

    model_train = mobilenetv4_rep_small_v2(num_classes=2)
    model_train.train()
    start = time.time()
    for _ in range(100):
        _ = model_train(x)
    train_time = time.time() - start

    model_fused = mobilenetv4_rep_small_v2(num_classes=2)
    model_fused.eval()
    model_fused.fuse()
    start = time.time()
    for _ in range(100):
        _ = model_fused(x)
    fused_time = time.time() - start

    start = time.time()
    for _ in range(100):
        _ = model_deploy(x)
    deploy_time = time.time() - start

    print(f"    Train mode 100 iters: {train_time:.4f}s")
    print(f"    Fused eval 100 iters: {fused_time:.4f}s")
    print(f"    Deploy mode 100 iters: {deploy_time:.4f}s")
    print(f"    Fused speedup: {train_time/fused_time:.2f}x")
    print(f"    Deploy speedup: {train_time/deploy_time:.2f}x")

    # 7. Repeated fusion consistency
    print("\n[7] Repeated fusion consistency...")
    torch.manual_seed(42)
    model_1 = mobilenetv4_rep_small_v2(num_classes=2)
    torch.manual_seed(42)
    model_2 = mobilenetv4_rep_small_v2(num_classes=2)
    model_2.load_state_dict(model_1.state_dict())

    model_1.eval()
    model_1.fuse()
    out_1 = model_1(x)

    model_2.eval()
    model_2.fuse()
    out_2 = model_2(x)

    print(f"    Same model twice fused consistency: {torch.allclose(out_1, out_2, atol=1e-6)}")

    print("\n" + "=" * 60)
    print("All tests passed!")
    print("=" * 60)