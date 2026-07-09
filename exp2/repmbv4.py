import torch
import torch.nn as nn
import torch.nn.functional as F

"""
RepVGGDW-style multi-branch training structure for improved training performance
"""


def make_divisible(value, divisor, min_value=None, round_down_protect=True):
    if min_value is None:
        min_value = divisor
    new_value = max(min_value, int(value + divisor / 2) // divisor * divisor)
    if round_down_protect and new_value < 0.9 * value:
        new_value += divisor
    return new_value


class UniversalInvertedBottleneck(nn.Module):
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
        super(UniversalInvertedBottleneck, self).__init__()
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
        self.expand_act = nn.ReLU(inplace=True)

        if middle_dw_kernel_size:
            self.middle_dw_conv = nn.Conv2d(expand_channels, expand_channels, middle_dw_kernel_size,
                                            stride if middle_dw_downsample else 1,
                                            (middle_dw_kernel_size - 1) // 2,
                                            groups=expand_channels, bias=False)
            self.middle_dw_norm = nn.BatchNorm2d(expand_channels)
            self.middle_dw_act = nn.ReLU(inplace=True)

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

# conv ---> act
class ConvBN(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride=1):
        super(ConvBN, self).__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size, stride,
                      (kernel_size - 1) // 2, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.block(x)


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

        # Initial depthwise conv branch
        if start_dw_kernel_size > 0:
            self.start_dw = nn.Sequential(
                nn.Conv2d(in_channels, in_channels, start_dw_kernel_size,
                          stride=1 if middle_dw_downsample else stride,
                          padding=(start_dw_kernel_size - 1) // 2,
                          groups=in_channels, bias=False),
                nn.BatchNorm2d(in_channels)
            )
        else:
            self.start_dw = None

        # Expansion layer
        expand_channels = make_divisible(in_channels * expand_ratio, 8)
        self.expand_channels = expand_channels
        self.expand = nn.Sequential(
            nn.Conv2d(in_channels, expand_channels, 1, bias=False),
            nn.BatchNorm2d(expand_channels),
            nn.ReLU6(inplace=True)
        )

        # Multi-branch structure
        self.middle_dw = nn.ModuleDict()
        if middle_dw_kernel_size > 0:
            # Main branch: 3x3 depthwise conv
            self.middle_dw['conv3x3'] = nn.Sequential(
                nn.Conv2d(expand_channels, expand_channels, middle_dw_kernel_size,
                          stride=stride if middle_dw_downsample else 1,
                          padding=(middle_dw_kernel_size - 1) // 2,
                          groups=expand_channels, bias=False),
                nn.BatchNorm2d(expand_channels))

            # Branch 1: 1x1 depthwise conv
            self.middle_dw['conv1x1'] = nn.Sequential(
                nn.Conv2d(expand_channels, expand_channels, 1,
                          stride=stride if middle_dw_downsample else 1,
                          groups=expand_channels, bias=False),
                nn.BatchNorm2d(expand_channels))

            # Branch 2: Identity mapping (only when stride=1)
            if stride == 1:
                self.middle_dw['identity'] = nn.BatchNorm2d(expand_channels)
        else:
            self.middle_dw = None

        # Projection layer
        self.proj = nn.Sequential(
            nn.Conv2d(expand_channels, out_channels, 1, bias=False),
            nn.BatchNorm2d(out_channels))

        # Residual connection
        if self.identity:
            self.shortcut = nn.Identity()
        else:
            self.shortcut = None

        # Fused parameters
        self.fused_middle_dw = None
        self.fused_proj = None

    def forward(self, x):
        shortcut = x

        # Initial depthwise conv
        if self.start_dw is not None:
            x = self.start_dw(x)

        # Expansion layer
        x = self.expand(x)

        # Middle depthwise conv
        if self.training:
            if self.middle_dw is not None and len(self.middle_dw) > 0:
                middle_out = sum(branch(x) for branch in self.middle_dw.values())
            else:
                middle_out = x  # Use input x if no branches
        else:
            if self.fused_middle_dw is None:
                self.fuse()  # Ensure parameters are fused
            if self.fused_middle_dw is not None:
                middle_out = F.conv2d(x, self.fused_middle_dw['weight'],
                                      self.fused_middle_dw['bias'],
                                      stride=self.stride if self.middle_dw_downsample else 1,
                                      padding=self.fused_middle_dw['padding'],
                                      groups=x.size(1))
            else:
                middle_out = x  # Use input x if no fused params

        x = F.relu(middle_out, inplace=True)

        # Projection layer
        if self.training:
            x = self.proj(x)
            if self.identity:
                x += self.shortcut(shortcut)
        else:
            if self.fused_proj is None:
                self.fuse()
            if self.fused_proj is not None:
                x = F.conv2d(x, self.fused_proj['weight'], self.fused_proj['bias'])
                if self.identity and self.shortcut is not None:
                    x += self.shortcut(shortcut)

        return x

    @torch.no_grad()
    def fuse(self):
        if self.middle_dw_kernel_size > 0 and self.middle_dw is not None:
            middle_weight, middle_bias = 0, 0
            pad_size = (self.middle_dw_kernel_size - 1) // 2

            for name, branch in self.middle_dw.items():
                if 'conv' in name:
                    conv, bn = branch[0], branch[1]
                    w = conv.weight * bn.weight[:, None, None, None] / torch.sqrt(bn.running_var + bn.eps)[:, None,
                                                                       None, None]
                    b = bn.bias - bn.weight * bn.running_mean / torch.sqrt(bn.running_var + bn.eps)

                    if '1x1' in name:
                        w = F.pad(w, [pad_size, pad_size, pad_size, pad_size])

                    middle_weight += w
                    middle_bias += b

                elif 'identity' in name:
                    bn = branch
                    w = torch.zeros(self.expand_channels, 1, self.middle_dw_kernel_size, self.middle_dw_kernel_size,
                                    device=bn.weight.device)
                    c = self.middle_dw_kernel_size // 2
                    w[:, 0, c, c] = bn.weight / torch.sqrt(bn.running_var + bn.eps)
                    b = bn.bias - bn.weight * bn.running_mean / torch.sqrt(bn.running_var + bn.eps)

                    middle_weight += w
                    middle_bias += b

            self.fused_middle_dw = {
                'weight': middle_weight,
                'bias': middle_bias,
                'padding': pad_size
            }

        if self.proj is not None:
            conv, bn = self.proj[0], self.proj[1]
            proj_w = conv.weight * bn.weight[:, None, None, None] / torch.sqrt(bn.running_var + bn.eps)[:, None, None,
                                                                    None]
            proj_b = bn.bias - bn.weight * bn.running_mean / torch.sqrt(bn.running_var + bn.eps)
            self.fused_proj = {
                'weight': proj_w,
                'bias': proj_b
            }
        return self



class MobileNetV4_Rep(nn.Module):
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
                raise NotImplementedError

        self.features = nn.Sequential(*layers)
        self.avgpool = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Linear(in_channels, num_classes)

    def forward(self, x):
        x = self.features(x)
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        x = self.classifier(x)
        return x

    @torch.no_grad()
    def fuse(self):
        for module in self.features:
            if hasattr(module, 'fuse'):
                module.fuse()
        return self


def mobilenetv4_rep_small(**kwargs):
    block_specs = [
        # conv_bn, kernel_size, stride, out_channels
        # uib, start_dw_kernel_size, middle_dw_kernel_size, stride, out_channels, expand_ratio
        # 112px
        ('conv_bn', 3, 2, 32),  # early_conv
        # 56px
        ('conv_bn', 3, 2, 32),  # early_conv
        ('conv_bn', 1, 1, 32),  # FFN
        # 28px
        ('conv_bn', 3, 2, 96),
        ('conv_bn', 1, 1, 64),
        # 14px
        ('rep_uib', 5, 5, 2, 96, 3.0),  # ExtraDW
        ('rep_uib', 0, 3, 1, 96, 2.0),  # IB
        ('rep_uib', 0, 3, 1, 96, 2.0),  # IB
        ('rep_uib', 0, 3, 1, 96, 2.0),  # IB
        ('rep_uib', 0, 3, 1, 96, 2.0),  # IB
        ('rep_uib', 3, 0, 1, 96, 4.0),  # ConvNext
        # 7px
        ('uib', 3, 3, 2, 128, 6.0),  # ExtraDW
        ('uib', 5, 5, 1, 128, 4.0),  # ExtraDW
        ('uib', 0, 5, 1, 128, 4.0),  # IB
        ('uib', 0, 5, 1, 128, 3.0),  # IB
        ('uib', 0, 3, 1, 128, 4.0),  # IB
        ('uib', 0, 3, 1, 128, 4.0),  # IB
        ('conv_bn', 1, 1, 960),  # Conv
    ]
    return MobileNetV4_Rep(block_specs, **kwargs)


def mobilenetv4_rep_medium(**kwargs):
    """
    Constructs a MobileNetV4-Conv-Medium model
    """
    block_specs = [
        ('conv_bn', 3, 2, 32),
        ('conv_bn', 3, 2, 128),
        ('conv_bn', 1, 1, 48),
        # 3rd stage
        ('rep_uib', 3, 5, 2, 80, 4.0),
        ('rep_uib', 3, 3, 1, 80, 2.0),
        # 4th stage
        ('rep_uib', 3, 5, 2, 160, 6.0),
        ('rep_uib', 3, 3, 1, 160, 4.0),
        ('rep_uib', 3, 3, 1, 160, 4.0),
        ('rep_uib', 3, 5, 1, 160, 4.0),
        ('rep_uib', 3, 3, 1, 160, 4.0),
        ('rep_uib', 3, 0, 1, 160, 4.0),
        ('rep_uib', 0, 0, 1, 160, 2.0),
        ('rep_uib', 3, 0, 1, 160, 4.0),
        # 5th stage
        ('rep_uib', 5, 5, 2, 256, 6.0),
        ('rep_uib', 5, 5, 1, 256, 4.0),
        ('rep_uib', 3, 5, 1, 256, 4.0),
        ('rep_uib', 3, 5, 1, 256, 4.0),
        ('rep_uib', 0, 0, 1, 256, 4.0),
        ('rep_uib', 3, 0, 1, 256, 4.0),
        ('rep_uib', 3, 5, 1, 256, 2.0),
        ('rep_uib', 5, 5, 1, 256, 4.0),
        ('rep_uib', 0, 0, 1, 256, 4.0),
        ('rep_uib', 0, 0, 1, 256, 4.0),
        ('rep_uib', 5, 0, 1, 256, 2.0),
        # FC layers
        ('conv_bn', 1, 1, 960),
    ]

    return MobileNetV4_Rep(block_specs, **kwargs)


def mobilenetv4_rep_large(**kwargs):
    """
    Constructs a MobileNetV4-Conv-Large model
    """
    block_specs = [
        ('conv_bn', 3, 2, 24),
        ('conv_bn', 3, 2, 96),
        ('conv_bn', 1, 1, 48),
        ('rep_uib', 3, 5, 2, 96, 4.0),
        ('rep_uib', 3, 3, 1, 96, 4.0),
        ('rep_uib', 3, 5, 2, 192, 4.0),
        ('rep_uib', 3, 3, 1, 192, 4.0),
        ('rep_uib', 3, 3, 1, 192, 4.0),
        ('rep_uib', 3, 3, 1, 192, 4.0),
        ('rep_uib', 3, 5, 1, 192, 4.0),
        ('rep_uib', 5, 3, 1, 192, 4.0),
        ('rep_uib', 5, 3, 1, 192, 4.0),
        ('rep_uib', 5, 3, 1, 192, 4.0),
        ('rep_uib', 5, 3, 1, 192, 4.0),
        ('rep_uib', 5, 3, 1, 192, 4.0),
        ('rep_uib', 3, 0, 1, 192, 4.0),
        ('rep_uib', 5, 5, 2, 512, 4.0),
        ('rep_uib', 5, 5, 1, 512, 4.0),
        ('rep_uib', 5, 5, 1, 512, 4.0),
        ('rep_uib', 5, 5, 1, 512, 4.0),
        ('rep_uib', 5, 0, 1, 512, 4.0),
        ('rep_uib', 5, 3, 1, 512, 4.0),
        ('rep_uib', 5, 0, 1, 512, 4.0),
        ('rep_uib', 5, 0, 1, 512, 4.0),
        ('rep_uib', 5, 3, 1, 512, 4.0),
        ('rep_uib', 5, 5, 1, 512, 4.0),
        ('rep_uib', 5, 0, 1, 512, 4.0),
        ('rep_uib', 5, 0, 1, 512, 4.0),
        ('rep_uib', 5, 0, 1, 512, 4.0),
        ('conv_bn', 1, 1, 960),
    ]

    return MobileNetV4_Rep(block_specs, **kwargs)

if __name__ == "__main__":
    # Test code
    model = mobilenetv4_rep_small(num_classes=2)
    print(model)
    # # Training mode
    # model.train()
    x = torch.randn(1, 3, 224, 224)
    # train_out = model(x)
    # print("Train output:", train_out.shape)
    #
    # # Fuse parameters
    model.eval()
    model.fuse()
    #
    # # Inference mode
    eval_out = model(x)
    print("Eval output:", eval_out.shape)
    #
    # # Check output consistency
    # print("Consistency check:", torch.allclose(train_out, eval_out, atol=1e-5))
