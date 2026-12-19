"""BearingCNN: a framework-compatible quantized CNN for 4-class CWRU diagnosis.

The network follows the mandatory model structure of the DeepBurning-MixQ
generator: QuantConv2d layers, HWGQ/ImageInputQ activation wrappers,
BatchNorm2d, MaxPool2d, no Linear layers, and a 1x1 convolution head followed
by global average pooling.
"""
import os
import sys

import torch
import torch.nn as nn

_SRC_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)
from anypacking.quant_module import HWGQ, ImageInputQ, QuantActivConv2d  # noqa: E402


class BearingCNN(nn.Module):
    def __init__(self, in_ch=2, n_cls=4, widths=(16, 32, 48, 64), wbit=4, abit=8):
        super().__init__()
        self.meta = {
            "in_ch": in_ch,
            "n_cls": n_cls,
            "widths": list(widths),
            "wbit": wbit,
            "abit": abit,
        }
        w1, w2, w3, w4 = widths
        layers = []

        def conv_bn(cin, cout, first=False):
            quant = ImageInputQ if first else HWGQ
            layers.append(QuantActivConv2d(
                cin, cout, kernel_size=3, stride=1, padding=1, bias=False,
                ActQ=quant, wbit=wbit, abit=abit))
            layers.append(nn.BatchNorm2d(cout))

        conv_bn(in_ch, w1, first=True)
        conv_bn(w1, w1)
        layers.append(nn.MaxPool2d(2, 2))
        conv_bn(w1, w2)
        conv_bn(w2, w2)
        layers.append(nn.MaxPool2d(2, 2))
        conv_bn(w2, w3)
        conv_bn(w3, w3)
        layers.append(nn.MaxPool2d(2, 2))
        conv_bn(w3, w4)
        conv_bn(w4, w4)
        layers.append(nn.MaxPool2d(2, 2))
        layers.append(QuantActivConv2d(
            w4, n_cls, kernel_size=1, stride=1, padding=0, bias=True,
            ActQ=HWGQ, wbit=wbit, abit=abit))
        self.features = nn.Sequential(*layers)

    def forward(self, x):
        return self.features(x).mean(dim=(2, 3))

    def model_params(self):
        return dict(self.meta)

    def count_params(self):
        return sum(p.numel() for p in self.parameters())


def build_model(**kwargs):
    return BearingCNN(**kwargs)
