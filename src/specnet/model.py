"""BearingCNN models for 4-class CWRU diagnosis.

``BearingMixQ`` is the bit-width search supernet used by the full
AnyPackingNet / DeepBurning-MixQ flow.  It keeps the BearingCNN topology and
uses the framework's ``MixActivConv2d`` layers.  ``BearingCNN`` is the
fixed-bit counterpart used after the bit-width architecture has been selected.
"""
import os
import sys

import torch
import torch.nn as nn

_SRC_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)
from anypacking.quant_module import (  # noqa: E402
    HWGQ,
    ImageInputQ,
    MixActivConv2d,
    QuantActivConv2d,
)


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


class BearingMixQ(nn.Module):
    """BearingCNN supernet with per-layer searchable weight/activation bits.

    Input is fixed to 2x32x32 and the input quantizer is fixed to 8-bit
    (ImageInputQ), matching the board data format.  Weight bits and the
    activation bits of the hidden layers are searched over ``wbits`` and
    ``abits`` using the AnyPackingNet ``MixActivConv2d`` blocks.
    """

    def __init__(
        self,
        in_ch=2,
        n_cls=4,
        widths=(16, 32, 48, 64),
        wbits=(2, 3, 4, 5, 6, 7, 8),
        abits=(2, 3, 4, 5, 6, 7, 8),
        share_weight=True,
    ):
        super().__init__()
        widths = tuple(widths)
        wbits = list(wbits)
        abits = list(abits)
        self.meta = {
            "model": "BearingMixQ",
            "in_ch": in_ch,
            "n_cls": n_cls,
            "widths": list(widths),
            "wbits": wbits,
            "abits": abits,
            "input_abit": 8,
            "share_weight": share_weight,
        }
        self.conv_func = MixActivConv2d
        w1, w2, w3, w4 = widths
        conv_kw = {
            "kernel_size": 3,
            "stride": 1,
            "padding": 1,
            "bias": False,
        }
        qspace = {"wbits": wbits, "abits": abits, "share_weight": share_weight}
        layers = []

        def conv_bn(cin, cout, first=False):
            act = ImageInputQ if first else HWGQ
            kwargs = qspace.copy()
            if first:
                # The board input format is fixed to 8-bit uint8.
                kwargs["abits"] = [8]
            layers.append(self.conv_func(cin, cout, ActQ=act, **conv_kw, **kwargs))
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
        layers.append(
            self.conv_func(
                w4,
                n_cls,
                kernel_size=1,
                stride=1,
                padding=0,
                bias=False,
                ActQ=HWGQ,
                **qspace,
            )
        )
        self.layers = nn.Sequential(*layers)

    def forward(self, x):
        return self.layers(x).mean(dim=(2, 3))

    def model_params(self):
        return dict(self.meta)

    def count_params(self):
        return sum(p.numel() for p in self.parameters())

    def fetch_best_arch(self):
        sum_bitops = sum_bita = sum_bitw = sum_dsps = 0
        sum_mixbitops = sum_mixbita = sum_mixbitw = sum_mixdsps = 0
        best_arch = None
        layer_idx = 0
        for m in self.modules():
            if isinstance(m, self.conv_func):
                result = m.fetch_best_arch(layer_idx)
                (
                    layer_arch,
                    bitops,
                    bita,
                    bitw,
                    mixbitops,
                    mixbita,
                    mixbitw,
                    dsps,
                    mixdsps,
                ) = result[:9]
                if best_arch is None:
                    best_arch = layer_arch
                else:
                    for key, value in layer_arch.items():
                        best_arch[key].append(value[0])
                sum_bitops += bitops
                sum_bita += bita
                sum_bitw += bitw
                sum_mixbitops += mixbitops
                sum_mixbita += mixbita
                sum_mixbitw += mixbitw
                sum_dsps += dsps
                sum_mixdsps += mixdsps
                layer_idx += 1
        return (
            best_arch,
            sum_bitops,
            sum_bita,
            sum_bitw,
            sum_mixbitops,
            sum_mixbita,
            sum_mixbitw,
            sum_dsps,
            sum_mixdsps,
        )

    def complexity_loss(self):
        size_product = []
        loss = 0.0
        for m in self.modules():
            if isinstance(m, self.conv_func):
                loss += m.complexity_loss()
                size_product.append(m.size_product)
        return loss / size_product[0].item()

    def complexity_loss_trivial(self):
        size_product = []
        loss = 0.0
        for m in self.modules():
            if isinstance(m, self.conv_func):
                loss += m.complexity_loss_trivial()
                size_product.append(m.size_product)
        return loss / size_product[0].item()


def build_mixq_model(**kwargs):
    return BearingMixQ(**kwargs)


class BearingFixQ(nn.Module):
    """Fixed-bit BearingCNN built from a searched MixQ architecture.

    ``wbits`` and ``abits`` are per-layer lists of length 9 (layer 0 is the
    ImageInputQ input quantizer, layers 1..7 are hidden HWGQ layers, layer 8 is
    the 1x1 HWGQ head).
    """

    def __init__(
        self,
        in_ch=2,
        n_cls=4,
        widths=(16, 32, 48, 64),
        wbits=None,
        abits=None,
        head_bias=True,
    ):
        super().__init__()
        widths = tuple(widths)
        wbits = [4] * 9 if wbits is None else [int(x) for x in wbits]
        abits = [8] * 9 if abits is None else [int(x) for x in abits]
        if len(wbits) != 9 or len(abits) != 9:
            raise ValueError("BearingFixQ expects 9 per-layer wbits and abits")
        self.meta = {
            "model": "BearingFixQ",
            "in_ch": in_ch,
            "n_cls": n_cls,
            "widths": list(widths),
            "wbits": list(wbits),
            "abits": list(abits),
            "head_bias": bool(head_bias),
        }
        w1, w2, w3, w4 = widths
        layers = []
        layer_idx = 0

        def conv_bn(cin, cout, first=False):
            nonlocal layer_idx
            quant = ImageInputQ if first else HWGQ
            layers.append(QuantActivConv2d(
                cin, cout, kernel_size=3, stride=1, padding=1, bias=False,
                ActQ=quant, wbit=wbits[layer_idx], abit=abits[layer_idx]))
            layer_idx += 1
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
            w4, n_cls, kernel_size=1, stride=1, padding=0, bias=head_bias,
            ActQ=HWGQ, wbit=wbits[layer_idx], abit=abits[layer_idx]))
        self.layers = nn.Sequential(*layers)

    def forward(self, x):
        return self.layers(x).mean(dim=(2, 3))

    def model_params(self):
        return dict(self.meta)

    def count_params(self):
        return sum(p.numel() for p in self.parameters())


def build_fixq_model(**kwargs):
    return BearingFixQ(**kwargs)
