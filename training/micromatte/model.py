from __future__ import annotations

import copy
from typing import Literal

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

ActivationName = Literal["relu", "relu6", "hardswish", "hardsigmoid", "none"]
VariantName = Literal["s", "m", "v2", "v25", "v3"]

VARIANT_CONFIGS: dict[VariantName, dict[str, object]] = {
    "s": {
        "enc_channels": [12, 20, 32, 48],
        "dec_channels": [24, 16, 12],
        "r1_channels": 24,
        "r2_channels": 8,
        "output_scale": 2,
    },
    "m": {
        "enc_channels": [16, 28, 44, 64],
        "dec_channels": [32, 20, 16],
        "r1_channels": 32,
        "r2_channels": 10,
        "output_scale": 2,
    },
    "v2": {
        "enc_channels": [16, 16, 24, 48],
        "dec_channels": [32, 24, 16, 12],
        "r1_channels": 32,
        "r2_channels": 12,
        "output_scale": 1,
    },
    "v25": {
        "enc_channels": [16, 16, 24, 96],
        "dec_channels": [40, 24, 16, 12],
        "r1_channels": 40,
        "r2_channels": 12,
        "output_scale": 1,
    },
    "v3": {
        "enc_channels": [16, 24, 40, 160],
        "dec_channels": [64, 40, 24, 20],
        "r1_channels": 64,
        "r2_channels": 20,
        "output_scale": 1,
    },
}


def _make_activation(name: ActivationName) -> nn.Module:
    if name == "relu":
        return nn.ReLU(inplace=False)
    if name == "relu6":
        return nn.ReLU6(inplace=False)
    if name == "hardswish":
        return nn.Hardswish(inplace=False)
    if name == "hardsigmoid":
        return nn.Hardsigmoid(inplace=False)
    if name == "none":
        return nn.Identity()
    raise ValueError(f"Unsupported activation: {name}")


def _fuse_conv_bn_weights(
    conv_weight: Tensor,
    conv_bias: Tensor | None,
    bn: nn.BatchNorm2d,
) -> tuple[Tensor, Tensor]:
    assert bn.running_mean is not None and bn.running_var is not None
    gamma = bn.weight
    beta = bn.bias
    mean = bn.running_mean
    var = bn.running_var
    eps = bn.eps

    inv_std = torch.rsqrt(var + eps)
    scale = gamma * inv_std
    fused_weight = conv_weight * scale.reshape(-1, 1, 1, 1)
    bias_base = conv_bias if conv_bias is not None else torch.zeros_like(mean)
    fused_bias = (bias_base - mean) * scale + beta
    return fused_weight, fused_bias


class ConvBNAct(nn.Module):
    def __init__(
        self,
        in_ch: int,
        out_ch: int,
        kernel_size: int = 1,
        stride: int = 1,
        padding: int | None = None,
        dilation: int = 1,
        groups: int = 1,
        act: ActivationName = "relu6",
        bn_eps: float = 1e-5,
        bn_momentum: float = 0.1,
    ) -> None:
        super().__init__()
        if padding is None:
            padding = ((kernel_size - 1) // 2) * dilation
        self.in_ch = in_ch
        self.out_ch = out_ch
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.dilation = dilation
        self.groups = groups
        self.act_name: ActivationName = act
        self.is_fused = False

        self.conv = nn.Conv2d(
            in_ch,
            out_ch,
            kernel_size=kernel_size,
            stride=stride,
            padding=padding,
            dilation=dilation,
            groups=groups,
            bias=False,
        )
        self.bn: nn.BatchNorm2d | None = nn.BatchNorm2d(out_ch, eps=bn_eps, momentum=bn_momentum)
        self.act = _make_activation(act)

    def fuse(self) -> ConvBNAct:
        if self.is_fused:
            return self
        assert self.bn is not None
        fused_w, fused_b = _fuse_conv_bn_weights(self.conv.weight, self.conv.bias, self.bn)
        fused_conv = nn.Conv2d(
            self.in_ch,
            self.out_ch,
            kernel_size=self.kernel_size,
            stride=self.stride,
            padding=self.padding,
            dilation=self.dilation,
            groups=self.groups,
            bias=True,
        ).to(device=fused_w.device, dtype=fused_w.dtype)
        with torch.no_grad():
            fused_conv.weight.copy_(fused_w)
            fused_conv.bias.copy_(fused_b)
        self.conv = fused_conv
        self.bn = None
        self.is_fused = True
        return self

    def forward(self, x: Tensor) -> Tensor:
        x = self.conv(x)
        if self.bn is not None:
            x = self.bn(x)
        return self.act(x)


class RepConv3x3(nn.Module):
    def __init__(
        self,
        in_ch: int,
        out_ch: int,
        stride: int = 1,
        groups: int = 1,
        act: ActivationName = "relu6",
    ) -> None:
        super().__init__()
        self.in_ch = in_ch
        self.out_ch = out_ch
        self.stride = stride
        self.groups = groups
        self.act_name: ActivationName = act
        self.is_fused = False

        self.branch_3x3: nn.Sequential | None = nn.Sequential(
            nn.Conv2d(
                in_ch,
                out_ch,
                kernel_size=3,
                stride=stride,
                padding=1,
                groups=groups,
                bias=False,
            ),
            nn.BatchNorm2d(out_ch),
        )
        self.branch_1x1: nn.Sequential | None = nn.Sequential(
            nn.Conv2d(
                in_ch,
                out_ch,
                kernel_size=1,
                stride=stride,
                padding=0,
                groups=groups,
                bias=False,
            ),
            nn.BatchNorm2d(out_ch),
        )
        self.branch_id: nn.BatchNorm2d | None = (
            nn.BatchNorm2d(in_ch) if (in_ch == out_ch and stride == 1) else None
        )
        self.fused_conv: nn.Conv2d | None = None
        self.act = _make_activation(act)

    def _get_equivalent_kernel_bias(self) -> tuple[Tensor, Tensor]:
        assert self.branch_3x3 is not None and self.branch_1x1 is not None
        conv3, bn3 = self.branch_3x3[0], self.branch_3x3[1]
        conv1, bn1 = self.branch_1x1[0], self.branch_1x1[1]
        w3, b3 = _fuse_conv_bn_weights(conv3.weight, conv3.bias, bn3)
        w1, b1 = _fuse_conv_bn_weights(conv1.weight, conv1.bias, bn1)
        w1_pad = F.pad(w1, (1, 1, 1, 1))

        w_total = w3 + w1_pad
        b_total = b3 + b1

        if self.branch_id is not None:
            input_dim = self.in_ch // self.groups
            id_kernel = torch.zeros(
                self.out_ch,
                input_dim,
                3,
                3,
                dtype=w3.dtype,
                device=w3.device,
            )
            for i in range(self.out_ch):
                id_kernel[i, i % input_dim, 1, 1] = 1.0
            wid, bid = _fuse_conv_bn_weights(id_kernel, None, self.branch_id)
            w_total = w_total + wid
            b_total = b_total + bid

        return w_total, b_total

    def fuse(self) -> RepConv3x3:
        if self.is_fused:
            return self
        fused_w, fused_b = self._get_equivalent_kernel_bias()
        fused_conv = nn.Conv2d(
            self.in_ch,
            self.out_ch,
            kernel_size=3,
            stride=self.stride,
            padding=1,
            groups=self.groups,
            bias=True,
        ).to(device=fused_w.device, dtype=fused_w.dtype)
        with torch.no_grad():
            fused_conv.weight.copy_(fused_w)
            fused_conv.bias.copy_(fused_b)
        self.fused_conv = fused_conv
        self.branch_3x3 = None
        self.branch_1x1 = None
        self.branch_id = None
        self.is_fused = True
        return self

    def forward(self, x: Tensor) -> Tensor:
        if self.fused_conv is not None:
            return self.act(self.fused_conv(x))
        assert self.branch_3x3 is not None and self.branch_1x1 is not None
        out = self.branch_3x3(x) + self.branch_1x1(x)
        if self.branch_id is not None:
            out = out + self.branch_id(x)
        return self.act(out)


class SEBlock(nn.Module):
    def __init__(
        self,
        ch: int,
        reduction: int = 4,
        mid_ch: int | None = None,
        act: ActivationName = "relu6",
    ) -> None:
        super().__init__()
        mid = max(4, ch // reduction) if mid_ch is None else mid_ch
        self.fc1 = nn.Conv2d(ch, mid, kernel_size=1, bias=True)
        self.act = _make_activation(act)
        self.fc2 = nn.Conv2d(mid, ch, kernel_size=1, bias=True)
        self.gate = nn.Hardsigmoid(inplace=False)

    def forward(self, x: Tensor) -> Tensor:
        scale = x.mean(dim=(2, 3), keepdim=True)
        scale = self.fc1(scale)
        scale = self.act(scale)
        scale = self.fc2(scale)
        scale = self.gate(scale)
        return x * scale


class MBV3InvertedResidual(nn.Module):
    def __init__(
        self,
        in_ch: int,
        exp_ch: int,
        out_ch: int,
        kernel_size: int,
        stride: int,
        dilation: int = 1,
        se_mid_ch: int | None = None,
        act: ActivationName = "relu",
    ) -> None:
        super().__init__()
        self.use_res = stride == 1 and in_ch == out_ch
        self.expand: ConvBNAct | None = (
            ConvBNAct(
                in_ch,
                exp_ch,
                kernel_size=1,
                act=act,
                bn_eps=1e-3,
                bn_momentum=0.01,
            )
            if exp_ch != in_ch
            else None
        )
        self.dw = ConvBNAct(
            exp_ch,
            exp_ch,
            kernel_size=kernel_size,
            stride=stride,
            dilation=dilation,
            groups=exp_ch,
            act=act,
            bn_eps=1e-3,
            bn_momentum=0.01,
        )
        self.se: SEBlock | None = (
            SEBlock(exp_ch, mid_ch=se_mid_ch, act="relu") if se_mid_ch is not None else None
        )
        self.proj = ConvBNAct(
            exp_ch,
            out_ch,
            kernel_size=1,
            act="none",
            bn_eps=1e-3,
            bn_momentum=0.01,
        )

    def forward(self, x: Tensor) -> Tensor:
        h = self.expand(x) if self.expand is not None else x
        h = self.dw(h)
        if self.se is not None:
            h = self.se(h)
        h = self.proj(h)
        return x + h if self.use_res else h


class UIBBlock(nn.Module):
    def __init__(
        self,
        in_ch: int,
        out_ch: int,
        stride: int = 1,
        expand: float = 2.0,
        dw_k: int = 3,
        se: bool = False,
        act: ActivationName = "hardswish",
    ) -> None:
        super().__init__()
        mid = max(4, int(round(in_ch * expand)))
        self.use_res = stride == 1 and in_ch == out_ch

        self.expand = ConvBNAct(in_ch, mid, kernel_size=1, act=act)
        self.dw = ConvBNAct(mid, mid, kernel_size=dw_k, stride=stride, groups=mid, act=act)
        self.se = SEBlock(mid) if se else nn.Identity()
        self.proj = ConvBNAct(mid, out_ch, kernel_size=1, act="none")

    def forward(self, x: Tensor) -> Tensor:
        h = self.expand(x)
        h = self.dw(h)
        h = self.se(h)
        h = self.proj(h)
        return x + h if self.use_res else h


class ExtraDWBlock(nn.Module):
    def __init__(
        self,
        in_ch: int,
        out_ch: int,
        stride: int = 1,
        expand: float = 2.0,
        k1: int = 3,
        k2: int = 5,
        se: bool = False,
        act: ActivationName = "hardswish",
    ) -> None:
        super().__init__()
        mid = max(4, int(round(in_ch * expand)))
        self.use_res = stride == 1 and in_ch == out_ch

        self.dw1 = ConvBNAct(in_ch, in_ch, kernel_size=k1, stride=1, groups=in_ch, act=act)
        self.expand = ConvBNAct(in_ch, mid, kernel_size=1, act=act)
        self.dw2 = ConvBNAct(mid, mid, kernel_size=k2, stride=stride, groups=mid, act=act)
        self.se = SEBlock(mid) if se else nn.Identity()
        self.proj = ConvBNAct(mid, out_ch, kernel_size=1, act="none")

    def forward(self, x: Tensor) -> Tensor:
        h = self.dw1(x)
        h = self.expand(h)
        h = self.dw2(h)
        h = self.se(h)
        h = self.proj(h)
        return x + h if self.use_res else h


class StarDW5Block(nn.Module):
    def __init__(
        self,
        in_ch: int,
        out_ch: int,
        expand: float = 2.0,
        se: bool = False,
        act: ActivationName = "relu6",
    ) -> None:
        super().__init__()
        mid = max(4, int(round(in_ch * expand)))
        self.use_res = in_ch == out_ch

        self.f1 = ConvBNAct(in_ch, mid, kernel_size=1, act=act)
        self.f2 = ConvBNAct(in_ch, mid, kernel_size=1, act="none")
        self.dw = ConvBNAct(mid, mid, kernel_size=5, groups=mid, act=act)
        self.se = SEBlock(mid) if se else nn.Identity()
        self.proj = ConvBNAct(mid, out_ch, kernel_size=1, act="none")

    def forward(self, x: Tensor) -> Tensor:
        h = self.f1(x) * self.f2(x)
        h = self.dw(h)
        h = self.se(h)
        h = self.proj(h)
        return x + h if self.use_res else h


class LRASPP(nn.Module):
    def __init__(self, in_ch: int, out_ch: int) -> None:
        super().__init__()
        self.local_branch = ConvBNAct(in_ch, out_ch, kernel_size=1, act="relu6")
        self.global_conv = nn.Conv2d(in_ch, out_ch, kernel_size=1, bias=True)
        self.global_gate = nn.Hardsigmoid(inplace=False)

    def forward(self, x: Tensor) -> Tensor:
        local = self.local_branch(x)
        ctx = x.mean(dim=(2, 3), keepdim=True)
        ctx = self.global_gate(self.global_conv(ctx))
        return local * ctx


class LRASPPContext(nn.Module):
    def __init__(self, in_ch: int, out_ch: int) -> None:
        super().__init__()
        self.local_pw = ConvBNAct(in_ch, out_ch, kernel_size=1, act="relu6")
        self.ctx_dw = ConvBNAct(
            in_ch,
            in_ch,
            kernel_size=3,
            stride=1,
            dilation=2,
            groups=in_ch,
            act="relu6",
        )
        self.ctx_pw = ConvBNAct(in_ch, out_ch, kernel_size=1, act="relu6")
        self.global_conv = nn.Conv2d(in_ch, out_ch, kernel_size=1, bias=True)
        self.global_gate = nn.Hardsigmoid(inplace=False)

    def forward(self, x: Tensor) -> Tensor:
        local = self.local_pw(x) + self.ctx_pw(self.ctx_dw(x))
        ctx = self.global_gate(self.global_conv(x.mean(dim=(2, 3), keepdim=True)))
        return local * ctx


class DSConvGRU(nn.Module):
    def __init__(self, in_ch: int, hidden_ch: int | None = None) -> None:
        super().__init__()
        if hidden_ch is None:
            hidden_ch = in_ch
        if hidden_ch <= 0 or hidden_ch > in_ch:
            raise ValueError(f"hidden_ch ({hidden_ch}) must be in [1, {in_ch}]")
        self.in_ch = in_ch
        self.hidden_ch = hidden_ch
        self.split_mode = hidden_ch < in_ch

        cat_ch = hidden_ch * 2
        self.gates_dw = ConvBNAct(cat_ch, cat_ch, kernel_size=3, groups=cat_ch, act="none")
        self.gates_pw = nn.Conv2d(cat_ch, hidden_ch * 2, kernel_size=1, bias=True)

        self.cand_dw = ConvBNAct(cat_ch, cat_ch, kernel_size=3, groups=cat_ch, act="none")
        self.cand_pw = nn.Conv2d(cat_ch, hidden_ch, kernel_size=1, bias=True)

    def forward(self, x: Tensor, h: Tensor | None = None) -> tuple[Tensor, Tensor]:
        if self.split_mode:
            x_rec = x[:, : self.hidden_ch]
            x_pass = x[:, self.hidden_ch :]
        else:
            x_rec = x
            x_pass = None

        if h is None:
            h = torch.zeros(
                x_rec.shape[0],
                self.hidden_ch,
                x_rec.shape[2],
                x_rec.shape[3],
                dtype=x_rec.dtype,
                device=x_rec.device,
            )

        xh = torch.cat([x_rec, h], dim=1)
        gates = self.gates_pw(self.gates_dw(xh))
        r, z = torch.chunk(torch.sigmoid(gates), chunks=2, dim=1)

        xrh = torch.cat([x_rec, r * h], dim=1)
        h_tilde = torch.tanh(self.cand_pw(self.cand_dw(xrh)))
        h_next = (1.0 - z) * h + z * h_tilde

        if x_pass is not None:
            out = torch.cat([h_next, x_pass], dim=1)
        else:
            out = h_next
        return out, h_next


class Dec1(nn.Module):
    def __init__(self, in_ch: int, skip_ch: int, out_ch: int) -> None:
        super().__init__()
        self.fuse_pw = ConvBNAct(in_ch + skip_ch, out_ch, kernel_size=1, act="relu6")
        self.refine = RepConv3x3(out_ch, out_ch, act="relu6")

    def forward(self, x: Tensor, skip: Tensor) -> Tensor:
        x_up = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
        return self.refine(self.fuse_pw(torch.cat([x_up, skip], dim=1)))


class Dec2(nn.Module):
    def __init__(self, in_ch: int, skip_ch: int, out_ch: int) -> None:
        super().__init__()
        self.fuse_pw = ConvBNAct(in_ch + skip_ch, out_ch, kernel_size=1, act="relu6")
        self.refine_dw = ConvBNAct(out_ch, out_ch, kernel_size=3, groups=out_ch, act="relu6")
        self.refine_pw = ConvBNAct(out_ch, out_ch, kernel_size=1, act="relu6")

    def forward(self, x: Tensor, skip: Tensor) -> Tensor:
        x_up = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
        h = self.fuse_pw(torch.cat([x_up, skip], dim=1))
        return self.refine_pw(self.refine_dw(h))


class Dec3Detail(nn.Module):
    def __init__(self, in_ch: int, skip_ch: int, out_ch: int) -> None:
        super().__init__()
        self.fuse_pw = ConvBNAct(in_ch + skip_ch + 3, out_ch, kernel_size=1, act="relu6")
        self.refine_dw = ConvBNAct(out_ch, out_ch, kernel_size=3, groups=out_ch, act="relu6")
        self.refine_pw = ConvBNAct(out_ch, out_ch, kernel_size=1, act="relu6")

    def forward(self, x: Tensor, skip: Tensor, rgb: Tensor) -> Tensor:
        target_hw = skip.shape[-2:]
        x_up = F.interpolate(x, size=target_hw, mode="bilinear", align_corners=False)
        rgb_half = F.interpolate(rgb, size=target_hw, mode="bilinear", align_corners=False)
        h = self.fuse_pw(torch.cat([x_up, skip, rgb_half], dim=1))
        return self.refine_pw(self.refine_dw(h))


class Dec4FullRes(nn.Module):
    def __init__(self, in_ch: int, out_ch: int = 12) -> None:
        super().__init__()
        self.fuse_pw = ConvBNAct(in_ch + 3, out_ch, kernel_size=1, act="relu6")
        self.refine_dw = ConvBNAct(out_ch, out_ch, kernel_size=3, groups=out_ch, act="relu6")
        self.refine_pw = ConvBNAct(out_ch, out_ch, kernel_size=1, act="relu6")

    def forward(self, x: Tensor, rgb: Tensor) -> Tensor:
        target_hw = rgb.shape[-2:]
        x_up = F.interpolate(x, size=target_hw, mode="bilinear", align_corners=False)
        h = self.fuse_pw(torch.cat([x_up, rgb], dim=1))
        return self.refine_pw(self.refine_dw(h))


class Head(nn.Module):
    def __init__(self, in_ch: int = 12) -> None:
        super().__init__()
        self.proj = nn.Conv2d(in_ch, 4, kernel_size=1, bias=True)

    def forward(self, x: Tensor) -> tuple[Tensor, Tensor]:
        out = self.proj(x)
        alpha_logit = out[:, :1]
        delta_f = torch.tanh(out[:, 1:])
        return alpha_logit, delta_f


def _copy_conv_bn_act(dst: ConvBNAct, src: nn.Module) -> None:
    src_conv = src[0]  # type: ignore[index]
    src_bn = src[1]  # type: ignore[index]
    assert isinstance(src_conv, nn.Conv2d) and isinstance(src_bn, nn.BatchNorm2d)
    assert dst.bn is not None
    dst.conv.weight.copy_(src_conv.weight)
    if src_conv.bias is not None and dst.conv.bias is not None:
        dst.conv.bias.copy_(src_conv.bias)
    dst.bn.weight.copy_(src_bn.weight)
    dst.bn.bias.copy_(src_bn.bias)
    assert dst.bn.running_mean is not None and src_bn.running_mean is not None
    assert dst.bn.running_var is not None and src_bn.running_var is not None
    dst.bn.running_mean.copy_(src_bn.running_mean)
    dst.bn.running_var.copy_(src_bn.running_var)
    dst.bn.num_batches_tracked.copy_(src_bn.num_batches_tracked)


def _copy_mbv3_ir(dst: MBV3InvertedResidual, src: nn.Module) -> None:
    block = src.block  # type: ignore[attr-defined]
    idx = 0
    if dst.expand is not None:
        _copy_conv_bn_act(dst.expand, block[idx])
        idx += 1
    _copy_conv_bn_act(dst.dw, block[idx])
    idx += 1
    if dst.se is not None:
        src_se = block[idx]
        dst.se.fc1.weight.copy_(src_se.fc1.weight)
        assert dst.se.fc1.bias is not None and src_se.fc1.bias is not None
        dst.se.fc1.bias.copy_(src_se.fc1.bias)
        dst.se.fc2.weight.copy_(src_se.fc2.weight)
        assert dst.se.fc2.bias is not None and src_se.fc2.bias is not None
        dst.se.fc2.bias.copy_(src_se.fc2.bias)
        idx += 1
    _copy_conv_bn_act(dst.proj, block[idx])


class MicroMatte(nn.Module):
    def __init__(self, variant: VariantName = "s", pretrained_backbone: bool = False) -> None:
        super().__init__()
        if variant not in VARIANT_CONFIGS:
            raise ValueError(f"Unknown MicroMatte variant '{variant}'. Expected one of {list(VARIANT_CONFIGS)}.")
        cfg = VARIANT_CONFIGS[variant]
        c0, c1, c2, c3 = cfg["enc_channels"]  # type: ignore[misc]
        dec_channels = list(cfg["dec_channels"])  # type: ignore[arg-type]
        r1_ch = int(cfg["r1_channels"])  # type: ignore[arg-type]
        r2_ch = int(cfg["r2_channels"])  # type: ignore[arg-type]
        output_scale = int(cfg["output_scale"])  # type: ignore[arg-type]

        self.variant: VariantName = variant
        self.enc_channels: list[int] = [c0, c1, c2, c3]
        self.dec_channels: list[int] = dec_channels
        self.r1_channels: int = r1_ch
        self.r2_channels: int = r2_ch
        self.output_scale: int = output_scale
        self.is_fused: bool = False

        if variant == "v3":
            d0, d1, d2, d3 = dec_channels
            self.register_buffer(
                "_imagenet_mean",
                torch.tensor([0.485, 0.456, 0.406], dtype=torch.float32).view(1, 3, 1, 1),
                persistent=False,
            )
            self.register_buffer(
                "_imagenet_std",
                torch.tensor([0.229, 0.224, 0.225], dtype=torch.float32).view(1, 3, 1, 1),
                persistent=False,
            )

            self.enc0: nn.Module = nn.Sequential(
                ConvBNAct(3, 16, kernel_size=3, stride=2, act="hardswish", bn_eps=1e-3, bn_momentum=0.01),
                MBV3InvertedResidual(16, 16, 16, kernel_size=3, stride=1, se_mid_ch=None, act="relu"),
            )
            self.enc1 = nn.Sequential(
                MBV3InvertedResidual(16, 64, 24, kernel_size=3, stride=2, se_mid_ch=None, act="relu"),
                MBV3InvertedResidual(24, 72, 24, kernel_size=3, stride=1, se_mid_ch=None, act="relu"),
            )
            self.enc2 = nn.Sequential(
                MBV3InvertedResidual(24, 72, 40, kernel_size=5, stride=2, se_mid_ch=24, act="relu"),
                MBV3InvertedResidual(40, 120, 40, kernel_size=5, stride=1, se_mid_ch=32, act="relu"),
                MBV3InvertedResidual(40, 120, 40, kernel_size=5, stride=1, se_mid_ch=32, act="relu"),
            )
            self.enc3 = nn.Sequential(
                MBV3InvertedResidual(40, 240, 80, kernel_size=3, stride=2, se_mid_ch=None, act="hardswish"),
                MBV3InvertedResidual(80, 200, 80, kernel_size=3, stride=1, se_mid_ch=None, act="hardswish"),
                MBV3InvertedResidual(80, 184, 80, kernel_size=3, stride=1, se_mid_ch=None, act="hardswish"),
                MBV3InvertedResidual(80, 184, 80, kernel_size=3, stride=1, se_mid_ch=None, act="hardswish"),
                MBV3InvertedResidual(80, 480, 112, kernel_size=3, stride=1, se_mid_ch=120, act="hardswish"),
                MBV3InvertedResidual(112, 672, 112, kernel_size=3, stride=1, se_mid_ch=168, act="hardswish"),
                MBV3InvertedResidual(
                    112, 672, 160, kernel_size=5, stride=1, dilation=2, se_mid_ch=168, act="hardswish"
                ),
            )

            self.lraspp: nn.Module = LRASPPContext(c3, d0)
            self.gru1 = DSConvGRU(d0, hidden_ch=r1_ch)

            self.dec1 = Dec1(d0, c2, d1)
            self.gru2 = DSConvGRU(d1, hidden_ch=r2_ch)
            self.dec2 = Dec2(d1, c1, d2)
            self.dec3 = Dec3Detail(d2, c0, d3)
            self.dec4: Dec4FullRes | None = Dec4FullRes(d3, 16)
            self.head = Head(16)

            if pretrained_backbone:
                self.load_imagenet_backbone()
        elif variant in ("v2", "v25"):
            d0, d1, d2, d3 = dec_channels
            self.register_buffer(
                "_imagenet_mean",
                torch.tensor([0.485, 0.456, 0.406], dtype=torch.float32).view(1, 3, 1, 1),
                persistent=False,
            )
            self.register_buffer(
                "_imagenet_std",
                torch.tensor([0.229, 0.224, 0.225], dtype=torch.float32).view(1, 3, 1, 1),
                persistent=False,
            )

            self.enc0 = ConvBNAct(
                3, c0, kernel_size=3, stride=2, act="hardswish", bn_eps=1e-3, bn_momentum=0.01
            )
            self.enc1 = nn.Sequential(
                MBV3InvertedResidual(c0, 16, c1, kernel_size=3, stride=2, se_mid_ch=8, act="relu"),
            )
            self.enc2 = nn.Sequential(
                MBV3InvertedResidual(c1, 72, c2, kernel_size=3, stride=2, se_mid_ch=None, act="relu"),
                MBV3InvertedResidual(c2, 88, c2, kernel_size=3, stride=1, se_mid_ch=None, act="relu"),
            )
            enc3_blocks: list[nn.Module] = [
                MBV3InvertedResidual(c2, 96, 40, kernel_size=5, stride=2, se_mid_ch=24, act="hardswish"),
                MBV3InvertedResidual(40, 240, 40, kernel_size=5, stride=1, se_mid_ch=64, act="hardswish"),
                MBV3InvertedResidual(40, 240, 40, kernel_size=5, stride=1, se_mid_ch=64, act="hardswish"),
                MBV3InvertedResidual(40, 120, 48, kernel_size=5, stride=1, se_mid_ch=32, act="hardswish"),
                MBV3InvertedResidual(48, 144, 48, kernel_size=5, stride=1, se_mid_ch=40, act="hardswish"),
            ]
            if variant == "v25":
                enc3_blocks.append(
                    MBV3InvertedResidual(
                        48, 288, 96, kernel_size=5, stride=1, dilation=2, se_mid_ch=72, act="hardswish"
                    )
                )
            self.enc3 = nn.Sequential(*enc3_blocks)

            self.lraspp: nn.Module = LRASPPContext(c3, d0) if variant == "v25" else LRASPP(c3, d0)
            self.gru1 = DSConvGRU(d0, hidden_ch=r1_ch)

            self.dec1 = Dec1(d0, c2, d1)
            self.gru2 = DSConvGRU(d1, hidden_ch=r2_ch)
            self.dec2 = Dec2(d1, c1, d2)
            self.dec3 = Dec3Detail(d2, c0, d2)
            self.dec4: Dec4FullRes | None = Dec4FullRes(d2, d3)
            self.head = Head(d3)

            if pretrained_backbone:
                self.load_imagenet_backbone()
        else:
            d0, d1, d2 = dec_channels

            # Encoder
            self.stem = RepConv3x3(3, c0, stride=2, act="hardswish")

            self.enc1 = nn.Sequential(
                UIBBlock(c0, c1, stride=2, expand=1.5, dw_k=3, se=False, act="hardswish"),
                ExtraDWBlock(c1, c1, stride=1, expand=1.5, k1=3, k2=5, se=True, act="hardswish"),
            )

            self.enc2 = nn.Sequential(
                UIBBlock(c1, c2, stride=2, expand=1.5, dw_k=3, se=False, act="hardswish"),
                ExtraDWBlock(c2, c2, stride=1, expand=1.5, k1=3, k2=5, se=True, act="hardswish"),
                StarDW5Block(c2, c2, expand=1.5, se=False, act="relu6"),
            )

            self.enc3 = nn.Sequential(
                UIBBlock(c2, c3, stride=2, expand=2.0, dw_k=3, se=False, act="hardswish"),
                StarDW5Block(c3, c3, expand=2.0, se=True, act="relu6"),
                StarDW5Block(c3, c3, expand=1.0, se=False, act="relu6"),
            )

            # Context & Bottleneck Recurrence (1/16)
            self.lraspp = LRASPP(c3, d0)
            self.gru1 = DSConvGRU(d0, hidden_ch=r1_ch)

            # Decoder & Split Recurrence (1/8 -> 1/4 -> 1/2)
            self.dec1 = Dec1(d0, c2, d1)
            self.gru2 = DSConvGRU(d1, hidden_ch=r2_ch)
            self.dec2 = Dec2(d1, c1, d2)
            self.dec3 = Dec3Detail(d2, c0, d2)
            self.dec4 = None
            self.head = Head(d2)

    def _normalize_v2(self, x: Tensor) -> Tensor:
        mean = self._imagenet_mean.to(device=x.device, dtype=x.dtype)
        std = self._imagenet_std.to(device=x.device, dtype=x.dtype)
        return (x.clamp_min(1e-6).sqrt() - mean) / std

    def _forward_encoder_v2(self, x_norm: Tensor) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        e0 = self.enc0(x_norm)
        e1 = self.enc1(e0)
        e2 = self.enc2(e1)
        e3 = self.enc3(e2)
        return e0, e1, e2, e3

    def _copy_v3_backbone_features(self, tv_features: nn.Sequential) -> None:
        assert isinstance(self.enc0, nn.Sequential)
        with torch.no_grad():
            _copy_conv_bn_act(self.enc0[0], tv_features[0])  # type: ignore[arg-type]
            _copy_mbv3_ir(self.enc0[1], tv_features[1])  # type: ignore[arg-type]
            _copy_mbv3_ir(self.enc1[0], tv_features[2])  # type: ignore[arg-type]
            _copy_mbv3_ir(self.enc1[1], tv_features[3])  # type: ignore[arg-type]
            _copy_mbv3_ir(self.enc2[0], tv_features[4])  # type: ignore[arg-type]
            _copy_mbv3_ir(self.enc2[1], tv_features[5])  # type: ignore[arg-type]
            _copy_mbv3_ir(self.enc2[2], tv_features[6])  # type: ignore[arg-type]
            _copy_mbv3_ir(self.enc3[0], tv_features[7])  # type: ignore[arg-type]
            _copy_mbv3_ir(self.enc3[1], tv_features[8])  # type: ignore[arg-type]
            _copy_mbv3_ir(self.enc3[2], tv_features[9])  # type: ignore[arg-type]
            _copy_mbv3_ir(self.enc3[3], tv_features[10])  # type: ignore[arg-type]
            _copy_mbv3_ir(self.enc3[4], tv_features[11])  # type: ignore[arg-type]
            _copy_mbv3_ir(self.enc3[5], tv_features[12])  # type: ignore[arg-type]
            _copy_mbv3_ir(self.enc3[6], tv_features[13])  # type: ignore[arg-type]

    def load_imagenet_backbone(self) -> None:
        if self.variant not in ("v2", "v25", "v3"):
            raise ValueError(
                f"load_imagenet_backbone() is only supported for variants ('v2', 'v25', 'v3'), got '{self.variant}'"
            )
        if self.is_fused:
            raise RuntimeError("load_imagenet_backbone() must be called before fuse()")

        if self.variant == "v3":
            from torchvision.models import MobileNet_V3_Large_Weights, mobilenet_v3_large

            tv_features = mobilenet_v3_large(weights=MobileNet_V3_Large_Weights.IMAGENET1K_V1).features
            self._copy_v3_backbone_features(tv_features)
            return

        from torchvision.models import MobileNet_V3_Small_Weights, mobilenet_v3_small

        tv_features = mobilenet_v3_small(weights=MobileNet_V3_Small_Weights.DEFAULT).features
        with torch.no_grad():
            _copy_conv_bn_act(self.enc0, tv_features[0])
            _copy_mbv3_ir(self.enc1[0], tv_features[1])  # type: ignore[arg-type]
            _copy_mbv3_ir(self.enc2[0], tv_features[2])  # type: ignore[arg-type]
            _copy_mbv3_ir(self.enc2[1], tv_features[3])  # type: ignore[arg-type]
            _copy_mbv3_ir(self.enc3[0], tv_features[4])  # type: ignore[arg-type]
            _copy_mbv3_ir(self.enc3[1], tv_features[5])  # type: ignore[arg-type]
            _copy_mbv3_ir(self.enc3[2], tv_features[6])  # type: ignore[arg-type]
            _copy_mbv3_ir(self.enc3[3], tv_features[7])  # type: ignore[arg-type]
            _copy_mbv3_ir(self.enc3[4], tv_features[8])  # type: ignore[arg-type]
            if self.variant == "v25":
                _copy_mbv3_ir(self.enc3[5], tv_features[9])  # type: ignore[arg-type]

    def _forward_with_taps(
        self,
        x: Tensor,
        r1: Tensor | None = None,
        r2: Tensor | None = None,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor, dict[str, Tensor]]:
        if self.variant in ("v2", "v25", "v3"):
            e0, e1, e2, e3 = self._forward_encoder_v2(self._normalize_v2(x))
            ctx = self.lraspp(e3)
            g1, next_r1 = self.gru1(ctx, r1)

            u1 = self.dec1(g1, e2)
            g2, next_r2 = self.gru2(u1, r2)
            u2 = self.dec2(g2, e1)
            u3 = self.dec3(u2, e0, x)
            assert self.dec4 is not None
            u4 = self.dec4(u3, x)

            alpha_logit, delta_f = self.head(u4)
            taps = {
                "enc0": e0,
                "enc1": e1,
                "enc2": e2,
                "enc3": e3,
                "lraspp": ctx,
                "dec1": u1,
                "dec2": u2,
                "dec3": u3,
                "dec4": u4,
            }
            return alpha_logit, delta_f, next_r1, next_r2, taps

        s0 = self.stem(x)
        e1 = self.enc1(s0)
        e2 = self.enc2(e1)
        e3 = self.enc3(e2)

        ctx = self.lraspp(e3)
        g1, next_r1 = self.gru1(ctx, r1)

        u1 = self.dec1(g1, e2)
        g2, next_r2 = self.gru2(u1, r2)
        u2 = self.dec2(g2, e1)
        u3 = self.dec3(u2, s0, x)

        alpha_logit, delta_f = self.head(u3)
        taps = {
            "stem": s0,
            "enc1": e1,
            "enc2": e2,
            "enc3": e3,
            "lraspp": ctx,
            "dec1": u1,
            "dec2": u2,
            "dec3": u3,
        }
        return alpha_logit, delta_f, next_r1, next_r2, taps

    def forward(
        self,
        x: Tensor,
        r1: Tensor | None = None,
        r2: Tensor | None = None,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        if x.ndim != 4 or x.shape[1] != 3:
            raise ValueError(f"Expected input (B, 3, H, W), got {tuple(x.shape)}")
        h, w = x.shape[-2], x.shape[-1]
        if h % 16 != 0 or w % 16 != 0:
            raise ValueError(f"Input height and width must be divisible by 16, got ({h}, {w})")
        alpha_logit, delta_f, next_r1, next_r2, _ = self._forward_with_taps(x, r1, r2)
        return alpha_logit, delta_f, next_r1, next_r2

    def fuse(self) -> MicroMatte:
        fused = copy.deepcopy(self).eval()
        for mod in fused.modules():
            if isinstance(mod, (RepConv3x3, ConvBNAct)):
                mod.fuse()
        fused.is_fused = True
        return fused


def profile_model(
    model: MicroMatte,
    height: int = 112,
    width: int = 192,
) -> dict[str, int | float]:
    fused = model if model.is_fused else model.fuse()
    fused = copy.deepcopy(fused).eval()
    device = next(fused.parameters()).device
    dtype = next(fused.parameters()).dtype

    macs = 0
    hooks: list[torch.utils.hooks.RemovableHandle] = []

    def _conv_hook(module: nn.Module, _inputs: tuple[Tensor, ...], output: Tensor) -> None:
        nonlocal macs
        assert isinstance(module, nn.Conv2d)
        _, out_c, out_h, out_w = output.shape
        kh, kw = module.kernel_size
        in_per_group = module.in_channels // module.groups
        macs += out_h * out_w * out_c * in_per_group * kh * kw

    for mod in fused.modules():
        if isinstance(mod, nn.Conv2d):
            hooks.append(mod.register_forward_hook(_conv_hook))

    try:
        x = torch.zeros(1, 3, height, width, device=device, dtype=dtype)
        with torch.no_grad():
            fused(x)
    finally:
        for hook in hooks:
            hook.remove()

    params = sum(p.numel() for p in fused.parameters())
    fp16_bytes = params * 2
    state_elements = (
        fused.r1_channels * (height // 16) * (width // 16)
        + fused.r2_channels * (height // 8) * (width // 8)
    )
    state_fp16_bytes = state_elements * 2

    return {
        "params": int(params),
        "macs": int(macs),
        "flops": int(macs * 2),
        "fp16_bytes": int(fp16_bytes),
        "state_fp16_bytes": int(state_fp16_bytes),
    }
