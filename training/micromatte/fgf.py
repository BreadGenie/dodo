from __future__ import annotations

from typing import Literal

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor


class FastGuidedFilter(nn.Module):
    """Differentiable Fast Guided Filter matching browser WGSL/WebGL2 shader math.

    Operates at subsampled resolution (``H // subsample``, ``W // subsample``) using
    separable 1D box filtering with replicate padding, then bilinearly upsamples the
    affine coefficients ``(mean_a, mean_b)`` back to the guide resolution.
    """

    def __init__(
        self,
        radius: int = 4,
        eps: float = 1e-4,
        subsample: int = 2,
        mode: Literal["luma", "rgb"] = "luma",
        gamma_guide: bool = True,
    ) -> None:
        super().__init__()
        if radius < 1:
            raise ValueError(f"radius must be >= 1, got {radius}")
        if subsample < 1:
            raise ValueError(f"subsample must be >= 1, got {subsample}")
        if mode not in ("luma", "rgb"):
            raise ValueError(f"mode must be 'luma' or 'rgb', got {mode!r}")

        self.radius = radius
        self.eps = eps
        self.subsample = subsample
        self.mode: Literal["luma", "rgb"] = mode
        self.gamma_guide = gamma_guide
        self.register_buffer(
            "_luma_weights",
            torch.tensor([0.2126, 0.7152, 0.0722], dtype=torch.float32).view(1, 3, 1, 1),
            persistent=False,
        )

    @property
    def effective_radius(self) -> int:
        return max(1, self.radius // self.subsample)

    def _box_filter(self, x: Tensor, r: int) -> Tensor:
        k = 2 * r + 1
        x_h = F.pad(x, (r, r, 0, 0), mode="replicate")
        x_h = F.avg_pool2d(x_h, kernel_size=(1, k), stride=1)
        x_v = F.pad(x_h, (0, 0, r, r), mode="replicate")
        return F.avg_pool2d(x_v, kernel_size=(k, 1), stride=1)

    def _to_luma(self, img: Tensor) -> Tensor:
        if img.shape[1] == 1:
            luma = img
        elif img.shape[1] == 3:
            w = self._luma_weights.to(device=img.device, dtype=img.dtype)
            luma = (img * w).sum(dim=1, keepdim=True)
        else:
            raise ValueError(f"Expected 1 or 3 guide channels, got {img.shape[1]}")
        if self.gamma_guide:
            return luma.clamp_min(1e-6).sqrt()
        return luma

    def _forward_luma(self, guide: Tensor, coarse_alpha: Tensor, r: int) -> Tensor:
        h, w = guide.shape[-2], guide.shape[-1]
        hs = max(1, h // self.subsample)
        ws = max(1, w // self.subsample)

        i_full = self._to_luma(guide)
        i_sub = F.interpolate(i_full, size=(hs, ws), mode="bilinear", align_corners=False)
        p_sub = F.interpolate(coarse_alpha, size=(hs, ws), mode="bilinear", align_corners=False)

        mean_i = self._box_filter(i_sub, r)
        mean_p = self._box_filter(p_sub, r)
        mean_ip = self._box_filter(i_sub * p_sub, r)
        cov_ip = mean_ip - mean_i * mean_p

        mean_ii = self._box_filter(i_sub * i_sub, r)
        var_i = (mean_ii - mean_i * mean_i).clamp_min(0.0)

        a = cov_ip / (var_i + self.eps)
        b = mean_p - a * mean_i

        mean_a = self._box_filter(a, r)
        mean_b = self._box_filter(b, r)

        mean_a_up = F.interpolate(mean_a, size=(h, w), mode="bilinear", align_corners=False)
        mean_b_up = F.interpolate(mean_b, size=(h, w), mode="bilinear", align_corners=False)
        return (mean_a_up * i_full + mean_b_up).clamp(0.0, 1.0)

    def _forward_rgb(self, guide: Tensor, coarse_alpha: Tensor, r: int) -> Tensor:
        if guide.shape[1] == 1:
            return self._forward_luma(guide, coarse_alpha, r)
        if guide.shape[1] != 3:
            raise ValueError(f"Expected 3 guide channels for rgb mode, got {guide.shape[1]}")

        if self.gamma_guide:
            guide = guide.clamp_min(1e-6).sqrt()

        h, w = guide.shape[-2], guide.shape[-1]
        hs = max(1, h // self.subsample)
        ws = max(1, w // self.subsample)

        i_sub = F.interpolate(guide, size=(hs, ws), mode="bilinear", align_corners=False)
        p_sub = F.interpolate(coarse_alpha, size=(hs, ws), mode="bilinear", align_corners=False)

        ir, ig, ib = i_sub[:, 0:1], i_sub[:, 1:2], i_sub[:, 2:3]

        mean_ir = self._box_filter(ir, r)
        mean_ig = self._box_filter(ig, r)
        mean_ib = self._box_filter(ib, r)
        mean_p = self._box_filter(p_sub, r)

        cov_irp = self._box_filter(ir * p_sub, r) - mean_ir * mean_p
        cov_igp = self._box_filter(ig * p_sub, r) - mean_ig * mean_p
        cov_ibp = self._box_filter(ib * p_sub, r) - mean_ib * mean_p

        var_rr = (self._box_filter(ir * ir, r) - mean_ir * mean_ir).clamp_min(0.0) + self.eps
        var_gg = (self._box_filter(ig * ig, r) - mean_ig * mean_ig).clamp_min(0.0) + self.eps
        var_bb = (self._box_filter(ib * ib, r) - mean_ib * mean_ib).clamp_min(0.0) + self.eps
        var_rg = self._box_filter(ir * ig, r) - mean_ir * mean_ig
        var_rb = self._box_filter(ir * ib, r) - mean_ir * mean_ib
        var_gb = self._box_filter(ig * ib, r) - mean_ig * mean_ib

        # Symmetric 3x3 cofactor / adjugate solve matching shader math.
        c_rr = var_gg * var_bb - var_gb * var_gb
        c_rg = var_rb * var_gb - var_rg * var_bb
        c_rb = var_rg * var_gb - var_rb * var_gg
        c_gg = var_rr * var_bb - var_rb * var_rb
        c_gb = var_rg * var_rb - var_rr * var_gb
        c_bb = var_rr * var_gg - var_rg * var_rg

        det = (var_rr * c_rr + var_rg * c_rg + var_rb * c_rb).clamp_min(1e-12)
        inv_det = 1.0 / det

        ar = (c_rr * cov_irp + c_rg * cov_igp + c_rb * cov_ibp) * inv_det
        ag = (c_rg * cov_irp + c_gg * cov_igp + c_gb * cov_ibp) * inv_det
        ab = (c_rb * cov_irp + c_gb * cov_igp + c_bb * cov_ibp) * inv_det

        a = torch.cat([ar, ag, ab], dim=1)
        b = mean_p - (ar * mean_ir + ag * mean_ig + ab * mean_ib)

        mean_a = self._box_filter(a, r)
        mean_b = self._box_filter(b, r)

        mean_a_up = F.interpolate(mean_a, size=(h, w), mode="bilinear", align_corners=False)
        mean_b_up = F.interpolate(mean_b, size=(h, w), mode="bilinear", align_corners=False)
        return ((mean_a_up * guide).sum(dim=1, keepdim=True) + mean_b_up).clamp(0.0, 1.0)

    def forward(self, guide: Tensor, coarse_alpha: Tensor) -> Tensor:
        if guide.ndim != 4 or coarse_alpha.ndim != 4:
            raise ValueError(
                f"Expected 4D tensors for guide and coarse_alpha, got {guide.ndim}D and {coarse_alpha.ndim}D"
            )
        if coarse_alpha.shape[1] != 1:
            raise ValueError(f"Expected coarse_alpha with 1 channel, got {coarse_alpha.shape[1]}")
        r = self.effective_radius
        if self.mode == "luma":
            return self._forward_luma(guide, coarse_alpha, r)
        return self._forward_rgb(guide, coarse_alpha, r)
