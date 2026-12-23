from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor


def _gaussian_kernel_5x5(dtype: torch.dtype, device: torch.device) -> Tensor:
    k = torch.tensor(
        [1.0, 4.0, 6.0, 4.0, 1.0],
        dtype=dtype,
        device=device,
    )
    k2d = torch.outer(k, k)
    k2d = k2d / k2d.sum()
    return k2d.view(1, 1, 5, 5)


def _gauss_blur(x: Tensor, kernel: Tensor) -> Tensor:
    ch = x.shape[1]
    weight = kernel.expand(ch, 1, 5, 5).to(dtype=x.dtype, device=x.device)
    padded = F.pad(x, (2, 2, 2, 2), mode="replicate")
    return F.conv2d(padded, weight, groups=ch)


def _laplacian_pyramid(x: Tensor, levels: int, kernel: Tensor) -> list[Tensor]:
    bands: list[Tensor] = []
    cur = x
    for _ in range(levels):
        blurred = _gauss_blur(cur, kernel)
        down = blurred[:, :, ::2, ::2]
        if down.shape[-2] == 0 or down.shape[-1] == 0:
            bands.append(cur - blurred)
            break
        up = F.interpolate(down, size=cur.shape[-2:], mode="bilinear", align_corners=False)
        up = _gauss_blur(up, kernel)
        bands.append(cur - up)
        cur = down
    return bands


def _sobel_grads(x: Tensor, kx: Tensor, ky: Tensor) -> tuple[Tensor, Tensor]:
    ch = x.shape[1]
    wx = kx.expand(ch, 1, 3, 3).to(dtype=x.dtype, device=x.device)
    wy = ky.expand(ch, 1, 3, 3).to(dtype=x.dtype, device=x.device)
    padded = F.pad(x, (1, 1, 1, 1), mode="replicate")
    gx = F.conv2d(padded, wx, groups=ch)
    gy = F.conv2d(padded, wy, groups=ch)
    return gx, gy


def _weighted_mean(values: Tensor, weight: Tensor | None, eps: float = 1e-6) -> Tensor:
    if weight is None:
        return values.mean()
    w = weight.to(dtype=values.dtype, device=values.device)
    if w.shape[-2:] != values.shape[-2:]:
        w = F.interpolate(w, size=values.shape[-2:], mode="bilinear", align_corners=False)
    denom = w.sum().clamp_min(eps)
    return (values * w).sum() / denom


class MattingLossSuite(nn.Module):
    def __init__(
        self,
        w_alpha: float = 1.0,
        w_dice: float = 0.5,
        w_bce: float = 0.5,
        w_laplacian: float = 1.0,
        w_grad: float = 0.5,
        w_comp: float = 1.0,
        w_temporal: float = 0.5,
        w_jitter: float = 0.25,
        w_fg: float = 0.5,
        w_kd: float = 0.5,
        laplacian_levels: int = 5,
        eps: float = 1e-6,
        static_rgb_threshold: float = 0.03,
        boundary_boost: float = 5.0,
        kd_boundary_boost: float = 4.0,
        fp_boost: float = 0.0,
    ) -> None:
        super().__init__()
        self.w_alpha = w_alpha
        self.w_dice = w_dice
        self.w_bce = w_bce
        self.w_laplacian = w_laplacian
        self.w_grad = w_grad
        self.w_comp = w_comp
        self.w_temporal = w_temporal
        self.w_jitter = w_jitter
        self.w_fg = w_fg
        self.w_kd = w_kd
        self.laplacian_levels = laplacian_levels
        self.eps = eps
        self.static_rgb_threshold = static_rgb_threshold
        self.boundary_boost = boundary_boost
        self.kd_boundary_boost = kd_boundary_boost
        self.fp_boost = fp_boost

        self.register_buffer(
            "_gauss5",
            _gaussian_kernel_5x5(torch.float32, torch.device("cpu")),
            persistent=False,
        )
        self.register_buffer(
            "_sobel_x",
            torch.tensor([[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]], dtype=torch.float32).view(1, 1, 3, 3) / 4.0,
            persistent=False,
        )
        self.register_buffer(
            "_sobel_y",
            torch.tensor([[-1.0, -2.0, -1.0], [0.0, 0.0, 0.0], [1.0, 2.0, 1.0]], dtype=torch.float32).view(1, 1, 3, 3) / 4.0,
            persistent=False,
        )

    def _charbonnier(self, diff: Tensor) -> Tensor:
        return torch.sqrt(diff * diff + self.eps * self.eps)

    def _laplacian_loss(self, pred: Tensor, gt: Tensor) -> Tensor:
        pred_pyr = _laplacian_pyramid(pred, self.laplacian_levels, self._gauss5)
        gt_pyr = _laplacian_pyramid(gt, self.laplacian_levels, self._gauss5)
        loss = pred.new_tensor(0.0)
        weight_sum = 0.0
        for level, (pb, gb) in enumerate(zip(pred_pyr, gt_pyr)):
            level_w = float(2 ** level)
            loss = loss + level_w * (pb - gb).abs().mean()
            weight_sum += level_w
        return loss / max(weight_sum, 1.0)

    def _sobel_loss(self, pred: Tensor, gt: Tensor, confidence: Tensor | None) -> Tensor:
        pgx, pgy = _sobel_grads(pred, self._sobel_x, self._sobel_y)
        ggx, ggy = _sobel_grads(gt, self._sobel_x, self._sobel_y)
        diff = (pgx - ggx).abs() + (pgy - ggy).abs()
        return _weighted_mean(diff, confidence, self.eps)

    def forward(
        self,
        pred_alpha: Tensor,
        gt_alpha: Tensor,
        pred_fg: Tensor | None = None,
        gt_fg: Tensor | None = None,
        bg: Tensor | None = None,
        composite: Tensor | None = None,
        teacher_alpha: Tensor | None = None,
        prev_pred_alpha: Tensor | None = None,
        prev_gt_alpha: Tensor | None = None,
        rgb_diff: Tensor | None = None,
        confidence: Tensor | None = None,
    ) -> dict[str, Tensor]:
        losses: dict[str, Tensor] = {}
        total = pred_alpha.new_tensor(0.0)

        gt_clamped = gt_alpha.clamp(0.0, 1.0)
        bg_mask = (gt_clamped < 0.02).to(dtype=pred_alpha.dtype)
        band = (
            (F.max_pool2d(gt_clamped, 9, 1, 4) - (-F.max_pool2d(-gt_clamped, 9, 1, 4))) > 0.05
        ).to(dtype=pred_alpha.dtype)
        alpha_w = 1.0 + self.boundary_boost * band
        if self.fp_boost > 0.0:
            alpha_w = alpha_w + self.fp_boost * bg_mask * pred_alpha.detach().clamp(0.0, 1.0)
        if confidence is not None:
            c = confidence.to(dtype=alpha_w.dtype, device=alpha_w.device)
            if c.shape[-2:] != alpha_w.shape[-2:]:
                c = F.interpolate(c, size=alpha_w.shape[-2:], mode="bilinear", align_corners=False)
            alpha_w = alpha_w * c
        alpha_loss = _weighted_mean(self._charbonnier(pred_alpha - gt_alpha), alpha_w, self.eps)
        losses["alpha"] = alpha_loss
        total = total + self.w_alpha * alpha_loss

        p_f32 = pred_alpha.float().clamp(0.0, 1.0)
        g_f32 = gt_clamped.float()
        if confidence is not None:
            c_f32 = confidence.to(dtype=torch.float32, device=p_f32.device)
            if c_f32.shape[-2:] != p_f32.shape[-2:]:
                c_f32 = F.interpolate(c_f32, size=p_f32.shape[-2:], mode="bilinear", align_corners=False)
            inter = (p_f32 * g_f32 * c_f32).sum(dim=(1, 2, 3))
            denom = ((p_f32 + g_f32) * c_f32).sum(dim=(1, 2, 3))
        else:
            inter = (p_f32 * g_f32).sum(dim=(1, 2, 3))
            denom = (p_f32 + g_f32).sum(dim=(1, 2, 3))
        dice_loss = (1.0 - (2.0 * inter + 1.0) / (denom + 1.0)).mean().to(dtype=pred_alpha.dtype)
        losses["dice"] = dice_loss
        total = total + self.w_dice * dice_loss

        with torch.autocast(device_type=pred_alpha.device.type, enabled=False):
            p_bce = pred_alpha.float().clamp(1e-4, 1.0 - 1e-4)
            g_bce = gt_clamped.float()
            bce_map = F.binary_cross_entropy(p_bce, g_bce, reduction="none")
            bce_w: Tensor | None = confidence
            if self.fp_boost > 0.0:
                fp_w = 1.0 + self.fp_boost * (g_bce < 0.02).float()
                if bce_w is not None:
                    c_w = bce_w.to(dtype=torch.float32, device=fp_w.device)
                    if c_w.shape[-2:] != fp_w.shape[-2:]:
                        c_w = F.interpolate(c_w, size=fp_w.shape[-2:], mode="bilinear", align_corners=False)
                    bce_w = fp_w * c_w
                else:
                    bce_w = fp_w
            bce_loss = _weighted_mean(bce_map, bce_w, self.eps).to(dtype=pred_alpha.dtype)
        losses["bce"] = bce_loss
        total = total + self.w_bce * bce_loss

        lap_loss = self._laplacian_loss(pred_alpha, gt_alpha)
        losses["laplacian"] = lap_loss
        total = total + self.w_laplacian * lap_loss

        grad_loss = self._sobel_loss(pred_alpha, gt_alpha, confidence)
        losses["grad"] = grad_loss
        total = total + self.w_grad * grad_loss

        if bg is not None and composite is not None and (pred_fg is not None or gt_fg is not None):
            fg_for_comp = pred_fg if pred_fg is not None else gt_fg
            assert fg_for_comp is not None
            pred_comp = pred_alpha * fg_for_comp + (1.0 - pred_alpha) * bg
            comp_loss = _weighted_mean(self._charbonnier(pred_comp - composite), confidence, self.eps)
            losses["comp"] = comp_loss
            total = total + self.w_comp * comp_loss

        if prev_pred_alpha is not None and prev_gt_alpha is not None:
            dt_diff = (pred_alpha - prev_pred_alpha) - (gt_alpha - prev_gt_alpha)
            temporal_loss = _weighted_mean(self._charbonnier(dt_diff), confidence, self.eps)
            losses["temporal"] = temporal_loss
            total = total + self.w_temporal * temporal_loss

        if prev_pred_alpha is not None and rgb_diff is not None:
            diff_mag = rgb_diff.mean(dim=1, keepdim=True) if rgb_diff.shape[1] > 1 else rgb_diff
            static_mask = (1.0 - diff_mag / max(self.static_rgb_threshold, self.eps)).clamp(0.0, 1.0)
            jitter_loss = _weighted_mean((pred_alpha - prev_pred_alpha).abs(), static_mask, self.eps)
            losses["jitter"] = jitter_loss
            total = total + self.w_jitter * jitter_loss

        if pred_fg is not None and gt_fg is not None:
            fg_mask = (gt_alpha > 0.01).to(dtype=pred_fg.dtype)
            fg_l1 = (pred_fg - gt_fg).abs().mean(dim=1, keepdim=True)
            fg_loss = _weighted_mean(fg_l1, fg_mask, self.eps)
            losses["fg"] = fg_loss
            total = total + self.w_fg * fg_loss

        if teacher_alpha is not None:
            t_clamped = teacher_alpha.clamp(0.0, 1.0)
            boundary_w = 1.0 + self.kd_boundary_boost * (4.0 * t_clamped * (1.0 - t_clamped))
            if confidence is not None:
                c = confidence.to(dtype=boundary_w.dtype, device=boundary_w.device)
                if c.shape[-2:] != boundary_w.shape[-2:]:
                    c = F.interpolate(c, size=boundary_w.shape[-2:], mode="bilinear", align_corners=False)
                boundary_w = boundary_w * c
            kd_loss = _weighted_mean(self._charbonnier(pred_alpha - t_clamped), boundary_w, self.eps)
            losses["kd"] = kd_loss
            total = total + self.w_kd * kd_loss

        losses["total"] = total
        return losses
