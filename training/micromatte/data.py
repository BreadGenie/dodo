from __future__ import annotations

import math
import random
from collections.abc import Sequence
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import Dataset

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff"}
VIDEO_EXTENSIONS = {".mp4", ".webm", ".mov", ".mkv", ".avi"}

ClipSample = dict[str, torch.Tensor]


def srgb_to_linear(x: torch.Tensor) -> torch.Tensor:
    x = x.clamp(0.0, 1.0)
    return torch.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055).pow(2.4))


def linear_to_srgb(x: torch.Tensor) -> torch.Tensor:
    x = x.clamp(0.0, 1.0)
    return torch.where(x <= 0.0031308, x * 12.92, 1.055 * x.clamp_min(1e-8).pow(1.0 / 2.4) - 0.055)


def _load_image_tensor(path: Path, is_grayscale: bool = False) -> torch.Tensor:
    mode = "L" if is_grayscale else "RGB"
    with Image.open(path) as img:
        arr = np.asarray(img.convert(mode), dtype=np.float32) / 255.0
    if is_grayscale:
        return torch.from_numpy(arr).unsqueeze(0)
    return torch.from_numpy(arr).permute(2, 0, 1).contiguous()


def _resize_chw(tensor: torch.Tensor, height: int, width: int, mode: str = "bilinear") -> torch.Tensor:
    if tensor.shape[-2] == height and tensor.shape[-1] == width:
        return tensor
    kwargs: dict[str, Any] = {"size": (height, width), "mode": mode}
    if mode in {"bilinear", "bicubic"}:
        kwargs["align_corners"] = False
    return F.interpolate(tensor.unsqueeze(0), **kwargs).squeeze(0)


def _read_video_frames(path: Path, max_frames: int | None = None) -> np.ndarray:
    """Read video frames as uint8 RGB array of shape (T, H, W, 3)."""
    try:
        import cv2  # type: ignore[import-not-found]

        cap = cv2.VideoCapture(str(path))
        if not cap.isOpened():
            raise RuntimeError(f"Failed to open video: {path}")
        frames: list[np.ndarray] = []
        try:
            while max_frames is None or len(frames) < max_frames:
                ok, frame = cap.read()
                if not ok:
                    break
                frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        finally:
            cap.release()
        if not frames:
            raise RuntimeError(f"Video contains no frames: {path}")
        return np.stack(frames, axis=0)
    except ImportError:
        pass

    try:
        import imageio.v3 as iio  # type: ignore[import-not-found]

        frames_list: list[np.ndarray] = []
        for idx, frame in enumerate(iio.imiter(str(path))):
            if max_frames is not None and idx >= max_frames:
                break
            frames_list.append(np.asarray(frame[..., :3], dtype=np.uint8))
        if not frames_list:
            raise RuntimeError(f"Video contains no frames: {path}")
        return np.stack(frames_list, axis=0)
    except ImportError as exc:
        raise ImportError(
            "Reading video files requires either opencv-python-headless or imageio[ffmpeg]."
        ) from exc


def _motion_blur_kernel(length: int, angle_rad: float, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    size = max(3, length | 1)
    coords = torch.linspace(-(size // 2), size // 2, size, device=device, dtype=dtype)
    yy, xx = torch.meshgrid(coords, coords, indexing="ij")
    cos_a = math.cos(angle_rad)
    sin_a = math.sin(angle_rad)
    along = xx * cos_a + yy * sin_a
    perp = -xx * sin_a + yy * cos_a
    kernel = torch.exp(-0.5 * (perp / 0.65).pow(2)) * (along.abs() <= (length / 2.0 + 0.5)).to(dtype)
    return kernel / kernel.sum().clamp_min(1e-6)


def _apply_chroma_420_and_jpeg(frame: torch.Tensor, quality: int, use_pil: bool) -> torch.Tensor:
    """Simulate 4:2:0 chroma subsampling and JPEG quantization on a (3, H, W) tensor."""
    if use_pil:
        srgb = linear_to_srgb(frame).clamp(0.0, 1.0)
        arr = (srgb.permute(1, 2, 0).detach().cpu().numpy() * 255.0).round().astype(np.uint8)
        buf = BytesIO()
        Image.fromarray(arr, mode="RGB").save(buf, format="JPEG", quality=quality, subsampling=2)
        buf.seek(0)
        with Image.open(buf) as decoded:
            out = np.asarray(decoded.convert("RGB"), dtype=np.float32) / 255.0
        return srgb_to_linear(torch.from_numpy(out).permute(2, 0, 1).to(frame.device, frame.dtype))

    _, h, w = frame.shape
    r, g, b = frame[0:1], frame[1:2], frame[2:3]
    y = 0.2126 * r + 0.7152 * g + 0.0722 * b
    cb = (b - y) / 1.8556
    cr = (r - y) / 1.5748
    low_h, low_w = max(1, h // 2), max(1, w // 2)
    cb_lr = F.interpolate(cb.unsqueeze(0), size=(low_h, low_w), mode="area")
    cr_lr = F.interpolate(cr.unsqueeze(0), size=(low_h, low_w), mode="area")
    cb = F.interpolate(cb_lr, size=(h, w), mode="bilinear", align_corners=False).squeeze(0)
    cr = F.interpolate(cr_lr, size=(h, w), mode="bilinear", align_corners=False).squeeze(0)
    levels = max(8.0, float(quality) * 1.6)
    y = torch.round(y * levels) / levels
    r_out = y + 1.5748 * cr
    b_out = y + 1.8556 * cb
    g_out = (y - 0.2126 * r_out - 0.0722 * b_out) / 0.7152
    return torch.cat([r_out, g_out, b_out], dim=0).clamp(0.0, 1.0)


@dataclass
class WebcamDegradation:
    """Clip-consistent webcam augmentations in linear RGB [0, 1]."""

    noise_prob: float = 0.65
    exposure_prob: float = 0.75
    motion_blur_prob: float = 0.35
    compression_prob: float = 0.55
    occluder_prob: float = 0.35
    low_light_prob: float = 0.0
    strength: float = 1.0
    use_pil_jpeg: bool = True

    def _rand(self, rng: torch.Generator | None, device: torch.device) -> float:
        return float(torch.rand((), generator=rng, device=device).item())

    def _uniform(self, low: float, high: float, rng: torch.Generator | None, device: torch.device) -> float:
        return low + (high - low) * self._rand(rng, device)

    def apply(
        self,
        frames: torch.Tensor,
        alphas: torch.Tensor | None = None,
        fgs: torch.Tensor | None = None,
        bgs: torch.Tensor | None = None,
        rng: torch.Generator | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None, torch.Tensor | None]:
        single = frames.ndim == 3
        if single:
            frames = frames.unsqueeze(0)
            alphas = alphas.unsqueeze(0) if alphas is not None else None
            fgs = fgs.unsqueeze(0) if fgs is not None else None
            bgs = bgs.unsqueeze(0) if bgs is not None else None

        device = frames.device
        dtype = frames.dtype
        t, _, h, w = frames.shape
        out_frames = frames.clone()
        out_alphas = alphas.clone() if alphas is not None else None
        out_fgs = fgs.clone() if fgs is not None else None
        out_bgs = bgs.clone() if bgs is not None else None
        s = max(0.0, self.strength)

        if self._rand(rng, device) < self.occluder_prob:
            out_frames, out_alphas, out_fgs, out_bgs = self._apply_occluders(
                out_frames, out_alphas, out_fgs, out_bgs, rng
            )

        is_low_light = self.low_light_prob > 0.0 and self._rand(rng, device) < self.low_light_prob
        if is_low_light:
            low_gain = self._uniform(0.03, 0.22, rng, device)
            low_wb = torch.tensor(
                [
                    self._uniform(1.05, 1.30, rng, device),
                    self._uniform(0.92, 1.05, rng, device),
                    self._uniform(0.65, 0.90, rng, device),
                ],
                device=device,
                dtype=dtype,
            ).view(1, 3, 1, 1)
            scale = low_gain * low_wb
            out_frames = (out_frames * scale).clamp(0.0, 1.0)
            if out_fgs is not None:
                out_fgs = (out_fgs * scale).clamp(0.0, 1.0)
            if out_bgs is not None:
                out_bgs = (out_bgs * scale).clamp(0.0, 1.0)
        elif self._rand(rng, device) < self.exposure_prob:
            exposure = self._uniform(1.0 - 0.38 * s, 1.0 + 0.35 * s, rng, device)
            wb = torch.tensor(
                [
                    self._uniform(1.0 - 0.14 * s, 1.0 + 0.14 * s, rng, device),
                    self._uniform(1.0 - 0.06 * s, 1.0 + 0.06 * s, rng, device),
                    self._uniform(1.0 - 0.16 * s, 1.0 + 0.16 * s, rng, device),
                ],
                device=device,
                dtype=dtype,
            ).view(1, 3, 1, 1)
            gamma = self._uniform(max(0.65, 1.0 - 0.25 * s), 1.0 + 0.28 * s, rng, device)
            out_frames = (out_frames * exposure * wb).clamp(0.0, 1.0).clamp_min(1e-7).pow(gamma)
            if out_fgs is not None:
                out_fgs = (out_fgs * exposure * wb).clamp(0.0, 1.0).clamp_min(1e-7).pow(gamma)
            if out_bgs is not None:
                out_bgs = (out_bgs * exposure * wb).clamp(0.0, 1.0).clamp_min(1e-7).pow(gamma)

        if self._rand(rng, device) < self.motion_blur_prob:
            length = max(3, int(round(self._uniform(3.0, 3.0 + 4.0 * s, rng, device))))
            angle = self._uniform(0.0, math.pi, rng, device)
            kernel = _motion_blur_kernel(length, angle, device, dtype)
            pad = kernel.shape[-1] // 2
            weight = kernel.view(1, 1, kernel.shape[0], kernel.shape[1]).expand(3, 1, -1, -1)
            padded = F.pad(out_frames, (pad, pad, pad, pad), mode="reflect")
            out_frames = F.conv2d(padded, weight, groups=3).clamp(0.0, 1.0)

        if is_low_light or self._rand(rng, device) < self.noise_prob:
            shot_var = self._uniform(1e-4 * s, 3.5e-3 * s, rng, device)
            read_std = self._uniform(2e-3 * s, 2.2e-2 * s, rng, device)
            if is_low_light:
                iso_mult = self._uniform(2.0, 3.5, rng, device)
                ch_read_std = torch.tensor(
                    [
                        read_std * iso_mult * self._uniform(0.85, 1.15, rng, device),
                        read_std * iso_mult * self._uniform(0.85, 1.15, rng, device),
                        read_std * iso_mult * self._uniform(0.85, 1.15, rng, device),
                    ],
                    device=device,
                    dtype=dtype,
                ).view(1, 3, 1, 1)
                noise_std = torch.sqrt(
                    out_frames.clamp_min(0.0) * (shot_var * iso_mult) + ch_read_std * ch_read_std
                )
            else:
                noise_std = torch.sqrt(out_frames.clamp_min(0.0) * shot_var + read_std * read_std)
            noise = torch.randn(out_frames.shape, generator=rng, device=device, dtype=dtype) * noise_std
            out_frames = (out_frames + noise).clamp(0.0, 1.0)
            if t > 1:
                ae_shimmer = 1.0 + (torch.rand((t, 1, 1, 1), generator=rng, device=device, dtype=dtype) * 2.0 - 1.0) * (0.025 * s)
                out_frames = (out_frames * ae_shimmer).clamp(0.0, 1.0)

        if self._rand(rng, device) < self.compression_prob:
            quality = int(round(self._uniform(max(22.0, 72.0 - 45.0 * s), 85.0, rng, device)))
            out_frames = torch.stack(
                [_apply_chroma_420_and_jpeg(out_frames[i], quality, self.use_pil_jpeg) for i in range(t)],
                dim=0,
            )

        out_frames = out_frames.clamp(0.0, 1.0)
        if single:
            return (
                out_frames.squeeze(0),
                out_alphas.squeeze(0) if out_alphas is not None else None,
                out_fgs.squeeze(0) if out_fgs is not None else None,
                out_bgs.squeeze(0) if out_bgs is not None else None,
            )
        return out_frames, out_alphas, out_fgs, out_bgs

    def _apply_occluders(
        self,
        frames: torch.Tensor,
        alphas: torch.Tensor | None,
        fgs: torch.Tensor | None,
        bgs: torch.Tensor | None,
        rng: torch.Generator | None,
    ) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None, torch.Tensor | None]:
        device = frames.device
        dtype = frames.dtype
        t, _, h, w = frames.shape
        yy = torch.linspace(0.0, 1.0, h, device=device, dtype=dtype).view(h, 1)
        xx = torch.linspace(0.0, 1.0, w, device=device, dtype=dtype).view(1, w)

        if self._rand(rng, device) < 0.65:
            cx = self._uniform(0.35, 0.65, rng, device)
            cy = self._uniform(0.28, 0.56, rng, device)
            rx = self._uniform(0.11, 0.20, rng, device)
            ry = self._uniform(0.14, 0.24, rng, device)
            chair_mask = (((xx - cx) / rx).pow(2) + ((yy - cy) / ry).pow(2) <= 1.0).to(dtype)
            chair_color = torch.tensor(
                [
                    self._uniform(0.02, 0.14, rng, device),
                    self._uniform(0.02, 0.14, rng, device),
                    self._uniform(0.03, 0.16, rng, device),
                ],
                device=device,
                dtype=dtype,
            ).view(1, 3, 1, 1)
            cm = chair_mask.view(1, 1, h, w)
            if alphas is not None and fgs is not None and bgs is not None:
                bgs = bgs * (1.0 - cm) + chair_color * cm
                frames = alphas * fgs + (1.0 - alphas) * bgs
            else:
                frames = frames * (1.0 - 0.5 * cm) + chair_color * (0.5 * cm)

        if self._rand(rng, device) < 0.6:
            from_left = self._rand(rng, device) < 0.5
            x0 = -0.05 if from_left else 1.05
            y0 = self._uniform(0.45, 0.92, rng, device)
            x1 = self._uniform(0.28, 0.48, rng, device) if from_left else self._uniform(0.52, 0.72, rng, device)
            y1 = self._uniform(0.58, 0.88, rng, device)
            radius = self._uniform(0.012, 0.028, rng, device)
            dx, dy = x1 - x0, y1 - y0
            denom = dx * dx + dy * dy + 1e-6
            arm_color = torch.tensor([0.025, 0.026, 0.032], device=device, dtype=dtype).view(1, 3, 1, 1)
            for i in range(t):
                jitter = math.sin(i * 0.25) * 0.008
                px = xx - x0
                py = yy - (y0 + jitter)
                proj = ((px * dx + py * dy) / denom).clamp(0.0, 1.0)
                dist = torch.sqrt((px - proj * dx).pow(2) + (py - proj * dy).pow(2))
                arm_mask = ((radius + 0.008 - dist) / 0.016).clamp(0.0, 1.0).view(1, h, w)
                frames[i] = frames[i] * (1.0 - arm_mask) + arm_color.squeeze(0) * arm_mask
                if alphas is not None and fgs is not None:
                    alphas[i] = torch.maximum(alphas[i], arm_mask)
                    fgs[i] = fgs[i] * (1.0 - arm_mask) + arm_color.squeeze(0) * arm_mask

        return frames, alphas, fgs, bgs

    def __call__(self, frames: torch.Tensor, rng: torch.Generator | None = None) -> torch.Tensor:
        out_frames, _, _, _ = self.apply(frames, rng=rng)
        return out_frames


class SyntheticMattingDataset(Dataset[ClipSample]):
    """Procedural animated portrait + hair-strand + chair + hand video clip dataset."""

    def __init__(
        self,
        num_samples: int = 64,
        clip_length: int = 8,
        height: int = 256,
        width: int = 448,
        degradation: WebcamDegradation | None = None,
        seed: int = 0,
        include_occluders: bool = True,
    ) -> None:
        self.num_samples = num_samples
        self.clip_length = clip_length
        self.height = height
        self.width = width
        self.degradation = degradation
        self.seed = seed
        self.include_occluders = include_occluders

    def __len__(self) -> int:
        return self.num_samples

    def _u(self, rng: torch.Generator, low: float, high: float) -> float:
        return low + (high - low) * float(torch.rand((), generator=rng).item())

    def __getitem__(self, idx: int) -> ClipSample:
        rng = torch.Generator()
        rng.manual_seed(self.seed + idx * 1009 + 17)

        t = self.clip_length
        h, w = self.height, self.width
        yy = torch.linspace(0.0, 1.0, h).view(h, 1).expand(h, w)
        xx = torch.linspace(0.0, 1.0, w).view(1, w).expand(h, w)

        wall_top = torch.tensor([self._u(rng, 0.14, 0.55), self._u(rng, 0.14, 0.52), self._u(rng, 0.18, 0.58)])
        wall_bot = wall_top * self._u(rng, 0.45, 0.85)
        win_x = self._u(rng, 0.08, 0.82)
        win_w = self._u(rng, 0.10, 0.22)
        win_y = self._u(rng, 0.08, 0.35)
        win_h = self._u(rng, 0.25, 0.45)
        win_color = torch.tensor([self._u(rng, 0.55, 0.92), self._u(rng, 0.58, 0.92), self._u(rng, 0.65, 0.98)])
        shelf_y = self._u(rng, 0.28, 0.58)
        shelf_color = wall_bot * 0.55

        skin_tone = torch.tensor([self._u(rng, 0.20, 0.72), self._u(rng, 0.12, 0.52), self._u(rng, 0.07, 0.40)])
        hair_color = torch.tensor([self._u(rng, 0.02, 0.32), self._u(rng, 0.015, 0.24), self._u(rng, 0.01, 0.18)])
        shirt_color = torch.tensor([self._u(rng, 0.04, 0.65), self._u(rng, 0.05, 0.65), self._u(rng, 0.06, 0.70)])
        chair_color = torch.tensor([self._u(rng, 0.03, 0.16), self._u(rng, 0.03, 0.15), self._u(rng, 0.04, 0.18)])

        base_cx = self._u(rng, 0.40, 0.60)
        base_cy = self._u(rng, 0.34, 0.46)
        head_rx = self._u(rng, 0.09, 0.13)
        head_ry = self._u(rng, 0.16, 0.22)
        sway_amp_x = self._u(rng, 0.015, 0.055)
        sway_amp_y = self._u(rng, 0.005, 0.02)
        pan_vx = self._u(rng, -0.012, 0.012)
        phase0 = self._u(rng, 0.0, math.tau)
        freq = self._u(rng, 0.35, 0.85)
        hand_enabled = self.include_occluders and (self._u(rng, 0.0, 1.0) < 0.75)
        hand_side = -1.0 if self._u(rng, 0.0, 1.0) < 0.5 else 1.0
        chair_enabled = self.include_occluders and (self._u(rng, 0.0, 1.0) < 0.85)

        num_strands = 18
        strand_angles = torch.linspace(-2.5, -0.65, num_strands) + (torch.rand(num_strands, generator=rng) - 0.5) * 0.2
        strand_lengths = 0.04 + torch.rand(num_strands, generator=rng) * 0.09
        strand_widths = 0.003 + torch.rand(num_strands, generator=rng) * 0.006
        strand_curls = (torch.rand(num_strands, generator=rng) - 0.5) * 0.05

        frames_list: list[torch.Tensor] = []
        alphas_list: list[torch.Tensor] = []
        fgs_list: list[torch.Tensor] = []
        bgs_list: list[torch.Tensor] = []

        edge_px = max(0.005, 1.6 / min(h, w))

        for fi in range(t):
            tau = fi / max(1, t - 1) if t > 1 else 0.0
            theta = phase0 + fi * freq
            cx = base_cx + sway_amp_x * math.sin(theta)
            cy = base_cy + sway_amp_y * math.cos(theta * 1.3)
            bg_x = xx + pan_vx * tau

            bg = wall_top.view(3, 1, 1) * (1.0 - yy.unsqueeze(0)) + wall_bot.view(3, 1, 1) * yy.unsqueeze(0)
            stripes = 0.015 * torch.sin(bg_x * 42.0).unsqueeze(0)
            bg = (bg + stripes).clamp(0.0, 1.0)

            win_mask = (
                ((bg_x >= win_x) & (bg_x <= win_x + win_w) & (yy >= win_y) & (yy <= win_y + win_h)).to(torch.float32)
            )
            win_blur = F.avg_pool2d(win_mask.view(1, 1, h, w), kernel_size=5, stride=1, padding=2).squeeze(0)
            bg = bg * (1.0 - 0.85 * win_blur) + win_color.view(3, 1, 1) * (0.85 * win_blur)

            shelf_mask = ((yy - shelf_y).abs() < 0.02).to(torch.float32).unsqueeze(0)
            bg = bg * (1.0 - shelf_mask) + shelf_color.view(3, 1, 1) * shelf_mask

            if chair_enabled:
                chair_dist = torch.sqrt(((xx - base_cx) / (head_rx * 1.55)).pow(2) + ((yy - (base_cy + 0.07)) / (head_ry * 1.35)).pow(2))
                chair_a = ((1.0 - chair_dist) / (edge_px * 3.0)).clamp(0.0, 1.0).unsqueeze(0)
                bg = bg * (1.0 - chair_a) + chair_color.view(3, 1, 1) * chair_a

            torso_dist = torch.sqrt(
                ((xx - cx) / (head_rx * 2.35)).pow(2) + ((yy - (cy + head_ry * 2.15)) / (head_ry * 1.65)).pow(2)
            )
            torso_a = ((1.0 - torso_dist) / (edge_px * 4.0)).clamp(0.0, 1.0)

            neck_dist = torch.sqrt(
                ((xx - cx) / (head_rx * 0.42)).pow(2) + ((yy - (cy + head_ry * 0.95)) / (head_ry * 0.55)).pow(2)
            )
            neck_a = ((1.0 - neck_dist) / (edge_px * 3.5)).clamp(0.0, 1.0)

            head_dist = torch.sqrt(((xx - cx) / head_rx).pow(2) + ((yy - cy) / head_ry).pow(2))
            head_a = ((1.0 - head_dist) / (edge_px * 4.5)).clamp(0.0, 1.0)

            hair_cap_dist = torch.sqrt(
                ((xx - cx) / (head_rx * 1.14)).pow(2) + ((yy - (cy - head_ry * 0.14)) / (head_ry * 1.08)).pow(2)
            )
            hair_cap_a = ((1.0 - hair_cap_dist) / (edge_px * 7.5)).clamp(0.0, 1.0)
            hair_cap_a = hair_cap_a * (yy < cy + head_ry * 0.45).to(torch.float32)

            strand_a = torch.zeros_like(head_a)
            sway_strand = 0.012 * math.sin(theta * 1.7 + 0.5)
            for s_idx in range(num_strands):
                ang = float(strand_angles[s_idx].item())
                slen = float(strand_lengths[s_idx].item())
                sw = float(strand_widths[s_idx].item())
                curl = float(strand_curls[s_idx].item())
                ax = cx + head_rx * 0.96 * math.cos(ang)
                ay = cy - head_ry * 0.08 + head_ry * 0.92 * math.sin(ang)
                dx = math.cos(ang) * slen + sway_strand
                dy = math.sin(ang) * slen + 0.025 * slen
                px = xx - ax
                py = yy - ay
                u_proj = ((px * dx + py * dy) / (dx * dx + dy * dy + 1e-6)).clamp(0.0, 1.0)
                curve_x = ax + u_proj * dx + curl * torch.sin(u_proj * math.pi)
                curve_y = ay + u_proj * dy
                dist = torch.sqrt((xx - curve_x).pow(2) + (yy - curve_y).pow(2))
                taper = (1.0 - u_proj) * 0.85 + 0.15
                s_alpha = torch.exp(-0.5 * (dist / (sw * taper + 1e-4)).pow(2)) * (1.0 - u_proj.pow(1.6))
                strand_a = torch.maximum(strand_a, s_alpha * 0.88)

            shading = (1.0 - 0.35 * ((xx - cx) / max(head_rx, 1e-4)).clamp(-1.5, 1.5)).clamp(0.55, 1.25).unsqueeze(0)
            fg = torch.zeros(3, h, w)
            fg = fg * (1.0 - torso_a.unsqueeze(0)) + shirt_color.view(3, 1, 1) * shading * torso_a.unsqueeze(0)
            fg = fg * (1.0 - neck_a.unsqueeze(0)) + (skin_tone * 0.85).view(3, 1, 1) * shading * neck_a.unsqueeze(0)

            hair_mask = torch.maximum(hair_cap_a, strand_a)
            fg = fg * (1.0 - hair_mask.unsqueeze(0)) + hair_color.view(3, 1, 1) * hair_mask.unsqueeze(0)

            face_a = ((1.0 - head_dist) / (edge_px * 3.0)).clamp(0.0, 1.0)
            face_rgb = skin_tone.view(3, 1, 1) * shading
            left_eye = ((xx - (cx - head_rx * 0.34)).pow(2) / (head_rx * 0.12) ** 2 + (yy - (cy - head_ry * 0.12)).pow(2) / (head_ry * 0.06) ** 2 <= 1.0)
            right_eye = ((xx - (cx + head_rx * 0.34)).pow(2) / (head_rx * 0.12) ** 2 + (yy - (cy - head_ry * 0.12)).pow(2) / (head_ry * 0.06) ** 2 <= 1.0)
            mouth = ((xx - cx).pow(2) / (head_rx * 0.28) ** 2 + (yy - (cy + head_ry * 0.36)).pow(2) / (head_ry * 0.05) ** 2 <= 1.0)
            features = (left_eye | right_eye | mouth).to(torch.float32).unsqueeze(0)
            face_rgb = face_rgb * (1.0 - 0.65 * features)

            alpha = torch.maximum(torso_a, torch.maximum(neck_a, torch.maximum(head_a, hair_mask)))
            fg = fg * (1.0 - face_a.unsqueeze(0)) + face_rgb * face_a.unsqueeze(0)

            if hand_enabled:
                hx = cx + hand_side * (head_rx * (2.2 - 1.4 * math.sin(tau * math.pi)))
                hy = cy + head_ry * (1.1 - 0.7 * math.sin(tau * math.pi))
                hand_dist = torch.sqrt(((xx - hx) / (head_rx * 0.42)).pow(2) + ((yy - hy) / (head_ry * 0.34)).pow(2))
                hand_a = ((1.0 - hand_dist) / (edge_px * 3.5)).clamp(0.0, 1.0)
                fg = fg * (1.0 - hand_a.unsqueeze(0)) + skin_tone.view(3, 1, 1) * shading * hand_a.unsqueeze(0)
                alpha = torch.maximum(alpha, hand_a)

            alpha_3 = alpha.clamp(0.0, 1.0).unsqueeze(0)
            fg = fg.clamp(0.0, 1.0)
            bg = bg.clamp(0.0, 1.0)
            frame = (alpha_3 * fg + (1.0 - alpha_3) * bg).clamp(0.0, 1.0)

            frames_list.append(frame)
            alphas_list.append(alpha_3)
            fgs_list.append(fg)
            bgs_list.append(bg)

        frames = torch.stack(frames_list, dim=0)
        alphas = torch.stack(alphas_list, dim=0)
        fgs = torch.stack(fgs_list, dim=0)
        bgs = torch.stack(bgs_list, dim=0)
        confidences = torch.ones_like(alphas)

        if self.degradation is not None:
            frames, alphas_d, fgs_d, bgs_d = self.degradation.apply(frames, alphas, fgs, bgs, rng=rng)
            assert alphas_d is not None and fgs_d is not None and bgs_d is not None
            alphas, fgs, bgs = alphas_d, fgs_d, bgs_d

        return {
            "frames": frames,
            "alphas": alphas,
            "fgs": fgs,
            "bgs": bgs,
            "confidences": confidences,
        }


def _collect_image_files(root: Path) -> list[Path]:
    if not root.exists():
        return []
    return sorted(p for p in root.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS)


def _pair_image_folders(fg_dir: Path, alpha_dir: Path) -> list[tuple[Path, Path]]:
    alpha_by_stem = {p.stem: p for p in _collect_image_files(alpha_dir)}
    pairs: list[tuple[Path, Path]] = []
    for fg_path in _collect_image_files(fg_dir):
        alpha_path = alpha_by_stem.get(fg_path.stem)
        if alpha_path is not None:
            pairs.append((fg_path, alpha_path))
    return pairs


def _discover_foreground_entries(fg_roots: Sequence[str | Path]) -> list[dict[str, Any]]:
    entries: list[dict[str, Any]] = []
    fg_names = ("fgr", "fg", "foreground", "image", "images", "original", "original_image")
    alpha_names = ("pha", "alpha", "alphas", "mask", "masks", "matte", "mattes")

    for root_raw in fg_roots:
        root = Path(root_raw)
        if not root.exists():
            continue
        subdirs = {d.name.lower(): d for d in root.iterdir() if d.is_dir()}
        fg_dir = next((subdirs[n] for n in fg_names if n in subdirs), None)
        alpha_dir = next((subdirs[n] for n in alpha_names if n in subdirs), None)
        if fg_dir is None or alpha_dir is None:
            continue

        nested_clips = [d for d in sorted(fg_dir.iterdir()) if d.is_dir()]
        if nested_clips:
            for clip_fg_dir in nested_clips:
                clip_alpha_dir = alpha_dir / clip_fg_dir.name
                if not clip_alpha_dir.is_dir():
                    continue
                pairs = _pair_image_folders(clip_fg_dir, clip_alpha_dir)
                if pairs:
                    entries.append({"kind": "video_frames", "pairs": pairs})
        else:
            for fg_path, alpha_path in _pair_image_folders(fg_dir, alpha_dir):
                entries.append({"kind": "image", "fg": fg_path, "alpha": alpha_path})
    return entries


def _discover_backgrounds(bg_roots: Sequence[str | Path]) -> list[dict[str, Any]]:
    entries: list[dict[str, Any]] = []
    for root_raw in bg_roots:
        root = Path(root_raw)
        if not root.exists():
            continue
        for p in sorted(root.rglob("*")):
            if not p.is_file():
                continue
            ext = p.suffix.lower()
            if ext in IMAGE_EXTENSIONS:
                entries.append({"kind": "image", "path": p})
            elif ext in VIDEO_EXTENSIONS:
                entries.append({"kind": "video", "path": p})
    return entries


def _warp_pan_zoom(
    tensor: torch.Tensor,
    dx: float,
    dy: float,
    zoom: float,
) -> torch.Tensor:
    c, h, w = tensor.shape
    scale = 1.0 / max(zoom, 1e-4)
    theta = torch.tensor([[scale, 0.0, dx], [0.0, scale, dy]], dtype=tensor.dtype, device=tensor.device).unsqueeze(0)
    grid = F.affine_grid(theta, size=(1, c, h, w), align_corners=False)
    return F.grid_sample(tensor.unsqueeze(0), grid, mode="bilinear", padding_mode="border", align_corners=False).squeeze(0)


class CompositeMattingDataset(Dataset[ClipSample]):
    """Composite real matting foregrounds (video or static portraits) onto indoor backgrounds."""

    def __init__(
        self,
        fg_roots: Sequence[str | Path],
        bg_roots: Sequence[str | Path],
        clip_length: int = 8,
        height: int = 256,
        width: int = 448,
        degradation: WebcamDegradation | None = None,
        samples_per_epoch: int | None = None,
        seed: int = 0,
        max_pan: float = 0.06,
        max_zoom: float = 0.08,
        is_srgb: bool = True,
        negative_prob: float = 0.0,
        static_clip_prob: float = 0.0,
    ) -> None:
        self.fg_entries = _discover_foreground_entries(fg_roots)
        self.bg_entries = _discover_backgrounds(bg_roots)
        if not self.fg_entries:
            raise FileNotFoundError(f"No foreground/alpha matting datasets found under: {list(fg_roots)}")
        if not self.bg_entries:
            raise FileNotFoundError(f"No background images or videos found under: {list(bg_roots)}")

        self.clip_length = clip_length
        self.height = height
        self.width = width
        self.degradation = degradation
        self.samples_per_epoch = samples_per_epoch
        self.seed = seed
        self.max_pan = max_pan
        self.max_zoom = max_zoom
        self.is_srgb = is_srgb
        self.negative_prob = max(0.0, min(1.0, float(negative_prob)))
        self.static_clip_prob = max(0.0, min(1.0, float(static_clip_prob)))
        self._call_count = 0

    def __len__(self) -> int:
        return self.samples_per_epoch if self.samples_per_epoch is not None else len(self.fg_entries)

    def _load_fg_clip(
        self, entry: dict[str, Any], py_rng: random.Random, static_camera: bool = False
    ) -> tuple[torch.Tensor, torch.Tensor]:
        t, h, w = self.clip_length, self.height, self.width
        if entry["kind"] == "video_frames":
            pairs: list[tuple[Path, Path]] = entry["pairs"]
            stride = 1 if len(pairs) < t * 2 else py_rng.choice([1, 2])
            span = (t - 1) * stride + 1
            if len(pairs) >= span:
                start = py_rng.randint(0, len(pairs) - span)
                selected = [pairs[start + i * stride] for i in range(t)]
            else:
                selected = [pairs[min(i, len(pairs) - 1)] for i in range(t)]
            if py_rng.random() < 0.3:
                selected = list(reversed(selected))
            flip = py_rng.random() < 0.5
            fgs, alphas = [], []
            for fg_path, alpha_path in selected:
                fg = _resize_chw(_load_image_tensor(fg_path), h, w)
                alpha = _resize_chw(_load_image_tensor(alpha_path, is_grayscale=True), h, w)
                if flip:
                    fg = torch.flip(fg, dims=[-1])
                    alpha = torch.flip(alpha, dims=[-1])
                fgs.append(fg)
                alphas.append(alpha)
            return torch.stack(fgs, dim=0), torch.stack(alphas, dim=0)

        fg0 = _resize_chw(_load_image_tensor(entry["fg"]), h, w)
        alpha0 = _resize_chw(_load_image_tensor(entry["alpha"], is_grayscale=True), h, w)
        if py_rng.random() < 0.5:
            fg0 = torch.flip(fg0, dims=[-1])
            alpha0 = torch.flip(alpha0, dims=[-1])
        if t == 1:
            return fg0.unsqueeze(0), alpha0.unsqueeze(0)

        if static_camera:
            pan = self.max_pan * 0.2
            dx0 = py_rng.uniform(-pan, pan)
            dy0 = py_rng.uniform(-pan, pan)
            dx1 = dx0 + py_rng.uniform(-pan * 0.5, pan * 0.5)
            dy1 = dy0 + py_rng.uniform(-pan * 0.5, pan * 0.5)
            z0 = z1 = 1.02
        else:
            dx0 = py_rng.uniform(-self.max_pan, self.max_pan)
            dy0 = py_rng.uniform(-self.max_pan, self.max_pan)
            dx1 = py_rng.uniform(-self.max_pan, self.max_pan)
            dy1 = py_rng.uniform(-self.max_pan, self.max_pan)
            z0 = py_rng.uniform(1.0, 1.0 + self.max_zoom)
            z1 = py_rng.uniform(1.0, 1.0 + self.max_zoom)
        fgs, alphas = [], []
        for i in range(t):
            u = i / max(1, t - 1)
            dx = dx0 + (dx1 - dx0) * u
            dy = dy0 + (dy1 - dy0) * u
            z = z0 + (z1 - z0) * u
            fgs.append(_warp_pan_zoom(fg0, dx, dy, z))
            alphas.append(_warp_pan_zoom(alpha0, dx, dy, z))
        return torch.stack(fgs, dim=0), torch.stack(alphas, dim=0)

    def _load_bg_clip(
        self, entry: dict[str, Any], py_rng: random.Random, static_camera: bool = False
    ) -> torch.Tensor:
        t, h, w = self.clip_length, self.height, self.width
        if entry["kind"] == "video":
            vid = _read_video_frames(entry["path"], max_frames=max(t * 2, 16))
            n = vid.shape[0]
            start = py_rng.randint(0, max(0, n - t))
            flip = py_rng.random() < 0.5
            bgs = []
            for i in range(t):
                arr = vid[min(start + i, n - 1)].astype(np.float32) / 255.0
                bg = _resize_chw(torch.from_numpy(arr).permute(2, 0, 1).contiguous(), h, w)
                if flip:
                    bg = torch.flip(bg, dims=[-1])
                bgs.append(bg)
            return torch.stack(bgs, dim=0)

        bg0 = _resize_chw(_load_image_tensor(entry["path"]), h, w)
        if py_rng.random() < 0.5:
            bg0 = torch.flip(bg0, dims=[-1])
        if t == 1:
            return bg0.unsqueeze(0)
        if static_camera:
            return bg0.unsqueeze(0).expand(t, -1, -1, -1).clone()
        dx0 = py_rng.uniform(-self.max_pan * 0.5, self.max_pan * 0.5)
        dx1 = py_rng.uniform(-self.max_pan * 0.5, self.max_pan * 0.5)
        bgs = [_warp_pan_zoom(bg0, dx0 + (dx1 - dx0) * (i / max(1, t - 1)), 0.0, 1.03) for i in range(t)]
        return torch.stack(bgs, dim=0)

    def __getitem__(self, idx: int) -> ClipSample:
        self._call_count += 1
        step_seed = self.seed + idx * 7919 + self._call_count * 104729
        py_rng = random.Random(step_seed)
        bg_entry = self.bg_entries[py_rng.randrange(len(self.bg_entries))]
        is_static = py_rng.random() < self.static_clip_prob
        is_negative = self.negative_prob > 0.0 and py_rng.random() < self.negative_prob

        bgs = self._load_bg_clip(bg_entry, py_rng, static_camera=is_static or is_negative)
        if self.is_srgb:
            bgs = srgb_to_linear(bgs)

        if is_negative:
            t, _, h, w = bgs.shape
            alphas = torch.zeros((t, 1, h, w), dtype=bgs.dtype)
            fgs = torch.zeros_like(bgs)
            frames = bgs.clone()
        else:
            fg_entry = self.fg_entries[idx % len(self.fg_entries)]
            fgs, alphas = self._load_fg_clip(fg_entry, py_rng, static_camera=is_static)
            if self.is_srgb:
                fgs = srgb_to_linear(fgs)
            alphas = alphas.clamp(0.0, 1.0)
            frames = (alphas * fgs + (1.0 - alphas) * bgs).clamp(0.0, 1.0)

        confidences = torch.ones_like(alphas)

        if self.degradation is not None:
            t_rng = torch.Generator()
            t_rng.manual_seed((step_seed + 11) & 0x7FFFFFFF)
            if is_negative:
                deg_neg = WebcamDegradation(
                    exposure_prob=self.degradation.exposure_prob,
                    motion_blur_prob=self.degradation.motion_blur_prob,
                    noise_prob=max(self.degradation.noise_prob, 0.85),
                    compression_prob=self.degradation.compression_prob,
                    occluder_prob=0.0,
                    low_light_prob=self.degradation.low_light_prob,
                    strength=self.degradation.strength,
                    use_pil_jpeg=self.degradation.use_pil_jpeg,
                )
                frames, alphas_d, fgs_d, bgs_d = deg_neg.apply(frames, alphas, fgs, bgs, rng=t_rng)
            else:
                frames, alphas_d, fgs_d, bgs_d = self.degradation.apply(frames, alphas, fgs, bgs, rng=t_rng)
            assert alphas_d is not None and fgs_d is not None and bgs_d is not None
            alphas, fgs, bgs = alphas_d, fgs_d, bgs_d

        return {
            "frames": frames,
            "alphas": alphas,
            "fgs": fgs,
            "bgs": bgs,
            "confidences": confidences,
        }


class RealSceneMattingDataset(Dataset[ClipSample]):
    """Real non-composited in-room person dataset loading (image, alpha) pairs."""

    def __init__(
        self,
        roots: Sequence[str | Path],
        clip_length: int = 8,
        height: int = 256,
        width: int = 448,
        degradation: WebcamDegradation | None = None,
        samples_per_epoch: int | None = None,
        seed: int = 0,
        max_pan: float = 0.06,
        max_zoom: float = 0.08,
        is_srgb: bool = True,
        static_clip_prob: float = 0.0,
    ) -> None:
        self.entries = _discover_foreground_entries(roots)
        if not self.entries:
            raise FileNotFoundError(f"No real-scene image/alpha datasets found under: {list(roots)}")

        self.clip_length = clip_length
        self.height = height
        self.width = width
        self.degradation = degradation
        self.samples_per_epoch = samples_per_epoch
        self.seed = seed
        self.max_pan = max_pan
        self.max_zoom = max_zoom
        self.is_srgb = is_srgb
        self.static_clip_prob = max(0.0, min(1.0, float(static_clip_prob)))
        self._call_count = 0

    def __len__(self) -> int:
        return self.samples_per_epoch if self.samples_per_epoch is not None else len(self.entries)

    def _load_clip(
        self, entry: dict[str, Any], py_rng: random.Random, static_camera: bool = False
    ) -> tuple[torch.Tensor, torch.Tensor]:
        t, h, w = self.clip_length, self.height, self.width
        if entry["kind"] == "video_frames":
            pairs: list[tuple[Path, Path]] = entry["pairs"]
            stride = 1 if len(pairs) < t * 2 else py_rng.choice([1, 2])
            span = (t - 1) * stride + 1
            if len(pairs) >= span:
                start = py_rng.randint(0, len(pairs) - span)
                selected = [pairs[start + i * stride] for i in range(t)]
            else:
                selected = [pairs[min(i, len(pairs) - 1)] for i in range(t)]
            if py_rng.random() < 0.3:
                selected = list(reversed(selected))
            flip = py_rng.random() < 0.5
            frames_l, alphas_l = [], []
            for img_path, alpha_path in selected:
                frame = _resize_chw(_load_image_tensor(img_path), h, w)
                alpha = _resize_chw(_load_image_tensor(alpha_path, is_grayscale=True), h, w)
                if flip:
                    frame = torch.flip(frame, dims=[-1])
                    alpha = torch.flip(alpha, dims=[-1])
                frames_l.append(frame)
                alphas_l.append(alpha)
            return torch.stack(frames_l, dim=0), torch.stack(alphas_l, dim=0)

        frame0 = _resize_chw(_load_image_tensor(entry["fg"]), h, w)
        alpha0 = _resize_chw(_load_image_tensor(entry["alpha"], is_grayscale=True), h, w)
        if py_rng.random() < 0.5:
            frame0 = torch.flip(frame0, dims=[-1])
            alpha0 = torch.flip(alpha0, dims=[-1])
        if t == 1:
            return frame0.unsqueeze(0), alpha0.unsqueeze(0)

        if static_camera:
            pan = self.max_pan * 0.2
            dx0 = py_rng.uniform(-pan, pan)
            dy0 = py_rng.uniform(-pan, pan)
            dx1 = dx0 + py_rng.uniform(-pan * 0.5, pan * 0.5)
            dy1 = dy0 + py_rng.uniform(-pan * 0.5, pan * 0.5)
            z0 = z1 = 1.02
        else:
            dx0 = py_rng.uniform(-self.max_pan, self.max_pan)
            dy0 = py_rng.uniform(-self.max_pan, self.max_pan)
            dx1 = py_rng.uniform(-self.max_pan, self.max_pan)
            dy1 = py_rng.uniform(-self.max_pan, self.max_pan)
            z0 = py_rng.uniform(1.0, 1.0 + self.max_zoom)
            z1 = py_rng.uniform(1.0, 1.0 + self.max_zoom)
        frames_l, alphas_l = [], []
        for i in range(t):
            u = i / max(1, t - 1)
            dx = dx0 + (dx1 - dx0) * u
            dy = dy0 + (dy1 - dy0) * u
            z = z0 + (z1 - z0) * u
            frames_l.append(_warp_pan_zoom(frame0, dx, dy, z))
            alphas_l.append(_warp_pan_zoom(alpha0, dx, dy, z))
        return torch.stack(frames_l, dim=0), torch.stack(alphas_l, dim=0)

    def __getitem__(self, idx: int) -> ClipSample:
        self._call_count += 1
        step_seed = self.seed + idx * 7919 + self._call_count * 104729
        py_rng = random.Random(step_seed)
        entry = self.entries[idx % len(self.entries)]
        is_static = py_rng.random() < self.static_clip_prob

        frames, alphas = self._load_clip(entry, py_rng, static_camera=is_static)
        if self.is_srgb:
            frames = srgb_to_linear(frames)
        alphas = alphas.clamp(0.0, 1.0)

        if self.degradation is not None:
            t_rng = torch.Generator()
            t_rng.manual_seed((step_seed + 11) & 0x7FFFFFFF)
            deg_real = WebcamDegradation(
                noise_prob=self.degradation.noise_prob,
                exposure_prob=self.degradation.exposure_prob,
                motion_blur_prob=self.degradation.motion_blur_prob,
                compression_prob=self.degradation.compression_prob,
                occluder_prob=0.0,
                low_light_prob=self.degradation.low_light_prob,
                strength=self.degradation.strength,
                use_pil_jpeg=self.degradation.use_pil_jpeg,
            )
            frames, alphas_d, _, _ = deg_real.apply(frames, alphas, None, None, rng=t_rng)
            assert alphas_d is not None
            alphas = alphas_d

        frames = frames.clamp(0.0, 1.0)
        alphas = alphas.clamp(0.0, 1.0)
        return {
            "frames": frames,
            "alphas": alphas,
            "fgs": frames,
            "bgs": frames,
            "confidences": torch.ones_like(alphas),
        }


def _normalize_tchw(arr: np.ndarray, expected_channels: int) -> torch.Tensor:
    tensor = torch.from_numpy(arr.astype(np.float32, copy=False))
    if tensor.ndim == 3 and expected_channels == 1:
        tensor = tensor.unsqueeze(1)
    elif tensor.ndim == 4 and tensor.shape[-1] == expected_channels and tensor.shape[1] != expected_channels:
        tensor = tensor.permute(0, 3, 1, 2).contiguous()
    if tensor.max() > 1.5:
        tensor = tensor / 255.0
    return tensor.clamp(0.0, 1.0)


class DistilledClipDataset(Dataset[ClipSample]):
    """Loader for cached teacher pseudo-labeled webcam clips (.npz shards or frame folders)."""

    def __init__(
        self,
        roots: Sequence[str | Path],
        clip_length: int = 8,
        height: int = 256,
        width: int = 448,
        degradation: WebcamDegradation | None = None,
        seed: int = 0,
    ) -> None:
        self.items: list[dict[str, Any]] = []
        for root_raw in roots:
            root = Path(root_raw)
            if not root.exists():
                continue
            for npz_path in sorted(root.rglob("*.npz")):
                self.items.append({"kind": "npz", "path": npz_path})
            for sub in sorted(root.iterdir()):
                if not sub.is_dir():
                    continue
                frames_dir = sub / "frames"
                alphas_dir = sub / "teacher_alphas" if (sub / "teacher_alphas").is_dir() else sub / "alphas"
                if frames_dir.is_dir() and alphas_dir.is_dir():
                    pairs = _pair_image_folders(frames_dir, alphas_dir)
                    if pairs:
                        conf_dir = sub / "confidences"
                        self.items.append(
                            {
                                "kind": "folder",
                                "pairs": pairs,
                                "conf_dir": conf_dir if conf_dir.is_dir() else None,
                            }
                        )
        if not self.items:
            raise FileNotFoundError(f"No distilled .npz shards or clip folders found under: {list(roots)}")

        self.clip_length = clip_length
        self.height = height
        self.width = width
        self.degradation = degradation
        self.seed = seed

    def __len__(self) -> int:
        return len(self.items)

    def _select_indices(self, total: int, py_rng: random.Random) -> list[int]:
        t = self.clip_length
        if total >= t:
            start = py_rng.randint(0, total - t)
            return list(range(start, start + t))
        return [min(i, total - 1) for i in range(t)]

    def __getitem__(self, idx: int) -> ClipSample:
        py_rng = random.Random(self.seed + idx * 6151)
        item = self.items[idx]
        h, w = self.height, self.width

        if item["kind"] == "npz":
            with np.load(item["path"], allow_pickle=False) as data:
                frames_all = _normalize_tchw(data["frames"], 3)
                alpha_key = "teacher_alphas" if "teacher_alphas" in data else "alphas"
                alphas_all = _normalize_tchw(data[alpha_key], 1)
                if "confidences" in data:
                    confs_all = _normalize_tchw(data["confidences"], 1)
                else:
                    confs_all = torch.ones_like(alphas_all)
            indices = self._select_indices(frames_all.shape[0], py_rng)
            frames = torch.stack([_resize_chw(frames_all[i], h, w) for i in indices], dim=0)
            alphas = torch.stack([_resize_chw(alphas_all[i], h, w) for i in indices], dim=0)
            confidences = torch.stack([_resize_chw(confs_all[i], h, w) for i in indices], dim=0)
        else:
            pairs: list[tuple[Path, Path]] = item["pairs"]
            conf_dir: Path | None = item["conf_dir"]
            conf_map = {p.stem: p for p in _collect_image_files(conf_dir)} if conf_dir is not None else {}
            indices = self._select_indices(len(pairs), py_rng)
            frames_l, alphas_l, confs_l = [], [], []
            for i in indices:
                fp, ap = pairs[i]
                frames_l.append(_resize_chw(srgb_to_linear(_load_image_tensor(fp)), h, w))
                alphas_l.append(_resize_chw(_load_image_tensor(ap, is_grayscale=True), h, w))
                cp = conf_map.get(fp.stem)
                if cp is not None:
                    confs_l.append(_resize_chw(_load_image_tensor(cp, is_grayscale=True), h, w))
                else:
                    confs_l.append(torch.ones(1, h, w))
            frames = torch.stack(frames_l, dim=0)
            alphas = torch.stack(alphas_l, dim=0)
            confidences = torch.stack(confs_l, dim=0)

        if py_rng.random() < 0.5:
            frames = torch.flip(frames, dims=[-1])
            alphas = torch.flip(alphas, dims=[-1])
            confidences = torch.flip(confidences, dims=[-1])

        if self.degradation is not None:
            t_rng = torch.Generator()
            t_rng.manual_seed(self.seed + idx * 4219 + 5)
            frames = self.degradation(frames, rng=t_rng)

        return {
            "frames": frames.clamp(0.0, 1.0),
            "alphas": alphas.clamp(0.0, 1.0),
            "fgs": frames.clamp(0.0, 1.0),
            "bgs": torch.zeros_like(frames),
            "confidences": confidences.clamp(0.0, 1.0),
        }
