from __future__ import annotations

import argparse
import copy
import json
import math
import random
import sys
import time
from collections.abc import Sequence
from contextlib import nullcontext
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Literal

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from micromatte.data import (
    CompositeMattingDataset,
    DistilledClipDataset,
    RealSceneMattingDataset,
    SyntheticMattingDataset,
    WebcamDegradation,
)
from micromatte.export import export_fp16_bundle
from micromatte.fgf import FastGuidedFilter
from micromatte.losses import MattingLossSuite
from micromatte.model import MicroMatte

StageName = Literal["stage1", "stage2", "stage3", "stage4"]
STAGES: tuple[StageName, ...] = ("stage1", "stage2", "stage3", "stage4")


@dataclass
class TrainConfig:
    variant: Literal["s", "m", "v2", "v25", "v3"] = "s"
    pretrained_backbone: bool | None = None
    height: int = 256
    width: int = 448
    export_height: int = 112
    export_width: int = 192
    infer_sizes: tuple[tuple[int, int], ...] = ()
    batch_size: int = 4
    num_workers: int = 2
    stage1_epochs: int = 15
    stage2_epochs: int = 20
    stage3_epochs: int = 15
    stage4_epochs: int = 5
    stage2_clip_len: int = 8
    stage3_clip_len: int = 12
    stage4_clip_len: int = 8
    stage1_lr: float = 1e-3
    stage2_lr: float = 4e-4
    stage3_lr: float = 2e-4
    stage4_lr: float = 5e-5
    weight_decay: float = 1e-4
    ema_decay: float = 0.995
    grad_clip: float = 1.0
    distill_ratio: float = 0.6
    state_reset_prob: float = 0.15
    fp_boost: float = 0.0
    w_jitter: float = 0.25
    negative_prob: float = 0.0
    static_clip_prob: float = 0.0
    low_light_prob: float = 0.25
    fgf_radius: int = 2
    fgf_eps: float = 1e-4
    fgf_subsample: int = 1
    fgf_mode: Literal["luma", "rgb"] = "rgb"
    amp: Literal["auto", "bf16", "fp16", "off"] = "auto"
    device: str = "auto"
    seed: int = 42
    fg_roots: tuple[str, ...] = ()
    bg_roots: tuple[str, ...] = ()
    distilled_roots: tuple[str, ...] = ()
    real_scene_roots: tuple[str, ...] = ()
    real_scene_ratio: float = 0.0
    checkpoint_dir: str = "runs/micromatte"
    export_dir: str = ""
    synthetic_samples: int = 128
    smoke_test: bool = False


class ModelEMA:
    """Exponential moving average of model parameters and buffers."""

    def __init__(self, model: nn.Module, decay: float = 0.995) -> None:
        self.decay = decay
        self.shadow = copy.deepcopy(model).eval()
        for p in self.shadow.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        d = self.decay
        msd = model.state_dict()
        for k, v in self.shadow.state_dict().items():
            src = msd[k].detach()
            if v.dtype.is_floating_point:
                v.mul_(d).add_(src.to(dtype=v.dtype, device=v.device), alpha=1.0 - d)
            else:
                v.copy_(src.to(device=v.device))

    def copy_to(self, model: nn.Module) -> None:
        model.load_state_dict(self.shadow.state_dict(), strict=True)

    def state_dict(self) -> dict[str, Any]:
        return {"decay": self.decay, "shadow": self.shadow.state_dict()}

    def load_state_dict(self, state: dict[str, Any]) -> None:
        self.decay = float(state.get("decay", self.decay))
        self.shadow.load_state_dict(state["shadow"], strict=True)


def seed_everything(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _mps_available() -> bool:
    return hasattr(torch.backends, "mps") and bool(torch.backends.mps.is_available())


def _resolve_device(device_str: str) -> torch.device:
    if device_str == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if _mps_available():
            return torch.device("mps")
        return torch.device("cpu")
    return torch.device(device_str)


def _resolve_amp(amp_mode: str, device: torch.device) -> tuple[bool, torch.dtype | None]:
    if amp_mode == "off":
        return False, None
    if device.type == "cuda":
        if amp_mode == "bf16":
            return True, torch.bfloat16
        if amp_mode == "fp16":
            return True, torch.float16
        return (True, torch.bfloat16) if torch.cuda.is_bf16_supported() else (True, torch.float16)
    if device.type == "mps":
        if amp_mode == "bf16":
            return True, torch.bfloat16
        if amp_mode == "fp16":
            return True, torch.float16
        return False, None
    return False, None


def _cosine_lr(base_lr: float, step: int, total_steps: int, warmup_steps: int) -> float:
    if total_steps <= 1:
        return base_lr
    if warmup_steps > 0 and step < warmup_steps:
        return base_lr * float(step + 1) / float(warmup_steps)
    progress = min(1.0, max(0.0, float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))))
    return base_lr * (0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * progress)))


def _fake_fp16(tensor: torch.Tensor) -> torch.Tensor:
    """Round-trip through FP16 with straight-through gradient for Stage 4 CPU/CUDA stability."""
    q = tensor.to(torch.float16).to(tensor.dtype)
    return tensor + (q - tensor).detach()


def _infinite_iter(loader: DataLoader[dict[str, torch.Tensor]]):
    while True:
        yield from loader


def _build_datasets(
    cfg: TrainConfig,
    stage: StageName,
    clip_len: int,
) -> tuple[
    DataLoader[dict[str, torch.Tensor]],
    DataLoader[dict[str, torch.Tensor]] | None,
    DataLoader[dict[str, torch.Tensor]] | None,
]:
    use_real = (not cfg.smoke_test) and bool(cfg.fg_roots) and bool(cfg.bg_roots)
    degradation = WebcamDegradation(
        strength=0.45 if stage == "stage1" else (0.85 if stage == "stage2" else 1.0),
        low_light_prob=cfg.low_light_prob,
        use_pil_jpeg=not cfg.smoke_test,
    )
    if use_real:
        gt_ds = CompositeMattingDataset(
            fg_roots=cfg.fg_roots,
            bg_roots=cfg.bg_roots,
            clip_length=clip_len,
            height=cfg.height,
            width=cfg.width,
            degradation=degradation,
            seed=cfg.seed + STAGES.index(stage) * 100,
            negative_prob=cfg.negative_prob,
            static_clip_prob=cfg.static_clip_prob,
        )
    else:
        n_samples = cfg.synthetic_samples if not cfg.smoke_test else max(2, cfg.batch_size * 2)
        gt_ds = SyntheticMattingDataset(
            num_samples=n_samples,
            clip_length=clip_len,
            height=cfg.height,
            width=cfg.width,
            degradation=degradation if not cfg.smoke_test else WebcamDegradation(
                strength=0.5, compression_prob=0.3, motion_blur_prob=0.2, use_pil_jpeg=False
            ),
            seed=cfg.seed + STAGES.index(stage) * 100,
        )

    gt_loader = DataLoader(
        gt_ds,
        batch_size=cfg.batch_size,
        shuffle=True,
        num_workers=0 if cfg.smoke_test else cfg.num_workers,
        pin_memory=torch.cuda.is_available(),
        drop_last=len(gt_ds) >= cfg.batch_size,
    )

    distill_loader: DataLoader[dict[str, torch.Tensor]] | None = None
    if stage == "stage3":
        if (not cfg.smoke_test) and cfg.distilled_roots:
            dist_ds = DistilledClipDataset(
                roots=cfg.distilled_roots,
                clip_length=clip_len,
                height=cfg.height,
                width=cfg.width,
                degradation=WebcamDegradation(strength=0.6, use_pil_jpeg=True),
                seed=cfg.seed + 777,
            )
        else:
            n_dist = max(2, cfg.batch_size * 2) if cfg.smoke_test else cfg.synthetic_samples
            dist_ds = SyntheticMattingDataset(
                num_samples=n_dist,
                clip_length=clip_len,
                height=cfg.height,
                width=cfg.width,
                degradation=WebcamDegradation(strength=0.9, use_pil_jpeg=not cfg.smoke_test),
                seed=cfg.seed + 777,
            )
        distill_loader = DataLoader(
            dist_ds,
            batch_size=cfg.batch_size,
            shuffle=True,
            num_workers=0 if cfg.smoke_test else cfg.num_workers,
            pin_memory=torch.cuda.is_available(),
            drop_last=len(dist_ds) >= cfg.batch_size,
        )

    real_scene_loader: DataLoader[dict[str, torch.Tensor]] | None = None
    if (not cfg.smoke_test) and cfg.real_scene_roots:
        real_scene_ds = RealSceneMattingDataset(
            roots=cfg.real_scene_roots,
            clip_length=clip_len,
            height=cfg.height,
            width=cfg.width,
            degradation=WebcamDegradation(
                strength=0.45 if stage == "stage1" else (0.85 if stage == "stage2" else 1.0),
                occluder_prob=0.0,
                low_light_prob=cfg.low_light_prob,
                use_pil_jpeg=True,
            ),
            seed=cfg.seed + 555,
            static_clip_prob=cfg.static_clip_prob,
        )
        real_scene_loader = DataLoader(
            real_scene_ds,
            batch_size=cfg.batch_size,
            shuffle=True,
            num_workers=cfg.num_workers,
            pin_memory=torch.cuda.is_available(),
            drop_last=len(real_scene_ds) >= cfg.batch_size,
        )

    return gt_loader, distill_loader, real_scene_loader


def _append_jsonl(path: Path, record: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(record) + "\n")


def _save_checkpoint(
    path: Path,
    *,
    stage: StageName,
    epoch: int,
    global_step: int,
    best_loss: float,
    model: MicroMatte,
    ema: ModelEMA,
    optimizer: torch.optim.Optimizer,
    scaler: torch.amp.GradScaler,
    cfg: TrainConfig,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "stage": stage,
        "epoch": epoch,
        "global_step": global_step,
        "best_loss": best_loss,
        "fused": bool(model.is_fused),
        "model": model.state_dict(),
        "ema": ema.state_dict(),
        "optimizer": optimizer.state_dict(),
        "scaler": scaler.state_dict(),
        "config": asdict(cfg),
    }
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, tmp_path)
    tmp_path.replace(path)


def _parse_infer_sizes(raw: Sequence[str]) -> tuple[tuple[int, int], ...]:
    sizes: list[tuple[int, int]] = []
    for item in raw:
        token = item.strip().lower()
        if not token:
            continue
        if "x" not in token:
            raise ValueError(f"Invalid --infer-sizes entry '{item}'; expected HxW like 112x192.")
        h_s, w_s = token.split("x", 1)
        h, w = int(h_s), int(w_s)
        if h % 16 != 0 or w % 16 != 0:
            raise ValueError(f"Inference size ({h}, {w}) must be divisible by 16.")
        sizes.append((h, w))
    return tuple(sizes)


def _compute_clip_loss(
    model: MicroMatte,
    fgf: FastGuidedFilter,
    criterion: MattingLossSuite,
    batch: dict[str, torch.Tensor],
    *,
    stage: StageName,
    is_distilled: bool,
    device: torch.device,
    infer_size: tuple[int, int] | None = None,
    state_reset_prob: float = 0.0,
    rng: random.Random | None = None,
    is_real_scene: bool = False,
) -> tuple[torch.Tensor, dict[str, float]]:
    frames = batch["frames"].to(device, non_blocking=True)
    alphas = batch["alphas"].to(device, non_blocking=True)
    fgs = batch["fgs"].to(device, non_blocking=True)
    bgs = batch["bgs"].to(device, non_blocking=True)
    confs = batch["confidences"].to(device, non_blocking=True)

    _, t, _, h, w = frames.shape
    ih, iw = infer_size if infer_size is not None else (h, w)
    r1: torch.Tensor | None = None
    r2: torch.Tensor | None = None
    prev_pred_alpha: torch.Tensor | None = None
    prev_gt_alpha: torch.Tensor | None = None
    prev_frame: torch.Tensor | None = None

    use_fgf = stage in {"stage3", "stage4"}
    simulate_fp16 = stage == "stage4"

    total_loss = frames.new_tensor(0.0)
    accum: dict[str, float] = {}

    for ti in range(t):
        frame_t = frames[:, ti]
        alpha_t = alphas[:, ti]
        fg_t = fgs[:, ti]
        bg_t = bgs[:, ti]
        conf_t = confs[:, ti]

        if stage == "stage1":
            r1 = None
            r2 = None
        elif ti > 0 and state_reset_prob > 0.0:
            roll = rng.random() if rng is not None else random.random()
            if roll < state_reset_prob:
                r1 = None
                r2 = None
                prev_pred_alpha = None
                prev_gt_alpha = None
                prev_frame = None

        resized_in = (
            F.interpolate(frame_t, size=(ih, iw), mode="bilinear", align_corners=False)
            if (ih, iw) != (h, w)
            else frame_t
        )
        model_in = _fake_fp16(resized_in) if simulate_fp16 else resized_in
        alpha_logit, delta_f, next_r1, next_r2 = model(model_in, r1, r2)
        if simulate_fp16:
            alpha_logit = _fake_fp16(alpha_logit)
            delta_f = _fake_fp16(delta_f)
            next_r1 = _fake_fp16(next_r1)
            next_r2 = _fake_fp16(next_r2)

        coarse_alpha = torch.sigmoid(alpha_logit)
        coarse_up = F.interpolate(coarse_alpha, size=(h, w), mode="bilinear", align_corners=False)
        if use_fgf:
            pred_alpha = fgf(frame_t, coarse_alpha)
        else:
            pred_alpha = coarse_up

        delta_f_hi = F.interpolate(delta_f, size=(h, w), mode="bilinear", align_corners=False)
        pred_fg = (frame_t + (1.0 - pred_alpha.detach()) * delta_f_hi).clamp(0.0, 1.0)
        rgb_diff = (frame_t - prev_frame).abs() if prev_frame is not None else None

        skip_fg_comp = is_distilled or is_real_scene
        loss_dict = criterion(
            pred_alpha=pred_alpha,
            gt_alpha=alpha_t,
            pred_fg=None if skip_fg_comp else pred_fg,
            gt_fg=None if skip_fg_comp else fg_t,
            bg=None if skip_fg_comp else bg_t,
            composite=None if skip_fg_comp else frame_t,
            teacher_alpha=alpha_t if is_distilled else None,
            prev_pred_alpha=prev_pred_alpha if stage != "stage1" else None,
            prev_gt_alpha=prev_gt_alpha if stage != "stage1" else None,
            rgb_diff=rgb_diff if stage != "stage1" else None,
            confidence=conf_t,
        )

        step_loss = loss_dict["total"]
        if use_fgf:
            with torch.amp.autocast(device_type=device.type, enabled=False):
                coarse_bce = F.binary_cross_entropy(
                    coarse_up.float().clamp(1e-4, 1.0 - 1e-4),
                    alpha_t.float().clamp(0.0, 1.0),
                )
            coarse_aux = 0.5 * (F.l1_loss(coarse_up, alpha_t).float() + 0.5 * coarse_bce)
            step_loss = step_loss + coarse_aux
            accum["coarse_aux"] = accum.get("coarse_aux", 0.0) + float(coarse_aux.detach().item())
        total_loss = total_loss + step_loss
        for k, v in loss_dict.items():
            accum[k] = accum.get(k, 0.0) + float(v.detach().item())

        with torch.no_grad():
            pred_bin = (pred_alpha >= 0.5).float()
            gt_bin = (alpha_t >= 0.5).float()
            inter = (pred_bin * gt_bin).sum()
            union = (pred_bin + gt_bin - pred_bin * gt_bin).sum()
            iou_val = float((inter / union.clamp_min(1.0)).item()) if union.item() > 0 else 1.0
            accum["iou"] = accum.get("iou", 0.0) + iou_val

        r1, r2 = next_r1, next_r2
        prev_pred_alpha = pred_alpha
        prev_gt_alpha = alpha_t
        prev_frame = frame_t

    inv_t = 1.0 / float(max(1, t))
    return total_loss * inv_t, {k: v * inv_t for k, v in accum.items()}


def _stage_params(cfg: TrainConfig, stage: StageName) -> tuple[int, int, float]:
    if stage == "stage1":
        return cfg.stage1_epochs, 1, cfg.stage1_lr
    if stage == "stage2":
        return cfg.stage2_epochs, cfg.stage2_clip_len, cfg.stage2_lr
    if stage == "stage3":
        return cfg.stage3_epochs, cfg.stage3_clip_len, cfg.stage3_lr
    return cfg.stage4_epochs, cfg.stage4_clip_len, cfg.stage4_lr


def run_training(
    cfg: TrainConfig,
    resume_path: Path | None = None,
    stages: Sequence[StageName] = STAGES,
    init_from: Path | None = None,
) -> dict[str, Any]:
    seed_everything(cfg.seed)
    device = _resolve_device(cfg.device)
    amp_enabled, amp_dtype = _resolve_amp(cfg.amp, device)

    ckpt_dir = Path(cfg.checkpoint_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    export_dir = Path(cfg.export_dir) if cfg.export_dir else ckpt_dir / "export"
    metrics_path = ckpt_dir / "metrics.jsonl"

    will_load_weights = (resume_path is not None and resume_path.exists()) or (
        init_from is not None and init_from.exists()
    )
    use_pretrained = (
        (cfg.variant in ("v2", "v25", "v3") and not cfg.smoke_test)
        if cfg.pretrained_backbone is None
        else bool(cfg.pretrained_backbone)
    ) and not will_load_weights

    model = MicroMatte(variant=cfg.variant, pretrained_backbone=use_pretrained).to(device)
    fgf = FastGuidedFilter(
        radius=cfg.fgf_radius,
        eps=cfg.fgf_eps,
        subsample=cfg.fgf_subsample,
        mode=cfg.fgf_mode,
        gamma_guide=True,
    ).to(device)
    criterion = MattingLossSuite(w_jitter=cfg.w_jitter, fp_boost=cfg.fp_boost).to(device)

    start_stage_idx = 0
    start_epoch = 0
    global_step = 0
    best_loss = float("inf")
    resume_payload: dict[str, Any] | None = None

    if resume_path is not None and resume_path.exists():
        resume_payload = torch.load(resume_path, map_location=device, weights_only=False)
        if resume_payload.get("fused", False) and not model.is_fused:
            model = model.fuse().to(device)
        model.load_state_dict(resume_payload["model"], strict=True)
        resumed_stage = str(resume_payload.get("stage", "stage1"))
        if resumed_stage in stages:
            start_stage_idx = list(stages).index(resumed_stage)
        start_epoch = int(resume_payload.get("epoch", 0)) + 1
        global_step = int(resume_payload.get("global_step", 0))
        best_loss = float(resume_payload.get("best_loss", float("inf")))
        print(f"[train] resumed from {resume_path} at {resumed_stage} epoch {start_epoch} step {global_step}")
    elif init_from is not None and init_from.exists():
        init_payload = torch.load(init_from, map_location=device, weights_only=False)
        if init_payload.get("fused", False) and not model.is_fused:
            model = model.fuse().to(device)
        src_sd = init_payload["ema"]["shadow"] if "ema" in init_payload and "shadow" in init_payload["ema"] else init_payload["model"]
        model.load_state_dict(src_sd, strict=True)
        print(f"[train] initialized weights from {init_from} (fresh schedule for stages={list(stages)})")

    ema = ModelEMA(model, decay=cfg.ema_decay)
    if resume_payload is not None and "ema" in resume_payload:
        ema.load_state_dict(resume_payload["ema"])

    scaler = torch.amp.GradScaler(
        "cuda", enabled=device.type == "cuda" and amp_enabled and amp_dtype == torch.float16
    )
    summary: dict[str, Any] = {"stages": {}, "device": str(device), "variant": cfg.variant}
    rng = random.Random(cfg.seed)

    for s_idx, stage in enumerate(stages):
        if s_idx < start_stage_idx:
            continue
        epochs, clip_len, base_lr = _stage_params(cfg, stage)
        if epochs <= 0:
            continue

        if stage == "stage4" and not model.is_fused:
            ema.copy_to(model)
            model = model.fuse().to(device)
            ema = ModelEMA(model, decay=min(cfg.ema_decay, 0.99))

        gt_loader, distill_loader, real_scene_loader = _build_datasets(cfg, stage, clip_len)
        steps_per_epoch = max(1, len(gt_loader))
        total_steps = epochs * steps_per_epoch
        warmup_steps = max(0, min(steps_per_epoch, total_steps // 10))
        optimizer = torch.optim.AdamW(model.parameters(), lr=base_lr, weight_decay=cfg.weight_decay)

        if resume_payload is not None and s_idx == start_stage_idx and "optimizer" in resume_payload:
            try:
                optimizer.load_state_dict(resume_payload["optimizer"])
            except Exception:
                pass
            if "scaler" in resume_payload:
                try:
                    scaler.load_state_dict(resume_payload["scaler"])
                except Exception:
                    pass

        ep_begin = start_epoch if s_idx == start_stage_idx else 0
        distill_iter = _infinite_iter(distill_loader) if distill_loader is not None else None
        real_scene_iter = _infinite_iter(real_scene_loader) if real_scene_loader is not None else None
        stage_losses: list[float] = []
        stage_step = ep_begin * steps_per_epoch

        for epoch in range(ep_begin, epochs):
            t0 = time.perf_counter()
            model.train()
            epoch_total = 0.0
            epoch_parts: dict[str, float] = {}
            num_batches = 0

            for batch in gt_loader:
                is_distilled = False
                is_real_scene = False
                roll = rng.random()
                if real_scene_iter is not None and roll < cfg.real_scene_ratio:
                    batch = next(real_scene_iter)
                    is_real_scene = True
                elif (
                    distill_iter is not None
                    and roll < (cfg.real_scene_ratio if real_scene_iter is not None else 0.0) + cfg.distill_ratio
                ):
                    batch = next(distill_iter)
                    is_distilled = True

                lr = _cosine_lr(base_lr, stage_step, total_steps, warmup_steps)
                for group in optimizer.param_groups:
                    group["lr"] = lr

                optimizer.zero_grad(set_to_none=True)
                amp_ctx = (
                    torch.autocast(device_type=device.type, dtype=amp_dtype)
                    if amp_enabled and amp_dtype is not None
                    else nullcontext()
                )
                infer_size = rng.choice(cfg.infer_sizes) if cfg.infer_sizes else None
                with amp_ctx:
                    loss, parts = _compute_clip_loss(
                        model,
                        fgf,
                        criterion,
                        batch,
                        stage=stage,
                        is_distilled=is_distilled,
                        is_real_scene=is_real_scene,
                        device=device,
                        infer_size=infer_size,
                        state_reset_prob=cfg.state_reset_prob,
                        rng=rng,
                    )

                if not torch.isfinite(loss):
                    print(f"[train] warning: non-finite loss in {stage} ep={epoch} step={global_step}", file=sys.stderr)
                    continue

                if scaler.is_enabled():
                    scaler.scale(loss).backward()
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
                    optimizer.step()

                ema.update(model)
                global_step += 1
                stage_step += 1
                num_batches += 1
                epoch_total += float(loss.detach().item())
                for k, v in parts.items():
                    epoch_parts[k] = epoch_parts.get(k, 0.0) + v

            if num_batches == 0:
                continue
            avg_loss = epoch_total / num_batches
            avg_parts = {k: round(v / num_batches, 6) for k, v in epoch_parts.items()}
            elapsed = time.perf_counter() - t0
            stage_losses.append(avg_loss)

            record = {
                "stage": stage,
                "epoch": epoch,
                "global_step": global_step,
                "lr": round(optimizer.param_groups[0]["lr"], 8),
                "loss": round(avg_loss, 6),
                "parts": avg_parts,
                "fused": bool(model.is_fused),
                "elapsed_s": round(elapsed, 3),
            }
            _append_jsonl(metrics_path, record)
            iou_str = f" iou={avg_parts['iou']:.4f}" if "iou" in avg_parts else ""
            print(
                f"[{stage}] ep {epoch + 1}/{epochs} step {global_step} "
                f"loss={avg_loss:.4f}{iou_str} lr={record['lr']:.2e} ({elapsed:.2f}s)"
            )

            _save_checkpoint(
                ckpt_dir / "latest.pt",
                stage=stage,
                epoch=epoch,
                global_step=global_step,
                best_loss=min(best_loss, avg_loss),
                model=model,
                ema=ema,
                optimizer=optimizer,
                scaler=scaler,
                cfg=cfg,
            )
            if avg_loss < best_loss:
                best_loss = avg_loss
                _save_checkpoint(
                    ckpt_dir / "best.pt",
                    stage=stage,
                    epoch=epoch,
                    global_step=global_step,
                    best_loss=best_loss,
                    model=model,
                    ema=ema,
                    optimizer=optimizer,
                    scaler=scaler,
                    cfg=cfg,
                )

        summary["stages"][stage] = {
            "epochs": epochs,
            "final_loss": round(stage_losses[-1], 6) if stage_losses else None,
        }
        start_epoch = 0

    ema.copy_to(model)
    fused_export = model if model.is_fused else model.fuse()
    exported_paths = export_fp16_bundle(
        fused_export,
        export_dir,
        input_height=cfg.export_height,
        input_width=cfg.export_width,
        generate_golden=True,
    )
    summary["best_loss"] = round(best_loss, 6)
    summary["global_step"] = global_step
    summary["export"] = {k: str(v) for k, v in exported_paths.items()}
    print(f"[train] exported FP16 bundle to {export_dir}")
    return summary


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="4-stage trainer for MicroMatte.")
    parser.add_argument("--variant", choices=["s", "m", "v2", "v25", "v3"], default="s")
    parser.add_argument(
        "--pretrained-backbone",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Load ImageNet MobileNetV3 weights for v2/v25/v3 (default: True for v2/v25/v3 unless --smoke-test).",
    )
    parser.add_argument("--height", type=int, default=256)
    parser.add_argument("--width", type=int, default=448)
    parser.add_argument("--export-height", type=int, default=112)
    parser.add_argument("--export-width", type=int, default=192)
    parser.add_argument(
        "--infer-sizes",
        nargs="*",
        default=[],
        help="Optional multi-scale CNN input sizes HxW (e.g. 72x128 96x160 112x192 144x256) while FGF guides at full height x width.",
    )
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--stage1-epochs", type=int, default=15)
    parser.add_argument("--stage2-epochs", type=int, default=20)
    parser.add_argument("--stage3-epochs", type=int, default=15)
    parser.add_argument("--stage4-epochs", type=int, default=5)
    parser.add_argument("--stage2-clip-len", type=int, default=8)
    parser.add_argument("--stage3-clip-len", type=int, default=12)
    parser.add_argument("--stage4-clip-len", type=int, default=8)
    parser.add_argument("--stage1-lr", type=float, default=1e-3)
    parser.add_argument("--stage2-lr", type=float, default=4e-4)
    parser.add_argument("--stage3-lr", type=float, default=2e-4)
    parser.add_argument("--stage4-lr", type=float, default=5e-5)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--ema-decay", type=float, default=0.995)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--distill-ratio", type=float, default=0.6)
    parser.add_argument("--state-reset-prob", type=float, default=0.15)
    parser.add_argument("--fp-boost", type=float, default=0.0)
    parser.add_argument("--w-jitter", type=float, default=0.25)
    parser.add_argument("--negative-prob", type=float, default=0.0)
    parser.add_argument("--static-clip-prob", type=float, default=0.0)
    parser.add_argument("--low-light-prob", type=float, default=0.25)
    parser.add_argument("--fgf-radius", type=int, default=2)
    parser.add_argument("--fgf-eps", type=float, default=1e-4)
    parser.add_argument("--fgf-subsample", type=int, default=1)
    parser.add_argument("--fgf-mode", choices=["luma", "rgb"], default="rgb")
    parser.add_argument("--amp", choices=["auto", "bf16", "fp16", "off"], default="auto")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--fg-roots", nargs="*", default=[])
    parser.add_argument("--bg-roots", nargs="*", default=[])
    parser.add_argument("--distilled-roots", nargs="*", default=[])
    parser.add_argument("--real-scene-roots", nargs="*", default=[])
    parser.add_argument("--real-scene-ratio", type=float, default=0.0)
    parser.add_argument("--checkpoint-dir", default="runs/micromatte")
    parser.add_argument("--export-dir", default="")
    parser.add_argument("--synthetic-samples", type=int, default=128)
    parser.add_argument("--stages", nargs="+", choices=list(STAGES), default=list(STAGES))
    parser.add_argument("--resume", nargs="?", const="AUTO", default=None, help="Resume from checkpoint (default latest.pt).")
    parser.add_argument("--init-from", default=None, help="Initialize model weights from a checkpoint with a fresh optimizer/schedule.")
    parser.add_argument("--smoke-test", action="store_true", help="Run fast synthetic 4-stage pipeline verification.")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    cfg = TrainConfig(
        variant=args.variant,
        pretrained_backbone=args.pretrained_backbone,
        height=112 if args.smoke_test else args.height,
        width=192 if args.smoke_test else args.width,
        export_height=args.export_height,
        export_width=args.export_width,
        infer_sizes=() if args.smoke_test else _parse_infer_sizes(args.infer_sizes),
        batch_size=2 if args.smoke_test else args.batch_size,
        num_workers=0 if args.smoke_test else args.num_workers,
        stage1_epochs=1 if args.smoke_test else args.stage1_epochs,
        stage2_epochs=1 if args.smoke_test else args.stage2_epochs,
        stage3_epochs=1 if args.smoke_test else args.stage3_epochs,
        stage4_epochs=1 if args.smoke_test else args.stage4_epochs,
        stage2_clip_len=2 if args.smoke_test else args.stage2_clip_len,
        stage3_clip_len=2 if args.smoke_test else args.stage3_clip_len,
        stage4_clip_len=2 if args.smoke_test else args.stage4_clip_len,
        stage1_lr=args.stage1_lr,
        stage2_lr=args.stage2_lr,
        stage3_lr=args.stage3_lr,
        stage4_lr=args.stage4_lr,
        weight_decay=args.weight_decay,
        ema_decay=args.ema_decay,
        grad_clip=args.grad_clip,
        distill_ratio=args.distill_ratio,
        state_reset_prob=args.state_reset_prob,
        fp_boost=args.fp_boost,
        w_jitter=args.w_jitter,
        negative_prob=args.negative_prob,
        static_clip_prob=args.static_clip_prob,
        low_light_prob=args.low_light_prob,
        fgf_radius=args.fgf_radius,
        fgf_eps=args.fgf_eps,
        fgf_subsample=args.fgf_subsample,
        fgf_mode=args.fgf_mode,
        amp=args.amp,
        device=args.device,
        seed=args.seed,
        fg_roots=tuple(args.fg_roots),
        bg_roots=tuple(args.bg_roots),
        distilled_roots=tuple(args.distilled_roots),
        real_scene_roots=tuple(args.real_scene_roots),
        real_scene_ratio=args.real_scene_ratio,
        checkpoint_dir=args.checkpoint_dir,
        export_dir=args.export_dir,
        synthetic_samples=args.synthetic_samples,
        smoke_test=args.smoke_test,
    )

    resume_path: Path | None = None
    if args.resume == "AUTO":
        resume_path = Path(cfg.checkpoint_dir) / "latest.pt"
    elif args.resume is not None:
        resume_path = Path(args.resume)

    init_from = Path(args.init_from) if args.init_from else None
    summary = run_training(cfg, resume_path=resume_path, stages=args.stages, init_from=init_from)
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
