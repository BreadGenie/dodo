from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from micromatte.distill import BiRefNetTeacher, RVMTeacher
from micromatte.prepare_data import (
    _atomic_save_image,
    _coerce_pil,
    _load_streaming_dataset,
    cover_crop_resize,
)
from micromatte.prepare_real_rooms import (
    _collect_source_pairs,
    _resolve_device,
    refine_mask_with_birefnet_band,
)

DEFAULT_DATASET_ID = "zh19990906/hagrid-subset"
FALLBACK_DATASET_ID = "ntsrigaud/hagrid-subset"
HAGRID_PREFIX = "hagrid_"


def combine_rvm_and_birefnet(
    rvm_alpha: torch.Tensor,
    birefnet_alpha: torch.Tensor,
    rvm_threshold: float = 0.35,
    dilate_px: int = 12,
    erode_px: int = 4,
) -> torch.Tensor:
    """Enforce RVM human+hand band bounds around continuous BiRefNet boundary alpha."""
    binary_mask = (rvm_alpha > rvm_threshold).to(dtype=rvm_alpha.dtype)
    return refine_mask_with_birefnet_band(
        binary_mask,
        birefnet_alpha,
        dilate_px=dilate_px,
        erode_px=erode_px,
    )


def _free_torch_memory(device: torch.device) -> None:
    gc.collect()
    if device.type == "cuda" and torch.cuda.is_available():
        torch.cuda.empty_cache()


def _load_hagrid_stream(dataset_id: str, split: str) -> tuple[Any, str]:
    try:
        return _load_streaming_dataset(dataset_id, split=split), dataset_id
    except Exception as exc:
        if dataset_id != DEFAULT_DATASET_ID:
            raise
        print(
            f"[prepare_hagrid] warning: failed to load '{dataset_id}' ({exc}); "
            f"falling back to '{FALLBACK_DATASET_ID}'.",
            file=sys.stderr,
        )
        return _load_streaming_dataset(FALLBACK_DATASET_ID, split=split), FALLBACK_DATASET_ID


def _run_rvm_batch(
    teacher: RVMTeacher,
    crops: Sequence[Image.Image],
    device: torch.device,
    use_amp: bool,
    amp_dtype: torch.dtype,
) -> torch.Tensor:
    tensors = [
        torch.from_numpy(np.asarray(crop, dtype=np.float32) / 255.0).permute(2, 0, 1).contiguous()
        for crop in crops
    ]
    batch_src = torch.stack(tensors, dim=0).to(device, dtype=torch.float32)
    # Never carry recurrent state across unrelated photos.
    if use_amp:
        with torch.autocast(device_type="cuda", dtype=amp_dtype):
            _, pha, *_ = teacher.model(batch_src, None, None, None, None, teacher.downsample_ratio)
    else:
        _, pha, *_ = teacher.model(batch_src, None, None, None, None, teacher.downsample_ratio)
    return pha.float().clamp(0.0, 1.0)


def _prepare_hagrid_images(
    image_dir: Path,
    alpha_dir: Path,
    *,
    dataset_id: str = DEFAULT_DATASET_ID,
    split: str = "train",
    max_images: int = 1500,
    height: int = 320,
    width: int = 576,
    landscape_only: bool = True,
    min_coverage: float = 0.06,
    max_coverage: float = 0.88,
    rvm_backbone: str = "resnet50",
    rvm_downsample: float = 1.0,
    device_str: str = "auto",
    batch_size: int = 8,
    seed: int = 42,
    overwrite: bool = False,
) -> dict[str, Any]:
    existing = len(_collect_source_pairs(image_dir, alpha_dir, HAGRID_PREFIX))
    if max_images <= 0:
        return {
            "source": dataset_id,
            "split": split,
            "status": "skipped",
            "written": 0,
            "existing": existing,
            "total": existing,
            "scanned": 0,
        }
    if (not overwrite) and existing >= max_images:
        return {
            "source": dataset_id,
            "split": split,
            "status": "cached",
            "written": 0,
            "existing": existing,
            "total": existing,
            "scanned": 0,
        }

    ds, active_dataset_id = _load_hagrid_stream(dataset_id, split=split)
    if hasattr(ds, "shuffle"):
        ds = ds.shuffle(seed=seed, buffer_size=256)

    device = _resolve_device(device_str)
    use_amp = device.type == "cuda"
    amp_dtype = torch.bfloat16 if (use_amp and torch.cuda.is_bf16_supported()) else torch.float16
    step = max(1, batch_size)

    teacher: RVMTeacher | None = None
    written = 0
    scanned = 0
    skipped_portrait = 0
    skipped_coverage = 0
    kept = 0 if overwrite else existing
    t0 = time.perf_counter()

    def _flush_pending(pending: list[Image.Image]) -> None:
        nonlocal kept, written, skipped_coverage
        if not pending or teacher is None or kept >= max_images:
            pending.clear()
            return
        pha_batch = _run_rvm_batch(teacher, pending, device, use_amp, amp_dtype)
        for crop, pha_item in zip(pending, pha_batch):
            if kept >= max_images:
                break
            pha_2d = pha_item[0]
            coverage = float((pha_2d > 0.5).float().mean().item())
            if coverage < min_coverage or coverage > max_coverage:
                skipped_coverage += 1
                continue
            stem = f"{HAGRID_PREFIX}{kept:05d}"
            img_path = image_dir / f"{stem}.jpg"
            alpha_path = alpha_dir / f"{stem}.png"
            if (not overwrite) and img_path.exists() and alpha_path.exists():
                kept += 1
                continue
            alpha_u8 = (pha_2d.cpu().numpy() * 255.0).round().clip(0, 255).astype(np.uint8)
            _atomic_save_image(crop, img_path, "JPEG", quality=92, optimize=True)
            _atomic_save_image(Image.fromarray(alpha_u8, mode="L"), alpha_path, "PNG", compress_level=6)
            kept += 1
            written += 1
            if written % 100 == 0:
                print(
                    f"[prepare_hagrid] RVM saved {kept}/{max_images} "
                    f"(scanned={scanned}, {time.perf_counter() - t0:.1f}s)"
                )
        pending.clear()

    try:
        teacher = RVMTeacher(device=device, backbone=rvm_backbone, downsample_ratio=rvm_downsample)
        pending: list[Image.Image] = []
        with torch.inference_mode():
            for row in ds:
                if kept >= max_images:
                    break
                scanned += 1
                image_val = row.get("image") if isinstance(row, dict) or hasattr(row, "get") else None
                if image_val is None:
                    continue
                try:
                    img = _coerce_pil(image_val)
                except Exception:
                    continue
                if landscape_only and img.width < img.height:
                    skipped_portrait += 1
                    continue
                crop = cover_crop_resize(
                    img.convert("RGB"),
                    height,
                    width,
                    is_mask=False,
                    vertical_bias=0.35,
                )
                pending.append(crop)
                if len(pending) >= step:
                    _flush_pending(pending)
            if kept < max_images and pending:
                _flush_pending(pending)
    finally:
        teacher = None
        _free_torch_memory(device)

    total = len(_collect_source_pairs(image_dir, alpha_dir, HAGRID_PREFIX))
    return {
        "source": active_dataset_id,
        "split": split,
        "status": "ok",
        "device": str(device),
        "rvm_backbone": rvm_backbone,
        "rvm_downsample": rvm_downsample,
        "written": written,
        "total": total,
        "scanned": scanned,
        "skipped_portrait": skipped_portrait,
        "skipped_coverage": skipped_coverage,
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }


def _refine_hagrid_birefnet(
    image_dir: Path,
    alpha_dir: Path,
    *,
    device_str: str = "auto",
    batch_size: int = 2,
    rvm_threshold: float = 0.35,
    dilate_px: int = 12,
    erode_px: int = 4,
    birefnet_id: str = "ZhengPeng7/BiRefNet-matting",
    birefnet_size: int = 1024,
    strict: bool = False,
) -> dict[str, Any]:
    pairs = _collect_source_pairs(image_dir, alpha_dir, HAGRID_PREFIX)
    if not pairs:
        return {"status": "empty", "mode": "none", "processed": 0}

    device = _resolve_device(device_str)
    t0 = time.perf_counter()
    teacher: BiRefNetTeacher | None = None
    try:
        teacher = BiRefNetTeacher(device=device, model_id=birefnet_id, infer_size=birefnet_size)
    except Exception as exc:
        if strict:
            raise RuntimeError(f"Failed to load BiRefNetTeacher: {exc}") from exc
        print(
            f"[prepare_hagrid] warning: BiRefNet unavailable ({exc}); keeping RVM alpha masks.",
            file=sys.stderr,
        )
        return {
            "status": "fallback_rvm_only",
            "mode": "rvm_only",
            "device": str(device),
            "processed": 0,
            "error": str(exc),
            "elapsed_s": round(time.perf_counter() - t0, 2),
        }

    use_amp = device.type == "cuda"
    amp_dtype = torch.bfloat16 if (use_amp and torch.cuda.is_bf16_supported()) else torch.float16
    step = max(1, batch_size)
    processed = 0

    try:
        with torch.inference_mode():
            for start in range(0, len(pairs), step):
                chunk = pairs[start : start + step]
                rgb_tensors: list[torch.Tensor] = []
                rvm_tensors: list[torch.Tensor] = []
                sizes: list[tuple[int, int]] = []
                alpha_paths: list[Path] = []

                for img_path, alpha_path in chunk:
                    with Image.open(img_path) as im:
                        rgb = np.asarray(im.convert("RGB"), dtype=np.float32) / 255.0
                    with Image.open(alpha_path) as ma:
                        rvm_arr = np.asarray(ma.convert("L"), dtype=np.float32) / 255.0
                    h_i, w_i = rgb.shape[:2]
                    sizes.append((h_i, w_i))
                    alpha_paths.append(alpha_path)
                    t_rgb = torch.from_numpy(rgb).permute(2, 0, 1).contiguous()
                    rgb_tensors.append(
                        F.interpolate(
                            t_rgb.unsqueeze(0),
                            size=(teacher.infer_size, teacher.infer_size),
                            mode="bilinear",
                            align_corners=False,
                        ).squeeze(0)
                    )
                    rvm_tensors.append(torch.from_numpy(rvm_arr).unsqueeze(0))

                batch_in = torch.stack(rgb_tensors, dim=0).to(device, dtype=torch.float32)
                batch_in = (batch_in - teacher.mean) / teacher.std
                if use_amp:
                    with torch.autocast(device_type="cuda", dtype=amp_dtype):
                        out = teacher.model(batch_in)
                else:
                    out = teacher.model(batch_in)
                logits = out[-1] if isinstance(out, (list, tuple)) else out
                pha_batch = torch.sigmoid(logits.float())

                for idx, (alpha_path, (h_i, w_i), rvm_t) in enumerate(zip(alpha_paths, sizes, rvm_tensors)):
                    pha_i = F.interpolate(
                        pha_batch[idx : idx + 1],
                        size=(h_i, w_i),
                        mode="bilinear",
                        align_corners=False,
                    ).squeeze(0)
                    refined = combine_rvm_and_birefnet(
                        rvm_t.to(device=device, dtype=torch.float32),
                        pha_i,
                        rvm_threshold=rvm_threshold,
                        dilate_px=dilate_px,
                        erode_px=erode_px,
                    )
                    out_u8 = (refined.squeeze(0).cpu().numpy() * 255.0).round().clip(0, 255).astype(np.uint8)
                    _atomic_save_image(Image.fromarray(out_u8, mode="L"), alpha_path, "PNG", compress_level=6)
                    processed += 1
                    if processed % 100 == 0 or processed == len(pairs):
                        print(
                            f"[prepare_hagrid] BiRefNet refined {processed}/{len(pairs)} "
                            f"({time.perf_counter() - t0:.1f}s)"
                        )
    finally:
        teacher = None
        _free_torch_memory(device)

    return {
        "status": "ok",
        "mode": "birefnet_band",
        "device": str(device),
        "model_id": birefnet_id,
        "rvm_threshold": rvm_threshold,
        "dilate_px": dilate_px,
        "erode_px": erode_px,
        "processed": processed,
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Prepare HaGRID real-webcam hand-gesture dataset with RVM + optional BiRefNet band refinement."
    )
    parser.add_argument("--output-dir", type=Path, default=Path("/content/data/hagrid_hands"))
    parser.add_argument("--dataset-id", default=DEFAULT_DATASET_ID)
    parser.add_argument("--split", choices=["train", "validation", "test"], default="train")
    parser.add_argument("--max-images", type=int, default=1500)
    parser.add_argument("--height", type=int, default=320)
    parser.add_argument("--width", type=int, default=576)
    parser.add_argument(
        "--landscape-only",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Keep only images with width >= height so 16:9 cover crops preserve head and hands (default: True).",
    )
    parser.add_argument("--min-coverage", type=float, default=0.06)
    parser.add_argument("--max-coverage", type=float, default=0.88)
    parser.add_argument("--rvm-backbone", choices=["mobilenetv3", "resnet50"], default="resnet50")
    parser.add_argument("--rvm-downsample", type=float, default=1.0)
    parser.add_argument("--rvm-threshold", type=float, default=0.35)
    parser.add_argument(
        "--refine-birefnet",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Refine saved RVM masks in the boundary band using BiRefNetTeacher (default: True).",
    )
    parser.add_argument("--birefnet-id", default="ZhengPeng7/BiRefNet-matting")
    parser.add_argument("--birefnet-size", type=int, default=1024)
    parser.add_argument("--dilate-px", type=int, default=12)
    parser.add_argument("--erode-px", type=int, default=4)
    parser.add_argument("--device", default="auto", help="Torch device (auto, cuda, mps, cpu).")
    parser.add_argument("--rvm-batch-size", type=int, default=8)
    parser.add_argument("--birefnet-batch-size", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--strict", action="store_true", help="Fail instead of keeping RVM alpha if BiRefNet fails.")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    out_dir: Path = args.output_dir
    image_dir = out_dir / "image"
    alpha_dir = out_dir / "alpha"
    image_dir.mkdir(parents=True, exist_ok=True)
    alpha_dir.mkdir(parents=True, exist_ok=True)

    stage1 = _prepare_hagrid_images(
        image_dir,
        alpha_dir,
        dataset_id=args.dataset_id,
        split=args.split,
        max_images=args.max_images,
        height=args.height,
        width=args.width,
        landscape_only=args.landscape_only,
        min_coverage=args.min_coverage,
        max_coverage=args.max_coverage,
        rvm_backbone=args.rvm_backbone,
        rvm_downsample=args.rvm_downsample,
        device_str=args.device,
        batch_size=args.rvm_batch_size,
        seed=args.seed,
        overwrite=args.overwrite,
    )

    if args.refine_birefnet:
        refinement = _refine_hagrid_birefnet(
            image_dir,
            alpha_dir,
            device_str=args.device,
            batch_size=args.birefnet_batch_size,
            rvm_threshold=args.rvm_threshold,
            dilate_px=args.dilate_px,
            erode_px=args.erode_px,
            birefnet_id=args.birefnet_id,
            birefnet_size=args.birefnet_size,
            strict=args.strict,
        )
    else:
        refinement = {"status": "skipped", "mode": "rvm_only", "processed": 0}

    total_pairs = len(_collect_source_pairs(image_dir, alpha_dir, HAGRID_PREFIX))
    summary: dict[str, Any] = {
        "output_dir": str(out_dir),
        "dataset_id": stage1.get("source", args.dataset_id),
        "split": args.split,
        "height": args.height,
        "width": args.width,
        "landscape_only": args.landscape_only,
        "min_coverage": args.min_coverage,
        "max_coverage": args.max_coverage,
        "rvm_threshold": args.rvm_threshold,
        "dilate_px": args.dilate_px,
        "erode_px": args.erode_px,
        "total_pairs": total_pairs,
        "stage1": stage1,
        "refinement": refinement,
    }
    summary_path = out_dir / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"[prepare_hagrid] done: {total_pairs} pairs saved under {out_dir} (summary: {summary_path})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
