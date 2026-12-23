from __future__ import annotations

import argparse
import json
import math
import sys
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw, ImageFilter

from micromatte.data import IMAGE_EXTENSIONS
from micromatte.distill import BiRefNetTeacher
from micromatte.prepare_data import (
    _atomic_save_image,
    _coerce_pil,
    _load_streaming_dataset,
    cover_crop_resize,
)

REAL_PERSON_TOKENS = frozenset(
    {
        "person",
        "man",
        "woman",
        "child",
        "boy",
        "girl",
        "people",
        "individual",
        "human",
        "baby",
    }
)


def _resolve_device(device_str: str) -> torch.device:
    if device_str == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if hasattr(torch.backends, "mps") and bool(torch.backends.mps.is_available()):
            return torch.device("mps")
        return torch.device("cpu")
    return torch.device(device_str)


def _tokenize_label(value: Any) -> set[str]:
    if value is None:
        return set()
    text = str(value).strip().lower()
    for sep in (",", ";", "/", "(", ")", "-", "_"):
        text = text.replace(sep, " ")
    return {tok for tok in text.split() if tok}


def is_person_object(obj: Mapping[str, Any]) -> bool:
    tokens = _tokenize_label(obj.get("name")) | _tokenize_label(obj.get("raw_name"))
    return bool(tokens & REAL_PERSON_TOKENS)


def is_indoor_ade_scene(row: Mapping[str, Any]) -> bool:
    """Return True if ADE20K row is indoor (in scene or folder) and not outdoor."""
    scenes_raw = row.get("scene") or []
    if isinstance(scenes_raw, (list, tuple)):
        scene_text = " ".join(str(s).strip().lower() for s in scenes_raw)
    else:
        scene_text = str(scenes_raw).strip().lower()
    folder_text = str(row.get("folder") or "").strip().lower()
    combined = f"{scene_text} {folder_text}"
    if "outdoor" in combined:
        return False
    return ("indoor" in scene_text) or ("indoor" in folder_text)


def rasterize_ade_person_mask(row: Mapping[str, Any], image_size: tuple[int, int]) -> Image.Image | None:
    """Build a binary L-mode person mask at original image resolution from ADE20K objects."""
    width, height = image_size
    objects = row.get("objects") or []
    if not isinstance(objects, (list, tuple)):
        return None
    instances = row.get("instances")
    mask = Image.new("L", (width, height), 0)
    draw = ImageDraw.Draw(mask)
    found = False

    for idx, obj in enumerate(objects):
        if not isinstance(obj, Mapping) or not is_person_object(obj):
            continue
        drew_poly = False
        poly = obj.get("polygon")
        if isinstance(poly, Mapping):
            xs = poly.get("x") or []
            ys = poly.get("y") or []
            if len(xs) >= 3 and len(xs) == len(ys):
                points = [(float(x), float(y)) for x, y in zip(xs, ys)]
                draw.polygon(points, fill=255)
                drew_poly = True
                found = True
        if (not drew_poly) and isinstance(instances, (list, tuple)) and idx < len(instances):
            inst_val = instances[idx]
            if inst_val is None:
                continue
            try:
                inst_img = _coerce_pil(inst_val)
            except Exception:
                continue
            if inst_img.size != (width, height):
                inst_img = inst_img.resize((width, height), resample=Image.Resampling.NEAREST)
            inst_arr = np.asarray(inst_img)
            fg = (inst_arr[..., :3] > 0).any(axis=-1) if inst_arr.ndim == 3 else (inst_arr > 0)
            if np.any(fg):
                merged = np.asarray(mask, dtype=np.uint8).copy()
                merged[fg] = 255
                mask = Image.fromarray(merged, mode="L")
                draw = ImageDraw.Draw(mask)
                found = True

    return mask if found else None


def extract_human_parsing_mask(mask_value: Any, image_size: tuple[int, int]) -> Image.Image:
    """Extract binary L-mode foreground mask (class id > 0) from human parsing dataset."""
    mask_img = _coerce_pil(mask_value)
    if mask_img.mode == "P":
        arr = np.asarray(mask_img)
    elif mask_img.mode in ("RGB", "RGBA"):
        arr_rgb = np.asarray(mask_img)
        arr = (arr_rgb[..., :3] > 0).any(axis=-1)
    else:
        arr = np.asarray(mask_img.convert("L"))
    bin_arr = (arr > 0).astype(np.uint8) * 255
    out = Image.fromarray(bin_arr, mode="L")
    if out.size != image_size:
        out = out.resize(image_size, resample=Image.Resampling.NEAREST)
    return out


def person_coverage_fraction(mask: Image.Image) -> float:
    arr = np.asarray(mask.convert("L"), dtype=np.uint8)
    if arr.size == 0:
        return 0.0
    return float(np.count_nonzero(arr > 127)) / float(arr.size)


def person_centered_cover_crop(
    img: Image.Image,
    mask: Image.Image,
    target_h: int,
    target_w: int,
    *,
    head_focus: float = 0.38,
) -> tuple[Image.Image, Image.Image]:
    """Aspect-preserving cover crop centered on the person bbox, biased slightly toward the head."""
    src_w, src_h = img.size
    if mask.size != (src_w, src_h):
        mask = mask.resize((src_w, src_h), resample=Image.Resampling.NEAREST)
    mask_arr = np.asarray(mask.convert("L"), dtype=np.uint8)
    ys, xs = np.nonzero(mask_arr > 0)
    if xs.size == 0 or ys.size == 0:
        return (
            cover_crop_resize(img.convert("RGB"), target_h, target_w, is_mask=False, vertical_bias=0.30),
            cover_crop_resize(mask.convert("L"), target_h, target_w, is_mask=True, vertical_bias=0.30),
        )

    x_min, x_max = float(xs.min()), float(xs.max())
    y_min, y_max = float(ys.min()), float(ys.max())

    scale = max(target_w / float(src_w), target_h / float(src_h))
    scaled_w = max(target_w, int(math.ceil(src_w * scale)))
    scaled_h = max(target_h, int(math.ceil(src_h * scale)))
    scale_x = scaled_w / float(src_w)
    scale_y = scaled_h / float(src_h)

    cx = 0.5 * (x_min + x_max + 1.0) * scale_x
    cy = (y_min + head_focus * (y_max - y_min + 1.0)) * scale_y

    left = int(round(cx - target_w * 0.5))
    top = int(round(cy - target_h * 0.5))

    head_margin = 0.04 * target_h
    y_min_scaled = y_min * scale_y
    if top > y_min_scaled - head_margin:
        top = int(math.floor(y_min_scaled - head_margin))

    left = max(0, min(scaled_w - target_w, left))
    top = max(0, min(scaled_h - target_h, top))

    img_resized = img.convert("RGB").resize((scaled_w, scaled_h), resample=Image.Resampling.LANCZOS)
    mask_resized = mask.convert("L").resize((scaled_w, scaled_h), resample=Image.Resampling.BILINEAR)
    box = (left, top, left + target_w, top + target_h)
    return img_resized.crop(box), mask_resized.crop(box)


def refine_mask_with_birefnet_band(
    binary_mask: torch.Tensor,
    birefnet_alpha: torch.Tensor,
    dilate_px: int = 10,
    erode_px: int = 6,
) -> torch.Tensor:
    """Restrict BiRefNet continuous alpha strictly to the boundary band of a binary human mask.

    Pixels strictly outside ``dilate_px`` of ``binary_mask`` are forced to ``0.0`` and pixels
    strictly inside ``erode_px`` are forced to ``1.0``.
    """
    orig_ndim = birefnet_alpha.ndim
    if orig_ndim == 2:
        alpha_4d = birefnet_alpha.unsqueeze(0).unsqueeze(0)
        mask_4d = binary_mask.unsqueeze(0).unsqueeze(0)
    elif orig_ndim == 3:
        alpha_4d = birefnet_alpha.unsqueeze(0)
        mask_4d = binary_mask.unsqueeze(0)
    elif orig_ndim == 4:
        alpha_4d = birefnet_alpha
        mask_4d = binary_mask
    else:
        raise ValueError(f"Expected 2D, 3D, or 4D tensors, got shape {tuple(birefnet_alpha.shape)}")

    if mask_4d.shape != alpha_4d.shape:
        raise ValueError(
            f"Shape mismatch: binary_mask {tuple(binary_mask.shape)} vs birefnet_alpha {tuple(birefnet_alpha.shape)}"
        )

    if not alpha_4d.is_floating_point():
        alpha_4d = alpha_4d.to(dtype=torch.float32)
    mask_bin = (mask_4d.to(device=alpha_4d.device, dtype=alpha_4d.dtype) > 0.5).to(dtype=alpha_4d.dtype)

    dilated = (
        F.max_pool2d(mask_bin, 2 * dilate_px + 1, stride=1, padding=dilate_px)
        if dilate_px > 0
        else mask_bin
    )
    eroded = (
        -F.max_pool2d(-mask_bin, 2 * erode_px + 1, stride=1, padding=erode_px)
        if erode_px > 0
        else mask_bin
    )
    refined = torch.where(
        eroded > 0.5,
        torch.ones_like(alpha_4d),
        torch.where(dilated > 0.5, alpha_4d.clamp(0.0, 1.0), torch.zeros_like(alpha_4d)),
    )

    if orig_ndim == 2:
        return refined.squeeze(0).squeeze(0)
    if orig_ndim == 3:
        return refined.squeeze(0)
    return refined


def _save_real_pair(
    image_dir: Path,
    alpha_dir: Path,
    stem: str,
    img: Image.Image,
    mask: Image.Image,
    target_h: int,
    target_w: int,
    *,
    overwrite: bool = False,
) -> bool:
    img_path = image_dir / f"{stem}.jpg"
    alpha_path = alpha_dir / f"{stem}.png"
    if (not overwrite) and img_path.exists() and alpha_path.exists():
        return False
    img_crop, mask_crop = person_centered_cover_crop(img, mask, target_h, target_w)
    _atomic_save_image(img_crop, img_path, "JPEG", quality=92, optimize=True)
    _atomic_save_image(mask_crop, alpha_path, "PNG", compress_level=6)
    return True


def _collect_source_pairs(image_dir: Path, alpha_dir: Path, prefix: str) -> list[tuple[Path, Path]]:
    if not image_dir.is_dir() or not alpha_dir.is_dir():
        return []
    pairs: list[tuple[Path, Path]] = []
    for img_path in sorted(image_dir.iterdir()):
        if not img_path.is_file() or img_path.suffix.lower() not in IMAGE_EXTENSIONS:
            continue
        if not img_path.stem.startswith(prefix):
            continue
        alpha_path = alpha_dir / f"{img_path.stem}.png"
        if alpha_path.is_file():
            pairs.append((img_path, alpha_path))
    return pairs


def _prepare_ade_person(
    image_dir: Path,
    alpha_dir: Path,
    max_items: int,
    height: int,
    width: int,
    *,
    overwrite: bool = False,
) -> dict[str, Any]:
    existing = len(_collect_source_pairs(image_dir, alpha_dir, "ade_"))
    if max_items <= 0:
        return {"source": "1aurent/ADE20K", "status": "skipped", "written": 0, "existing": existing, "scanned": 0}
    if (not overwrite) and existing >= max_items:
        return {"source": "1aurent/ADE20K", "status": "cached", "written": 0, "existing": existing, "scanned": 0}

    ds = _load_streaming_dataset("1aurent/ADE20K", split="train")
    if hasattr(ds, "shuffle"):
        ds = ds.shuffle(seed=42, buffer_size=256)
    written = 0
    scanned = 0
    kept = 0 if overwrite else existing
    t0 = time.perf_counter()

    for row in ds:
        if kept >= max_items:
            break
        scanned += 1
        if not is_indoor_ade_scene(row):
            continue
        image_val = row.get("image")
        if image_val is None:
            continue
        try:
            img = _coerce_pil(image_val).convert("RGB")
        except Exception:
            continue
        mask = rasterize_ade_person_mask(row, img.size)
        if mask is None:
            continue
        cov = person_coverage_fraction(mask)
        if cov < 0.04 or cov > 0.88:
            continue

        stem = f"ade_{kept:05d}"
        if _save_real_pair(image_dir, alpha_dir, stem, img, mask, height, width, overwrite=overwrite):
            written += 1
            if written % 100 == 0:
                print(
                    f"[prepare_real_rooms] ADE20K saved {kept + 1}/{max_items} "
                    f"(scanned={scanned}, {time.perf_counter() - t0:.1f}s)"
                )
        kept += 1

    total = len(_collect_source_pairs(image_dir, alpha_dir, "ade_"))
    return {
        "source": "1aurent/ADE20K",
        "status": "ok",
        "written": written,
        "total": total,
        "scanned": scanned,
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }


def _prepare_human_parsing(
    image_dir: Path,
    alpha_dir: Path,
    max_items: int,
    height: int,
    width: int,
    *,
    overwrite: bool = False,
) -> dict[str, Any]:
    existing = len(_collect_source_pairs(image_dir, alpha_dir, "hp_"))
    if max_items <= 0:
        return {
            "source": "mattmdjaga/human_parsing_dataset",
            "status": "skipped",
            "written": 0,
            "existing": existing,
            "scanned": 0,
        }
    if (not overwrite) and existing >= max_items:
        return {
            "source": "mattmdjaga/human_parsing_dataset",
            "status": "cached",
            "written": 0,
            "existing": existing,
            "scanned": 0,
        }

    ds = _load_streaming_dataset("mattmdjaga/human_parsing_dataset", split="train")
    if hasattr(ds, "shuffle"):
        ds = ds.shuffle(seed=42, buffer_size=256)
    written = 0
    scanned = 0
    kept = 0 if overwrite else existing
    t0 = time.perf_counter()

    for row in ds:
        if kept >= max_items:
            break
        scanned += 1
        image_val = row.get("image")
        mask_val = row.get("mask")
        if image_val is None or mask_val is None:
            continue
        try:
            img = _coerce_pil(image_val).convert("RGB")
            mask = extract_human_parsing_mask(mask_val, img.size)
        except Exception:
            continue
        cov = person_coverage_fraction(mask)
        if cov < 0.05 or cov > 0.88:
            continue

        stem = f"hp_{kept:05d}"
        if _save_real_pair(image_dir, alpha_dir, stem, img, mask, height, width, overwrite=overwrite):
            written += 1
            if written % 100 == 0:
                print(
                    f"[prepare_real_rooms] human_parsing saved {kept + 1}/{max_items} "
                    f"(scanned={scanned}, {time.perf_counter() - t0:.1f}s)"
                )
        kept += 1

    total = len(_collect_source_pairs(image_dir, alpha_dir, "hp_"))
    return {
        "source": "mattmdjaga/human_parsing_dataset",
        "status": "ok",
        "written": written,
        "total": total,
        "scanned": scanned,
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }


def _refine_saved_pairs(
    image_dir: Path,
    alpha_dir: Path,
    *,
    device_str: str = "auto",
    batch_size: int = 8,
    dilate_px: int = 10,
    erode_px: int = 6,
    birefnet_id: str = "ZhengPeng7/BiRefNet-matting",
    birefnet_size: int = 1024,
    strict: bool = False,
) -> dict[str, Any]:
    pairs: list[tuple[Path, Path]] = []
    if image_dir.is_dir() and alpha_dir.is_dir():
        for img_path in sorted(image_dir.iterdir()):
            if not img_path.is_file() or img_path.suffix.lower() not in IMAGE_EXTENSIONS:
                continue
            alpha_path = alpha_dir / f"{img_path.stem}.png"
            if alpha_path.is_file():
                pairs.append((img_path, alpha_path))

    if not pairs:
        return {"status": "empty", "mode": "none", "processed": 0}

    device = _resolve_device(device_str)
    teacher: BiRefNetTeacher | None = None
    try:
        teacher = BiRefNetTeacher(device=device, model_id=birefnet_id, infer_size=birefnet_size)
    except Exception as exc:
        if strict:
            raise RuntimeError(f"Failed to load BiRefNetTeacher: {exc}") from exc
        print(
            f"[prepare_real_rooms] warning: BiRefNet unavailable ({exc}); "
            "falling back to antialiased binary masks.",
            file=sys.stderr,
        )

    t0 = time.perf_counter()
    processed = 0
    step = max(1, batch_size)

    if teacher is None:
        for img_path, alpha_path in pairs:
            with Image.open(alpha_path) as m_img:
                m_l = m_img.convert("L")
                m_arr = np.asarray(m_l, dtype=np.float32) / 255.0
                blurred = np.asarray(m_l.filter(ImageFilter.GaussianBlur(radius=0.8)), dtype=np.float32) / 255.0
            refined = refine_mask_with_birefnet_band(
                torch.from_numpy(m_arr),
                torch.from_numpy(blurred),
                dilate_px=2,
                erode_px=2,
            )
            out_u8 = (refined.numpy() * 255.0).round().clip(0, 255).astype(np.uint8)
            _atomic_save_image(Image.fromarray(out_u8, mode="L"), alpha_path, "PNG", compress_level=6)
            processed += 1
            if processed % 100 == 0 or processed == len(pairs):
                print(
                    f"[prepare_real_rooms] antialiased fallback {processed}/{len(pairs)} "
                    f"({time.perf_counter() - t0:.1f}s)"
                )
        return {
            "status": "fallback_antialiased",
            "mode": "antialiased_binary",
            "device": str(device),
            "processed": processed,
            "elapsed_s": round(time.perf_counter() - t0, 2),
        }

    use_amp = device.type == "cuda"
    amp_dtype = torch.bfloat16 if (use_amp and torch.cuda.is_bf16_supported()) else torch.float16

    with torch.inference_mode():
        for start in range(0, len(pairs), step):
            chunk = pairs[start : start + step]
            rgb_tensors: list[torch.Tensor] = []
            mask_tensors: list[torch.Tensor] = []
            sizes: list[tuple[int, int]] = []
            alpha_paths: list[Path] = []

            for img_path, alpha_path in chunk:
                with Image.open(img_path) as im:
                    rgb = np.asarray(im.convert("RGB"), dtype=np.float32) / 255.0
                with Image.open(alpha_path) as ma:
                    m_arr = np.asarray(ma.convert("L"), dtype=np.float32) / 255.0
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
                mask_tensors.append(torch.from_numpy(m_arr).unsqueeze(0))

            batch_in = torch.stack(rgb_tensors, dim=0).to(device, dtype=torch.float32)
            batch_in = (batch_in - teacher.mean) / teacher.std
            if use_amp:
                with torch.autocast(device_type="cuda", dtype=amp_dtype):
                    out = teacher.model(batch_in)
            else:
                out = teacher.model(batch_in)
            logits = out[-1] if isinstance(out, (list, tuple)) else out
            pha_batch = torch.sigmoid(logits.float())

            for idx, (alpha_path, (h_i, w_i), mask_t) in enumerate(zip(alpha_paths, sizes, mask_tensors)):
                pha_i = F.interpolate(
                    pha_batch[idx : idx + 1],
                    size=(h_i, w_i),
                    mode="bilinear",
                    align_corners=False,
                ).squeeze(0)
                mask_gpu = mask_t.to(device=device, dtype=torch.float32)
                refined = refine_mask_with_birefnet_band(
                    mask_gpu, pha_i, dilate_px=dilate_px, erode_px=erode_px
                )
                out_u8 = (refined.squeeze(0).cpu().numpy() * 255.0).round().clip(0, 255).astype(np.uint8)
                _atomic_save_image(Image.fromarray(out_u8, mode="L"), alpha_path, "PNG", compress_level=6)
                processed += 1
                if processed % 100 == 0 or processed == len(pairs):
                    print(
                        f"[prepare_real_rooms] BiRefNet refined {processed}/{len(pairs)} "
                        f"({time.perf_counter() - t0:.1f}s)"
                    )

    return {
        "status": "ok",
        "mode": "birefnet_band",
        "device": str(device),
        "model_id": birefnet_id,
        "dilate_px": dilate_px,
        "erode_px": erode_px,
        "processed": processed,
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Prepare real non-composited in-room person dataset with optional BiRefNet band refinement."
    )
    parser.add_argument("--output-dir", type=Path, default=Path("/content/data/real_rooms"))
    parser.add_argument("--height", type=int, default=320)
    parser.add_argument("--width", type=int, default=576)
    parser.add_argument("--max-ade-person", type=int, default=1500)
    parser.add_argument("--max-human-parse", type=int, default=2000)
    parser.add_argument(
        "--refine-birefnet",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Refine saved binary masks in the boundary band using BiRefNetTeacher (default: True).",
    )
    parser.add_argument("--device", default="auto", help="Torch device (auto, cuda, mps, cpu).")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--dilate-px", type=int, default=10)
    parser.add_argument("--erode-px", type=int, default=6)
    parser.add_argument("--birefnet-id", default="ZhengPeng7/BiRefNet-matting")
    parser.add_argument("--birefnet-size", type=int, default=1024)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--strict", action="store_true", help="Fail instead of falling back if BiRefNet fails.")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    out_dir: Path = args.output_dir
    image_dir = out_dir / "image"
    alpha_dir = out_dir / "alpha"
    image_dir.mkdir(parents=True, exist_ok=True)
    alpha_dir.mkdir(parents=True, exist_ok=True)

    ade_res = _prepare_ade_person(
        image_dir,
        alpha_dir,
        args.max_ade_person,
        args.height,
        args.width,
        overwrite=args.overwrite,
    )
    hp_res = _prepare_human_parsing(
        image_dir,
        alpha_dir,
        args.max_human_parse,
        args.height,
        args.width,
        overwrite=args.overwrite,
    )

    if args.refine_birefnet:
        refine_res = _refine_saved_pairs(
            image_dir,
            alpha_dir,
            device_str=args.device,
            batch_size=args.batch_size,
            dilate_px=args.dilate_px,
            erode_px=args.erode_px,
            birefnet_id=args.birefnet_id,
            birefnet_size=args.birefnet_size,
            strict=args.strict,
        )
    else:
        refine_res = {"status": "skipped", "mode": "raw_binary", "processed": 0}

    total_pairs = len(_collect_source_pairs(image_dir, alpha_dir, ""))
    summary: dict[str, Any] = {
        "output_dir": str(out_dir),
        "height": args.height,
        "width": args.width,
        "total_pairs": total_pairs,
        "sources": [ade_res, hp_res],
        "refinement": refine_res,
    }
    summary_path = out_dir / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"[prepare_real_rooms] done: {total_pairs} pairs saved under {out_dir} (summary: {summary_path})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
