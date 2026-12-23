from __future__ import annotations

import argparse
import importlib.util
import io
import json
import math
import os
import random
import sys
import time
import urllib.error
import urllib.request
import zipfile
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Literal

import numpy as np
from PIL import Image

from micromatte.data import IMAGE_EXTENSIONS, VIDEO_EXTENSIONS

PresetName = Literal["fast", "full"]
SourceCategory = Literal["portraits", "backgrounds", "webcam"]
SourceKind = Literal["hf_stream", "hf_zip", "hf_mp4_tree"]

PERSON_OBJECT_TOKENS = frozenset(
    {
        "person",
        "people",
        "man",
        "men",
        "woman",
        "women",
        "child",
        "children",
        "boy",
        "boys",
        "girl",
        "girls",
        "baby",
        "babies",
        "pedestrian",
        "human",
        "crowd",
        "individual",
        "face",
    }
)


@dataclass(frozen=True)
class SourceSpec:
    name: str
    category: SourceCategory
    kind: SourceKind
    repo_id: str
    license: str
    description: str
    split: str = "train"
    columns: dict[str, str] = field(default_factory=dict)
    alpha_is_list: bool = False
    filter_mode: str = ""
    zip_filename: str = ""
    url: str = ""
    tree_path: str = ""
    fast_limit: int = 0
    full_limit: int = 0
    est_bytes_per_item: int = 0


# All repos/URLs verified live via HuggingFace API (gated=False, HTTP 200 without auth).
PORTRAIT_SOURCES: tuple[SourceSpec, ...] = (
    SourceSpec(
        name="p3m_10k_np",
        category="portraits",
        kind="hf_stream",
        repo_id="nobg/P3M-10K",
        split="P3M_500_NP",
        columns={"image": "image", "alpha": "mask"},
        license="MIT",
        description="P3M-10K unblurred real human portraits with continuous alpha mattes.",
        fast_limit=500,
        full_limit=500,
        est_bytes_per_item=165_000,
    ),
    SourceSpec(
        name="p3m_10k",
        category="portraits",
        kind="hf_stream",
        repo_id="nobg/P3M-10K",
        split="train",
        columns={"image": "image", "alpha": "mask"},
        license="MIT",
        description="P3M-10K portrait matting training split with continuous alpha mattes.",
        fast_limit=1200,
        full_limit=9421,
        est_bytes_per_item=165_000,
    ),
    SourceSpec(
        name="him_2k_natural",
        category="portraits",
        kind="hf_stream",
        repo_id="nobg/HIM-2K",
        split="natural",
        columns={"image": "image", "alpha": "mask"},
        alpha_is_list=True,
        license="CC-BY-NC-4.0",
        description="HIM-2K natural human photos with per-instance continuous alpha mattes (merged via max).",
        fast_limit=200,
        full_limit=320,
        est_bytes_per_item=175_000,
    ),
    SourceSpec(
        name="ppm_100",
        category="portraits",
        kind="hf_zip",
        repo_id="realdream-ai/ppm-matting",
        zip_filename="PPM-100.zip",
        url="https://huggingface.co/datasets/realdream-ai/ppm-matting/resolve/main/PPM-100.zip",
        license="research",
        description="PPM-100 photographic portrait matting benchmark (100 crisp human photos + alpha mattes).",
        fast_limit=100,
        full_limit=100,
        est_bytes_per_item=180_000,
    ),
    SourceSpec(
        name="humans_rgba",
        category="portraits",
        kind="hf_stream",
        repo_id="nobg/humans-rgba",
        split="train",
        columns={"rgba": "rgba"},
        license="Apache-2.0",
        description="Synthetic human RGBA proxy pairs (auto-split into RGB fg and grayscale alpha).",
        fast_limit=0,
        full_limit=1500,
        est_bytes_per_item=155_000,
    ),
)

BACKGROUND_SOURCES: tuple[SourceSpec, ...] = (
    SourceSpec(
        name="bg20k",
        category="backgrounds",
        kind="hf_stream",
        repo_id="unography/BG-20k-800px",
        split="train",
        columns={"image": "image"},
        license="research",
        description="BG-20k non-salient background images pre-resized to 800px (3 compact parquet shards).",
        fast_limit=1200,
        full_limit=3500,
        est_bytes_per_item=28_000,
    ),
    SourceSpec(
        name="ade20k_indoor",
        category="backgrounds",
        kind="hf_stream",
        repo_id="1aurent/ADE20K",
        split="train",
        columns={"image": "image", "scene": "scene", "objects": "objects"},
        filter_mode="indoor_no_person",
        license="BSD-3-Clause",
        description="ADE20K indoor rooms, offices, walls, lamps, and windows filtered to exclude people.",
        fast_limit=800,
        full_limit=2000,
        est_bytes_per_item=28_000,
    ),
)

WEBCAM_SOURCES: tuple[SourceSpec, ...] = (
    SourceSpec(
        name="celebv_hq_head_talk",
        category="webcam",
        kind="hf_mp4_tree",
        repo_id="saeed-5959/celebv_hq_head_talking",
        tree_path="head_talk",
        url="https://huggingface.co/datasets/saeed-5959/celebv_hq_head_talking/resolve/main",
        license="research",
        description="Individual short talking-head .mp4 clips (~0.5 MB each) streamed directly from HF.",
        fast_limit=40,
        full_limit=160,
        est_bytes_per_item=600_000,
    ),
)

ALL_SOURCES: tuple[SourceSpec, ...] = (*PORTRAIT_SOURCES, *BACKGROUND_SOURCES, *WEBCAM_SOURCES)


def check_environment() -> dict[str, Any]:
    return {
        "packages": {
            "datasets": importlib.util.find_spec("datasets") is not None,
            "huggingface_hub": importlib.util.find_spec("huggingface_hub") is not None,
            "transformers": importlib.util.find_spec("transformers") is not None,
            "pillow": importlib.util.find_spec("PIL") is not None,
            "numpy": importlib.util.find_spec("numpy") is not None,
            "cv2": importlib.util.find_spec("cv2") is not None,
            "imageio": importlib.util.find_spec("imageio") is not None,
        },
        "sources": {
            "portraits": [asdict(s) for s in PORTRAIT_SOURCES],
            "backgrounds": [asdict(s) for s in BACKGROUND_SOURCES],
            "webcam": [asdict(s) for s in WEBCAM_SOURCES],
        },
    }


def cover_crop_resize(
    img: Image.Image,
    target_h: int,
    target_w: int,
    *,
    is_mask: bool = False,
    vertical_bias: float = 0.5,
) -> Image.Image:
    """Resize preserving aspect ratio to cover (target_w, target_h), then crop.

    ``vertical_bias`` controls vertical crop placement: ``0.0`` keeps the top,
    ``0.5`` center-crops, and ``1.0`` keeps the bottom.
    """
    if target_h <= 0 or target_w <= 0:
        raise ValueError(f"Target size must be positive, got ({target_h}, {target_w})")
    src_w, src_h = img.size
    if src_w <= 0 or src_h <= 0:
        raise ValueError(f"Invalid source image size: {img.size}")
    if src_w == target_w and src_h == target_h:
        return img

    scale = max(target_w / float(src_w), target_h / float(src_h))
    scaled_w = max(target_w, int(math.ceil(src_w * scale)))
    scaled_h = max(target_h, int(math.ceil(src_h * scale)))
    resample = Image.Resampling.BILINEAR if is_mask else Image.Resampling.LANCZOS
    resized = img.resize((scaled_w, scaled_h), resample=resample)

    left = max(0, (scaled_w - target_w) // 2)
    bias = min(1.0, max(0.0, float(vertical_bias)))
    top = max(0, min(scaled_h - target_h, int(round((scaled_h - target_h) * bias))))
    return resized.crop((left, top, left + target_w, top + target_h))


def split_rgba_pair(rgba_img: Image.Image) -> tuple[Image.Image, Image.Image]:
    """Split an RGBA image into RGB foreground and 8-bit grayscale alpha matte."""
    rgba = rgba_img.convert("RGBA")
    r, g, b, a = rgba.split()
    return Image.merge("RGB", (r, g, b)), a


def merge_alpha_masks(masks: Sequence[Image.Image]) -> Image.Image:
    """Merge one or more per-instance alpha mattes into a single L-mode matte via max."""
    if not masks:
        raise ValueError("Expected at least one mask image")
    base = masks[0].convert("L")
    merged = np.asarray(base, dtype=np.uint8).copy()
    base_size = base.size
    for extra in masks[1:]:
        m = extra.convert("L")
        if m.size != base_size:
            m = m.resize(base_size, resample=Image.Resampling.BILINEAR)
        np.maximum(merged, np.asarray(m, dtype=np.uint8), out=merged)
    return Image.fromarray(merged, mode="L")


def is_indoor_person_free(row: Mapping[str, Any]) -> bool:
    """Filter ADE20K rows to indoor scenes without person-class objects."""
    scenes_raw = row.get("scene") or []
    scenes = {str(s).strip().lower() for s in scenes_raw} if isinstance(scenes_raw, (list, tuple)) else {str(scenes_raw).lower()}
    if "indoor" not in scenes:
        return False
    objects = row.get("objects") or []
    for obj in objects:
        if not isinstance(obj, Mapping):
            continue
        name = str(obj.get("name", "")).strip().lower()
        tokens = {tok.strip() for tok in name.replace(",", " ").replace(";", " ").split()}
        if tokens & PERSON_OBJECT_TOKENS:
            return False
    return True


def _coerce_pil(value: Any) -> Image.Image:
    if isinstance(value, Image.Image):
        return value
    if isinstance(value, Mapping):
        if value.get("bytes") is not None:
            return Image.open(io.BytesIO(value["bytes"]))
        if value.get("path"):
            return Image.open(value["path"])
    raise TypeError(f"Unsupported image payload type: {type(value).__name__}")


def _atomic_save_image(img: Image.Image, path: Path, fmt: str, **save_kwargs: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    img.save(tmp_path, format=fmt, **save_kwargs)
    os.replace(tmp_path, path)


def save_portrait_pair(
    fg_dir: Path,
    alpha_dir: Path,
    stem: str,
    fg_img: Image.Image,
    alpha_img: Image.Image,
    target_h: int,
    target_w: int,
    *,
    vertical_bias: float = 0.20,
    overwrite: bool = False,
) -> bool:
    """Write resized RGB foreground and L alpha PNGs. Returns True if newly written."""
    fg_path = fg_dir / f"{stem}.png"
    alpha_path = alpha_dir / f"{stem}.png"
    if (not overwrite) and fg_path.exists() and alpha_path.exists():
        return False

    fg_out = cover_crop_resize(
        fg_img.convert("RGB"), target_h, target_w, is_mask=False, vertical_bias=vertical_bias
    )
    alpha_out = cover_crop_resize(
        alpha_img.convert("L"), target_h, target_w, is_mask=True, vertical_bias=vertical_bias
    )
    _atomic_save_image(fg_out, fg_path, "PNG", compress_level=6)
    _atomic_save_image(alpha_out, alpha_path, "PNG", compress_level=6)
    return True


def save_background_image(
    bg_dir: Path,
    stem: str,
    img: Image.Image,
    target_h: int,
    target_w: int,
    *,
    quality: int = 92,
    overwrite: bool = False,
) -> bool:
    """Write resized RGB background JPEG. Returns True if newly written."""
    bg_path = bg_dir / f"{stem}.jpg"
    if (not overwrite) and bg_path.exists():
        return False

    bg_out = cover_crop_resize(img.convert("RGB"), target_h, target_w, is_mask=False)
    _atomic_save_image(bg_out, bg_path, "JPEG", quality=quality, optimize=True)
    return True


def _source_limit(spec: SourceSpec, preset: PresetName) -> int:
    return spec.fast_limit if preset == "fast" else spec.full_limit


def _allocate_limits(
    specs: Sequence[SourceSpec],
    preset: PresetName,
    override_total: int | None,
) -> dict[str, int]:
    limits = {s.name: _source_limit(s, preset) for s in specs}
    if override_total is None:
        return limits
    remaining = max(0, override_total)
    allocated: dict[str, int] = {}
    for s in specs:
        base = limits[s.name]
        if base <= 0 or remaining <= 0:
            allocated[s.name] = 0
            continue
        take = min(base, remaining)
        allocated[s.name] = take
        remaining -= take
    return allocated


def build_plan(
    output_dir: Path,
    preset: PresetName,
    height: int,
    width: int,
    *,
    max_portraits: int | None = None,
    max_backgrounds: int | None = None,
    max_webcam_clips: int | None = None,
    skip_portraits: bool = False,
    skip_backgrounds: bool = False,
    skip_webcam: bool = False,
) -> dict[str, Any]:
    p_limits = {} if skip_portraits else _allocate_limits(PORTRAIT_SOURCES, preset, max_portraits)
    b_limits = {} if skip_backgrounds else _allocate_limits(BACKGROUND_SOURCES, preset, max_backgrounds)
    w_limits = {} if skip_webcam else _allocate_limits(WEBCAM_SOURCES, preset, max_webcam_clips)

    plan_items: list[dict[str, Any]] = []
    est_bytes = 0
    for spec in ALL_SOURCES:
        limit = p_limits.get(spec.name, b_limits.get(spec.name, w_limits.get(spec.name, 0)))
        if limit <= 0:
            continue
        est = limit * spec.est_bytes_per_item
        est_bytes += est
        plan_items.append(
            {
                "name": spec.name,
                "category": spec.category,
                "kind": spec.kind,
                "repo_id": spec.repo_id,
                "split": spec.split,
                "columns": spec.columns,
                "alpha_is_list": spec.alpha_is_list,
                "filter_mode": spec.filter_mode,
                "license": spec.license,
                "target_count": limit,
                "estimated_mb": round(est / (1024 * 1024), 1),
            }
        )

    return {
        "output_dir": str(output_dir),
        "preset": preset,
        "height": height,
        "width": width,
        "totals": {
            "portraits": sum(i["target_count"] for i in plan_items if i["category"] == "portraits"),
            "backgrounds": sum(i["target_count"] for i in plan_items if i["category"] == "backgrounds"),
            "webcam_clips": sum(i["target_count"] for i in plan_items if i["category"] == "webcam"),
            "estimated_mb": round(est_bytes / (1024 * 1024), 1),
        },
        "sources": plan_items,
    }


def _http_get_bytes(url: str, timeout: int = 60, retries: int = 3) -> bytes:
    last_exc: Exception | None = None
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "micromatte-prepare-data/1.0"})
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return resp.read()
        except Exception as exc:
            last_exc = exc
            if attempt + 1 < retries:
                time.sleep(1.5 * (attempt + 1))
    assert last_exc is not None
    raise last_exc


def _count_existing_pairs(fg_dir: Path, alpha_dir: Path) -> int:
    if not fg_dir.is_dir() or not alpha_dir.is_dir():
        return 0
    alpha_stems = {p.stem for p in alpha_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS}
    return sum(
        1
        for p in fg_dir.iterdir()
        if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS and p.stem in alpha_stems
    )


def _count_existing_images(bg_dir: Path) -> int:
    if not bg_dir.is_dir():
        return 0
    return sum(1 for p in bg_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS)


def _load_streaming_dataset(repo_id: str, split: str, retries: int = 3) -> Any:
    try:
        from datasets import load_dataset  # type: ignore[import-not-found]
    except ImportError as exc:
        raise ImportError(
            "Streaming HuggingFace datasets requires `datasets` (`pip install -e '.[train]'`)."
        ) from exc

    last_exc: Exception | None = None
    for attempt in range(retries):
        try:
            return load_dataset(repo_id, split=split, streaming=True)
        except Exception as exc:
            last_exc = exc
            if attempt + 1 < retries:
                time.sleep(2.0 * (attempt + 1))
    assert last_exc is not None
    raise last_exc


def _prepare_portrait_stream(
    spec: SourceSpec,
    out_root: Path,
    limit: int,
    height: int,
    width: int,
    *,
    retries: int,
) -> dict[str, Any]:
    fg_dir = out_root / "fg"
    alpha_dir = out_root / "alpha"
    fg_dir.mkdir(parents=True, exist_ok=True)
    alpha_dir.mkdir(parents=True, exist_ok=True)

    existing = _count_existing_pairs(fg_dir, alpha_dir)
    if existing >= limit:
        return {"name": spec.name, "status": "skipped_existing", "existing": existing, "written": 0, "total": existing}

    ds = _load_streaming_dataset(spec.repo_id, spec.split, retries=retries)
    written = 0
    errors = 0
    rgba_col = spec.columns.get("rgba")
    img_col = spec.columns.get("image")
    alpha_col = spec.columns.get("alpha")

    for idx, row in enumerate(ds):
        total_now = existing + written
        if total_now >= limit:
            break
        stem = f"{spec.name}_{idx:06d}"
        if (fg_dir / f"{stem}.png").exists() and (alpha_dir / f"{stem}.png").exists():
            continue
        try:
            if rgba_col:
                rgba_img = _coerce_pil(row[rgba_col])
                fg_img, alpha_img = split_rgba_pair(rgba_img)
            else:
                assert img_col and alpha_col
                raw_fg = _coerce_pil(row[img_col])
                raw_alpha = row[alpha_col]
                if raw_fg.mode == "RGBA" and raw_alpha is None:
                    fg_img, alpha_img = split_rgba_pair(raw_fg)
                elif spec.alpha_is_list or isinstance(raw_alpha, (list, tuple)):
                    masks = [_coerce_pil(m) for m in raw_alpha]
                    fg_img, alpha_img = raw_fg, merge_alpha_masks(masks)
                else:
                    fg_img, alpha_img = raw_fg, _coerce_pil(raw_alpha)

            if save_portrait_pair(fg_dir, alpha_dir, stem, fg_img, alpha_img, height, width):
                written += 1
        except Exception as exc:
            errors += 1
            if errors <= 3:
                print(f"[prepare_data] warning ({spec.name} row {idx}): {exc}", file=sys.stderr)
            continue

        if written > 0 and written % 100 == 0:
            print(f"[prepare_data] {spec.name}: {existing + written}/{limit} portraits")

    total = _count_existing_pairs(fg_dir, alpha_dir)
    return {
        "name": spec.name,
        "status": "ok",
        "existing": existing,
        "written": written,
        "errors": errors,
        "total": total,
    }


def _extract_ppm100_zip(
    zip_bytes: bytes,
    out_root: Path,
    limit: int,
    height: int,
    width: int,
    *,
    name_prefix: str = "ppm_100",
) -> int:
    fg_dir = out_root / "fg"
    alpha_dir = out_root / "alpha"
    fg_dir.mkdir(parents=True, exist_ok=True)
    alpha_dir.mkdir(parents=True, exist_ok=True)

    written = 0
    with zipfile.ZipFile(io.BytesIO(zip_bytes)) as zf:
        names = zf.namelist()
        fg_by_key: dict[str, str] = {}
        alpha_by_key: dict[str, str] = {}
        for n in names:
            if n.endswith("/") or "__MACOSX" in n or ".ipynb_checkpoints" in n:
                continue
            p = Path(n)
            if p.suffix.lower() not in IMAGE_EXTENSIONS:
                continue
            parent_name = p.parent.name.lower()
            split_name = p.parent.parent.name.lower() if p.parent.parent else ""
            key = f"{split_name}_{p.stem}" if split_name in {"train", "val", "test"} else p.stem
            if parent_name in {"fg", "fgr", "image", "images"}:
                fg_by_key[key] = n
            elif parent_name in {"alpha", "pha", "mask", "masks", "matte"}:
                alpha_by_key[key] = n

        for key in sorted(fg_by_key.keys()):
            if written >= limit:
                break
            alpha_entry = alpha_by_key.get(key)
            if alpha_entry is None:
                continue
            stem = f"{name_prefix}_{key}"
            if (fg_dir / f"{stem}.png").exists() and (alpha_dir / f"{stem}.png").exists():
                continue
            with zf.open(fg_by_key[key]) as f_fg, zf.open(alpha_entry) as f_a:
                fg_img = Image.open(f_fg).convert("RGB")
                alpha_img = Image.open(f_a).convert("L")
                if save_portrait_pair(fg_dir, alpha_dir, stem, fg_img, alpha_img, height, width):
                    written += 1
    return written


def _prepare_portrait_zip(
    spec: SourceSpec,
    out_root: Path,
    limit: int,
    height: int,
    width: int,
    *,
    retries: int,
) -> dict[str, Any]:
    fg_dir = out_root / "fg"
    alpha_dir = out_root / "alpha"
    existing = _count_existing_pairs(fg_dir, alpha_dir)
    if existing >= limit:
        return {"name": spec.name, "status": "skipped_existing", "existing": existing, "written": 0, "total": existing}

    print(f"[prepare_data] downloading {spec.url} ...")
    zip_bytes = _http_get_bytes(spec.url, timeout=180, retries=retries)
    written = _extract_ppm100_zip(zip_bytes, out_root, limit - existing, height, width, name_prefix=spec.name)
    total = _count_existing_pairs(fg_dir, alpha_dir)
    return {"name": spec.name, "status": "ok", "existing": existing, "written": written, "total": total}


def _prepare_background_stream(
    spec: SourceSpec,
    out_root: Path,
    limit: int,
    height: int,
    width: int,
    *,
    retries: int,
) -> dict[str, Any]:
    out_root.mkdir(parents=True, exist_ok=True)
    existing = _count_existing_images(out_root)
    if existing >= limit:
        return {"name": spec.name, "status": "skipped_existing", "existing": existing, "written": 0, "total": existing}

    ds = _load_streaming_dataset(spec.repo_id, spec.split, retries=retries)
    img_col = spec.columns["image"]
    written = 0
    filtered = 0
    errors = 0

    for idx, row in enumerate(ds):
        if existing + written >= limit:
            break
        if spec.filter_mode == "indoor_no_person" and not is_indoor_person_free(row):
            filtered += 1
            continue
        stem = f"{spec.name}_{idx:06d}"
        if (out_root / f"{stem}.jpg").exists():
            continue
        try:
            img = _coerce_pil(row[img_col])
            if save_background_image(out_root, stem, img, height, width):
                written += 1
        except Exception as exc:
            errors += 1
            if errors <= 3:
                print(f"[prepare_data] warning ({spec.name} row {idx}): {exc}", file=sys.stderr)
            continue

        if written > 0 and written % 200 == 0:
            print(f"[prepare_data] {spec.name}: {existing + written}/{limit} backgrounds")

    total = _count_existing_images(out_root)
    return {
        "name": spec.name,
        "status": "ok",
        "existing": existing,
        "written": written,
        "filtered_out": filtered,
        "errors": errors,
        "total": total,
    }


def _list_hf_tree_mp4s(repo_id: str, tree_path: str, limit: int, *, retries: int = 3) -> list[str]:
    paths: list[str] = []
    # Fetch enough candidates deterministically so we can keep compact talking-head clips.
    fetch_count = max(limit * 2, 100)
    url = f"https://huggingface.co/api/datasets/{repo_id}/tree/main/{tree_path}?limit={min(1000, fetch_count)}"
    raw = _http_get_bytes(url, timeout=30, retries=retries)
    entries = json.loads(raw.decode("utf-8"))
    for entry in entries:
        if entry.get("type") != "file":
            continue
        p = str(entry.get("path", ""))
        size = int(entry.get("size", 0) or 0)
        if not p.lower().endswith(".mp4"):
            continue
        if size > 5_000_000:
            continue
        paths.append(p)
        if len(paths) >= limit:
            break
    return paths


def _prepare_webcam_mp4_tree(
    spec: SourceSpec,
    webcam_dir: Path,
    limit: int,
    *,
    retries: int,
) -> dict[str, Any]:
    webcam_dir.mkdir(parents=True, exist_ok=True)
    existing_dl = sorted(webcam_dir.glob(f"{spec.name}_*.mp4"))
    existing = len(existing_dl)
    if existing >= limit:
        return {"name": spec.name, "status": "skipped_existing", "existing": existing, "written": 0, "total": existing}

    rel_paths = _list_hf_tree_mp4s(spec.repo_id, spec.tree_path, limit, retries=retries)
    written = 0
    errors = 0
    for idx, rel in enumerate(rel_paths):
        if existing + written >= limit:
            break
        safe_name = Path(rel).name
        dest = webcam_dir / f"{spec.name}_{idx:04d}_{safe_name}"
        if dest.exists() and dest.stat().st_size > 1024:
            continue
        file_url = f"{spec.url}/{rel}"
        try:
            payload = _http_get_bytes(file_url, timeout=60, retries=retries)
            if len(payload) < 1024:
                raise ValueError(f"Downloaded clip too small ({len(payload)} bytes)")
            tmp = dest.with_suffix(".mp4.tmp")
            tmp.write_bytes(payload)
            os.replace(tmp, dest)
            written += 1
        except Exception as exc:
            errors += 1
            if errors <= 3:
                print(f"[prepare_data] warning ({spec.name} {rel}): {exc}", file=sys.stderr)
            continue

        if written > 0 and written % 10 == 0:
            print(f"[prepare_data] {spec.name}: {existing + written}/{limit} talking-head clips")

    total = len(list(webcam_dir.glob(f"{spec.name}_*.mp4")))
    return {
        "name": spec.name,
        "status": "ok",
        "existing": existing,
        "written": written,
        "errors": errors,
        "total": total,
    }


def _write_mp4_frames(path: Path, frames_rgb: Sequence[np.ndarray], fps: int = 15) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".mp4.tmp")
    try:
        import imageio.v3 as iio  # type: ignore[import-not-found]

        iio.imwrite(str(tmp), np.stack(frames_rgb, axis=0), fps=fps, codec="libx264")
        os.replace(tmp, path)
        return
    except Exception:
        pass

    import cv2  # type: ignore[import-not-found]

    h, w = frames_rgb[0].shape[:2]
    writer = cv2.VideoWriter(str(tmp), cv2.VideoWriter_fourcc(*"mp4v"), float(fps), (w, h))
    if not writer.isOpened():
        raise RuntimeError(f"Could not open video writer for {path}")
    try:
        for fr in frames_rgb:
            writer.write(cv2.cvtColor(fr, cv2.COLOR_RGB2BGR))
    finally:
        writer.release()
    os.replace(tmp, path)


def synthesize_motion_clips(
    fg_roots: Sequence[Path],
    bg_roots: Sequence[Path],
    webcam_dir: Path,
    *,
    num_clips: int = 16,
    num_frames: int = 32,
    height: int = 256,
    width: int = 448,
    seed: int = 42,
) -> int:
    """Create smooth pan/zoom portrait composite .mp4 clips if no real videos are available."""
    fg_pairs: list[tuple[Path, Path]] = []
    for root in fg_roots:
        fg_dir = root / "fg"
        alpha_dir = root / "alpha"
        if not fg_dir.is_dir() or not alpha_dir.is_dir():
            continue
        a_map = {p.stem: p for p in alpha_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS}
        for fp in sorted(fg_dir.iterdir()):
            if fp.is_file() and fp.suffix.lower() in IMAGE_EXTENSIONS and fp.stem in a_map:
                fg_pairs.append((fp, a_map[fp.stem]))

    bgs: list[Path] = []
    for root in bg_roots:
        if not root.is_dir():
            continue
        bgs.extend(sorted(p for p in root.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS))

    if not fg_pairs or not bgs:
        return 0

    rng = random.Random(seed)
    webcam_dir.mkdir(parents=True, exist_ok=True)
    written = 0
    for i in range(num_clips):
        dest = webcam_dir / f"synth_motion_{i:04d}.mp4"
        if dest.exists():
            continue
        fg_path, a_path = fg_pairs[rng.randrange(len(fg_pairs))]
        bg_path = bgs[rng.randrange(len(bgs))]
        fg = np.asarray(cover_crop_resize(Image.open(fg_path).convert("RGB"), height, width, vertical_bias=0.20), dtype=np.float32)
        alpha = np.asarray(cover_crop_resize(Image.open(a_path).convert("L"), height, width, is_mask=True, vertical_bias=0.20), dtype=np.float32)[..., None] / 255.0
        bg = np.asarray(cover_crop_resize(Image.open(bg_path).convert("RGB"), height, width), dtype=np.float32)
        comp = np.clip(alpha * fg + (1.0 - alpha) * bg, 0.0, 255.0).astype(np.uint8)
        base_img = Image.fromarray(comp, mode="RGB")

        max_dx = rng.uniform(0.03, 0.07) * width
        max_dy = rng.uniform(0.01, 0.03) * height
        zoom_amp = rng.uniform(1.04, 1.12)
        phase = rng.uniform(0.0, math.tau)
        frames: list[np.ndarray] = []
        for t in range(num_frames):
            u = t / max(1, num_frames - 1)
            zoom = 1.0 + (zoom_amp - 1.0) * (0.5 - 0.5 * math.cos(u * math.tau))
            cw = max(16, int(round(width / zoom)))
            ch = max(16, int(round(height / zoom)))
            cx = width * 0.5 + math.sin(phase + u * math.tau) * min(max_dx, (width - cw) * 0.45)
            cy = height * 0.5 + math.cos(phase + u * math.tau) * min(max_dy, (height - ch) * 0.45)
            x0 = int(max(0, min(width - cw, round(cx - cw * 0.5))))
            y0 = int(max(0, min(height - ch, round(cy - ch * 0.5))))
            cropped = base_img.crop((x0, y0, x0 + cw, y0 + ch)).resize((width, height), Image.Resampling.BILINEAR)
            frames.append(np.asarray(cropped, dtype=np.uint8))

        _write_mp4_frames(dest, frames, fps=15)
        written += 1
    return written


def _discover_ready_fg_roots(portraits_dir: Path) -> list[str]:
    if not portraits_dir.is_dir():
        return []
    roots: list[str] = []
    for sub in sorted(portraits_dir.iterdir()):
        if not sub.is_dir():
            continue
        if _count_existing_pairs(sub / "fg", sub / "alpha") > 0:
            roots.append(str(sub))
    return roots


def _discover_ready_bg_roots(backgrounds_dir: Path) -> list[str]:
    if not backgrounds_dir.is_dir():
        return []
    roots: list[str] = []
    for sub in sorted(backgrounds_dir.iterdir()):
        if not sub.is_dir():
            continue
        if _count_existing_images(sub) > 0:
            roots.append(str(sub))
    return roots


def _count_videos(directory: Path) -> tuple[int, int]:
    if not directory.is_dir():
        return 0, 0
    total = 0
    user = 0
    managed_prefixes = tuple(f"{s.name}_" for s in WEBCAM_SOURCES) + ("synth_motion_",)
    for p in directory.iterdir():
        if p.is_file() and p.suffix.lower() in VIDEO_EXTENSIONS:
            total += 1
            if not p.name.startswith(managed_prefixes):
                user += 1
    return total, user


def write_dataset_summary(
    output_dir: Path,
    *,
    preset: PresetName,
    height: int,
    width: int,
    source_results: Sequence[dict[str, Any]],
    synthetic_webcam_written: int = 0,
) -> Path:
    portraits_dir = output_dir / "portraits"
    backgrounds_dir = output_dir / "backgrounds"
    webcam_dir = output_dir / "webcam_raw"

    fg_roots = _discover_ready_fg_roots(portraits_dir)
    bg_roots = _discover_ready_bg_roots(backgrounds_dir)
    total_portraits = sum(_count_existing_pairs(Path(r) / "fg", Path(r) / "alpha") for r in fg_roots)
    total_backgrounds = sum(_count_existing_images(Path(r)) for r in bg_roots)
    total_webcam, user_webcam = _count_videos(webcam_dir)

    summary: dict[str, Any] = {
        "output_dir": str(output_dir),
        "preset": preset,
        "height": height,
        "width": width,
        "fg_roots": fg_roots,
        "bg_roots": bg_roots,
        "webcam_raw_dir": str(webcam_dir),
        "counts": {
            "portraits": total_portraits,
            "backgrounds": total_backgrounds,
            "webcam_clips": total_webcam,
            "user_webcam_clips": user_webcam,
            "synthetic_webcam_written": synthetic_webcam_written,
        },
        "sources": list(source_results),
    }
    summary_path = output_dir / "dataset_summary.json"
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary_path


def prepare_datasets(
    output_dir: Path,
    *,
    preset: PresetName = "fast",
    height: int = 256,
    width: int = 448,
    max_portraits: int | None = None,
    max_backgrounds: int | None = None,
    max_webcam_clips: int | None = None,
    skip_portraits: bool = False,
    skip_backgrounds: bool = False,
    skip_webcam: bool = False,
    synthetic_fallback: bool = True,
    retries: int = 3,
    seed: int = 42,
) -> dict[str, Any]:
    portraits_dir = output_dir / "portraits"
    backgrounds_dir = output_dir / "backgrounds"
    webcam_dir = output_dir / "webcam_raw"
    portraits_dir.mkdir(parents=True, exist_ok=True)
    backgrounds_dir.mkdir(parents=True, exist_ok=True)
    webcam_dir.mkdir(parents=True, exist_ok=True)

    results: list[dict[str, Any]] = []

    if not skip_portraits:
        p_limits = _allocate_limits(PORTRAIT_SOURCES, preset, max_portraits)
        for spec in PORTRAIT_SOURCES:
            limit = p_limits.get(spec.name, 0)
            if limit <= 0:
                continue
            target_dir = portraits_dir / spec.name
            try:
                if spec.kind == "hf_zip":
                    res = _prepare_portrait_zip(spec, target_dir, limit, height, width, retries=retries)
                else:
                    res = _prepare_portrait_stream(spec, target_dir, limit, height, width, retries=retries)
            except Exception as exc:
                print(f"[prepare_data] ERROR portrait source {spec.name}: {exc}", file=sys.stderr)
                res = {"name": spec.name, "status": "error", "error": str(exc), "total": 0}
            results.append(res)

    if not skip_backgrounds:
        b_limits = _allocate_limits(BACKGROUND_SOURCES, preset, max_backgrounds)
        for spec in BACKGROUND_SOURCES:
            limit = b_limits.get(spec.name, 0)
            if limit <= 0:
                continue
            target_dir = backgrounds_dir / spec.name
            try:
                res = _prepare_background_stream(spec, target_dir, limit, height, width, retries=retries)
            except Exception as exc:
                print(f"[prepare_data] ERROR background source {spec.name}: {exc}", file=sys.stderr)
                res = {"name": spec.name, "status": "error", "error": str(exc), "total": 0}
            results.append(res)

    synth_written = 0
    if not skip_webcam:
        w_limits = _allocate_limits(WEBCAM_SOURCES, preset, max_webcam_clips)
        for spec in WEBCAM_SOURCES:
            limit = w_limits.get(spec.name, 0)
            if limit <= 0:
                continue
            try:
                res = _prepare_webcam_mp4_tree(spec, webcam_dir, limit, retries=retries)
            except Exception as exc:
                print(f"[prepare_data] ERROR webcam source {spec.name}: {exc}", file=sys.stderr)
                res = {"name": spec.name, "status": "error", "error": str(exc), "total": 0}
            results.append(res)

        total_videos, _ = _count_videos(webcam_dir)
        if total_videos == 0 and synthetic_fallback:
            fg_paths = [Path(p) for p in _discover_ready_fg_roots(portraits_dir)]
            bg_paths = [Path(p) for p in _discover_ready_bg_roots(backgrounds_dir)]
            n_synth = 16 if preset == "fast" else 48
            print(f"[prepare_data] no webcam videos downloaded; synthesizing {n_synth} motion clips...")
            try:
                synth_written = synthesize_motion_clips(
                    fg_paths, bg_paths, webcam_dir, num_clips=n_synth, height=height, width=width, seed=seed
                )
            except Exception as exc:
                print(f"[prepare_data] warning: synthetic clip fallback failed: {exc}", file=sys.stderr)

    summary_path = write_dataset_summary(
        output_dir,
        preset=preset,
        height=height,
        width=width,
        source_results=results,
        synthetic_webcam_written=synth_written,
    )
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    summary["summary_path"] = str(summary_path)
    return summary


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Stream and prepare verified public matting, background, and talking-head datasets for MicroMatte."
    )
    parser.add_argument("--output-dir", type=Path, default=Path("data"), help="Root output dataset directory.")
    parser.add_argument("--preset", choices=["fast", "full"], default="fast", help="Dataset size preset.")
    parser.add_argument("--height", type=int, default=256, help="Output frame height (cover-cropped, no stretch).")
    parser.add_argument("--width", type=int, default=448, help="Output frame width (cover-cropped, no stretch).")
    parser.add_argument("--max-portraits", type=int, default=None, help="Optional cap on total portrait samples.")
    parser.add_argument("--max-backgrounds", type=int, default=None, help="Optional cap on total background samples.")
    parser.add_argument("--max-webcam-clips", type=int, default=None, help="Optional cap on downloaded talking-head clips.")
    parser.add_argument("--skip-portraits", action="store_true")
    parser.add_argument("--skip-backgrounds", action="store_true")
    parser.add_argument("--skip-webcam", action="store_true")
    parser.add_argument("--no-synthetic-fallback", action="store_true", help="Disable synthetic motion clip fallback.")
    parser.add_argument("--retries", type=int, default=3, help="HTTP / dataset load retries per source.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--check", action="store_true", help="Check installed dependencies and print source registry.")
    parser.add_argument("--dry-run", action="store_true", help="Print exact download plan without downloading files.")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    if args.check:
        print(json.dumps(check_environment(), indent=2))
        return 0
    if args.dry_run:
        plan = build_plan(
            args.output_dir,
            args.preset,
            args.height,
            args.width,
            max_portraits=args.max_portraits,
            max_backgrounds=args.max_backgrounds,
            max_webcam_clips=args.max_webcam_clips,
            skip_portraits=args.skip_portraits,
            skip_backgrounds=args.skip_backgrounds,
            skip_webcam=args.skip_webcam,
        )
        print(json.dumps(plan, indent=2))
        return 0

    summary = prepare_datasets(
        args.output_dir,
        preset=args.preset,
        height=args.height,
        width=args.width,
        max_portraits=args.max_portraits,
        max_backgrounds=args.max_backgrounds,
        max_webcam_clips=args.max_webcam_clips,
        skip_portraits=args.skip_portraits,
        skip_backgrounds=args.skip_backgrounds,
        skip_webcam=args.skip_webcam,
        synthetic_fallback=not args.no_synthetic_fallback,
        retries=args.retries,
        seed=args.seed,
    )
    print(json.dumps(summary, indent=2))
    counts = summary["counts"]
    if not args.skip_portraits and counts["portraits"] == 0:
        print("error: zero portraits were prepared.", file=sys.stderr)
        return 1
    if not args.skip_backgrounds and counts["backgrounds"] == 0:
        print("error: zero backgrounds were prepared.", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
