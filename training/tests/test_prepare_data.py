from __future__ import annotations

import io
import json
import zipfile
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from micromatte.data import CompositeMattingDataset
from micromatte.prepare_data import (
    ALL_SOURCES,
    BACKGROUND_SOURCES,
    PORTRAIT_SOURCES,
    WEBCAM_SOURCES,
    _extract_ppm100_zip,
    build_plan,
    cover_crop_resize,
    is_indoor_person_free,
    main as prepare_main,
    merge_alpha_masks,
    save_background_image,
    save_portrait_pair,
    split_rgba_pair,
    write_dataset_summary,
)


def test_source_registry_schema_and_non_empty() -> None:
    assert len(PORTRAIT_SOURCES) >= 2
    assert len(BACKGROUND_SOURCES) >= 1
    assert len(WEBCAM_SOURCES) >= 1

    names = [s.name for s in ALL_SOURCES]
    assert len(names) == len(set(names))

    for spec in ALL_SOURCES:
        assert spec.repo_id and "/" in spec.repo_id
        assert spec.license
        assert spec.description
        assert spec.fast_limit >= 0 and spec.full_limit >= spec.fast_limit
        if spec.kind in {"hf_zip", "hf_mp4_tree"}:
            assert spec.url.startswith("https://")
        elif spec.kind == "hf_stream":
            assert spec.split
            assert spec.columns


def test_cover_crop_resize_preserves_aspect_ratio() -> None:
    # Vertical image with distinct left/right/top/bottom stripes -> verify no squash.
    arr = np.zeros((400, 200, 3), dtype=np.uint8)
    arr[150:250, :, :] = (0, 255, 0)  # horizontal band across middle
    arr[:, 95:105, :] = (255, 0, 0)   # vertical stripe centered
    img = Image.fromarray(arr, mode="RGB")

    out = cover_crop_resize(img, target_h=128, target_w=256)
    assert out.size == (256, 128)
    out_arr = np.asarray(out)

    # Center-covering a 200x400 image into 256x128 scales by 1.28 -> 256x512, then crops y in [192, 320].
    # The green band [150..250] * 1.28 = [192..320] fills the entire cropped frame vertically,
    # whereas stretching would shrink it to only ~25% of frame height.
    green_rows = np.mean(out_arr[:, 10, 1] > 180)
    assert green_rows > 0.9

    # Red vertical stripe should remain centered horizontally (~10px * 1.28 = ~13px wide).
    red_cols = np.sum(out_arr[64, :, 0] > 180)
    assert 8 <= red_cols <= 20


def test_cover_crop_resize_top_bias_keeps_head(tmp_path: Path) -> None:
    # Tall 200x400 portrait with a bright head region near the top [60:140].
    arr = np.zeros((400, 200, 3), dtype=np.uint8)
    arr[60:140, 60:140, :] = (255, 255, 0)
    img = Image.fromarray(arr, mode="RGB")

    # Scaled to 256x512 -> head is y in [77..179]. Center crop takes [192..320] (misses head!).
    center_crop = np.asarray(cover_crop_resize(img, target_h=128, target_w=256, vertical_bias=0.5))
    top_crop = np.asarray(cover_crop_resize(img, target_h=128, target_w=256, vertical_bias=0.20))

    assert np.mean(center_crop[..., 0] > 180) < 0.01
    assert np.mean(top_crop[..., 0] > 180) > 0.15

    # save_portrait_pair defaults to vertical_bias=0.20 so portrait heads stay in frame.
    alpha = Image.fromarray((arr[..., 0] > 128).astype(np.uint8) * 255, mode="L")
    assert save_portrait_pair(tmp_path / "fg", tmp_path / "alpha", "head", img, alpha, 128, 256) is True
    saved_alpha = np.asarray(Image.open(tmp_path / "alpha" / "head.png"))
    assert np.mean(saved_alpha > 128) > 0.15


def test_rgba_splitting_and_composite_dataset_roundtrip(tmp_path: Path) -> None:
    rgba = np.zeros((160, 120, 4), dtype=np.uint8)
    rgba[..., 0] = 200
    rgba[..., 1] = 100
    rgba[..., 2] = 50
    rgba[30:130, 25:95, 3] = 255
    rgba[20:30, 25:95, 3] = 128  # soft edge alpha

    fg_img, alpha_img = split_rgba_pair(Image.fromarray(rgba, mode="RGBA"))
    assert fg_img.mode == "RGB"
    assert alpha_img.mode == "L"
    assert alpha_img.getpixel((50, 25)) == 128

    portrait_root = tmp_path / "portraits" / "rgba_src"
    bg_root = tmp_path / "backgrounds" / "rooms"
    wrote_1 = save_portrait_pair(
        portrait_root / "fg", portrait_root / "alpha", "sample_000", fg_img, alpha_img, 112, 192
    )
    assert wrote_1 is True
    # Resumable skip-if-exists check.
    wrote_2 = save_portrait_pair(
        portrait_root / "fg", portrait_root / "alpha", "sample_000", fg_img, alpha_img, 112, 192
    )
    assert wrote_2 is False

    bg_img = Image.fromarray(np.full((120, 160, 3), 80, dtype=np.uint8), mode="RGB")
    assert save_background_image(bg_root, "bg_000", bg_img, 112, 192) is True
    assert save_background_image(bg_root, "bg_000", bg_img, 112, 192) is False

    # Output directory must load directly in CompositeMattingDataset.
    ds = CompositeMattingDataset(
        fg_roots=[portrait_root],
        bg_roots=[bg_root],
        clip_length=3,
        height=112,
        width=192,
        seed=0,
    )
    assert len(ds) == 1
    sample = ds[0]
    assert sample["frames"].shape == (3, 3, 112, 192)
    assert sample["alphas"].shape == (3, 1, 112, 192)
    soft_px = ((sample["alphas"] > 0.05) & (sample["alphas"] < 0.95)).sum().item()
    assert soft_px > 0

    summary_path = write_dataset_summary(
        tmp_path,
        preset="fast",
        height=112,
        width=192,
        source_results=[{"name": "rgba_src", "status": "ok", "written": 1, "total": 1}],
    )
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    assert summary["fg_roots"] == [str(portrait_root)]
    assert summary["bg_roots"] == [str(bg_root)]
    assert summary["counts"]["portraits"] == 1
    assert summary["counts"]["backgrounds"] == 1


def test_merge_alpha_masks_and_indoor_filter() -> None:
    m1 = np.zeros((32, 32), dtype=np.uint8)
    m1[:16, :] = 120
    m2 = np.zeros((32, 32), dtype=np.uint8)
    m2[12:, :] = 240
    merged = np.asarray(merge_alpha_masks([Image.fromarray(m1), Image.fromarray(m2)]))
    assert merged[4, 0] == 120
    assert merged[14, 0] == 240
    assert merged[24, 0] == 240

    assert is_indoor_person_free({"scene": ["indoor", "office"], "objects": [{"name": "desk"}, {"name": "lamp"}]})
    assert not is_indoor_person_free({"scene": ["outdoor", "street"], "objects": [{"name": "tree"}]})
    assert not is_indoor_person_free({"scene": ["indoor", "office"], "objects": [{"name": "person"}]})
    assert not is_indoor_person_free({"scene": ["indoor", "living_room"], "objects": [{"name": "man, sitting"}]})


def test_extract_ppm100_zip_layout(tmp_path: Path) -> None:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        for split in ("train", "val"):
            fg_buf = io.BytesIO()
            Image.fromarray(np.full((64, 64, 3), 180, dtype=np.uint8)).save(fg_buf, format="JPEG")
            a_buf = io.BytesIO()
            Image.fromarray(np.full((64, 64), 127, dtype=np.uint8), mode="L").save(a_buf, format="JPEG")
            zf.writestr(f"PPM-100/{split}/fg/img1.jpg", fg_buf.getvalue())
            zf.writestr(f"PPM-100/{split}/alpha/img1.jpg", a_buf.getvalue())
        zf.writestr("PPM-100/.ipynb_checkpoints/ignored.jpg", b"junk")

    out_root = tmp_path / "portraits" / "ppm_100"
    written = _extract_ppm100_zip(buf.getvalue(), out_root, limit=10, height=64, width=96)
    assert written == 2
    assert (out_root / "fg" / "ppm_100_train_img1.png").exists()
    assert (out_root / "alpha" / "ppm_100_val_img1.png").exists()


def test_cli_check_and_dry_run(capsys: pytest.CaptureFixture[str], tmp_path: Path) -> None:
    assert prepare_main(["--check"]) == 0
    check_payload = json.loads(capsys.readouterr().out)
    assert "packages" in check_payload
    assert "sources" in check_payload
    assert len(check_payload["sources"]["portraits"]) >= 2

    out_dir = tmp_path / "planned_data"
    assert prepare_main(["--dry-run", "--output-dir", str(out_dir), "--preset", "fast"]) == 0
    dry_payload = json.loads(capsys.readouterr().out)
    assert dry_payload["preset"] == "fast"
    assert dry_payload["totals"]["portraits"] > 0
    assert dry_payload["totals"]["backgrounds"] > 0
    assert dry_payload["totals"]["webcam_clips"] > 0
    assert not out_dir.exists()

    full_plan = build_plan(out_dir, "full", 256, 448)
    assert full_plan["totals"]["portraits"] > dry_payload["totals"]["portraits"]
    assert full_plan["totals"]["backgrounds"] > dry_payload["totals"]["backgrounds"]
