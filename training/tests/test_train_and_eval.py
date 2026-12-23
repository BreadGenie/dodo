from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import torch

from PIL import Image

from micromatte.data import (
    DistilledClipDataset,
    RealSceneMattingDataset,
    SyntheticMattingDataset,
    WebcamDegradation,
    srgb_to_linear,
)
from micromatte.distill import compute_consensus_alpha, save_clip_shard
from micromatte.eval import (
    compute_conn_error,
    compute_dtssd,
    compute_frame_metrics,
    compute_grad_error,
    compute_mad,
    compute_mse,
    compute_sad,
    evaluate_model,
    format_markdown_table,
    run_state_drift_test,
)
from micromatte.fgf import FastGuidedFilter
from micromatte.losses import MattingLossSuite
from micromatte.model import MicroMatte
from micromatte.prepare_hagrid import (
    _prepare_hagrid_images,
    combine_rvm_and_birefnet,
    main as prepare_hagrid_main,
)
from micromatte.prepare_real_rooms import refine_mask_with_birefnet_band
from micromatte.train import TrainConfig, _compute_clip_loss, main as train_main, parse_args


def test_synthetic_matting_dataset_contract_and_motion() -> None:
    ds_a = SyntheticMattingDataset(num_samples=4, clip_length=5, height=112, width=192, seed=7)
    ds_b = SyntheticMattingDataset(num_samples=4, clip_length=5, height=112, width=192, seed=7)
    sample_a = ds_a[1]
    sample_b = ds_b[1]

    assert set(sample_a.keys()) == {"frames", "alphas", "fgs", "bgs", "confidences"}
    assert sample_a["frames"].shape == (5, 3, 112, 192)
    assert sample_a["alphas"].shape == (5, 1, 112, 192)
    assert sample_a["fgs"].shape == (5, 3, 112, 192)
    assert sample_a["bgs"].shape == (5, 3, 112, 192)
    assert sample_a["confidences"].shape == (5, 1, 112, 192)

    for tensor in sample_a.values():
        assert tensor.dtype == torch.float32
        assert torch.isfinite(tensor).all()
        assert tensor.min().item() >= 0.0
        assert tensor.max().item() <= 1.0

    assert torch.allclose(sample_a["frames"], sample_b["frames"])
    assert torch.allclose(sample_a["alphas"], sample_b["alphas"])

    # Subject and wispy hair strands should animate across frames and contain soft alpha transitions.
    frame_delta = (sample_a["alphas"][-1] - sample_a["alphas"][0]).abs().mean().item()
    assert frame_delta > 1e-3
    soft_ratio = ((sample_a["alphas"] > 0.05) & (sample_a["alphas"] < 0.95)).float().mean().item()
    assert soft_ratio > 0.005


def test_webcam_degradation_bounds_and_consistency() -> None:
    ds = SyntheticMattingDataset(num_samples=2, clip_length=4, height=64, width=96, seed=13)
    sample = ds[0]
    aug = WebcamDegradation(
        noise_prob=1.0,
        exposure_prob=1.0,
        motion_blur_prob=1.0,
        compression_prob=1.0,
        occluder_prob=1.0,
        strength=1.0,
        use_pil_jpeg=True,
    )

    g1 = torch.Generator().manual_seed(99)
    g2 = torch.Generator().manual_seed(99)
    f1, a1, fg1, bg1 = aug.apply(sample["frames"], sample["alphas"], sample["fgs"], sample["bgs"], rng=g1)
    f2, a2, _, _ = aug.apply(sample["frames"], sample["alphas"], sample["fgs"], sample["bgs"], rng=g2)

    assert f1.shape == sample["frames"].shape
    assert a1 is not None and fg1 is not None and bg1 is not None
    assert torch.allclose(f1, f2)
    assert torch.allclose(a1, a2)
    assert f1.min().item() >= 0.0 and f1.max().item() <= 1.0
    assert (f1 - sample["frames"]).abs().mean().item() > 1e-2


def test_webcam_degradation_low_light_consistency_and_cli_default() -> None:
    assert TrainConfig().low_light_prob == 0.25
    assert parse_args([]).low_light_prob == 0.25
    assert WebcamDegradation().low_light_prob == 0.0

    # Neutral gray frame/fg/bg so darkening, warm tungsten WB, and per-channel chroma noise are directly observable.
    frames = torch.full((4, 3, 64, 96), 0.5, dtype=torch.float32)
    fgs = torch.full((4, 3, 64, 96), 0.5, dtype=torch.float32)
    bgs = torch.full((4, 3, 64, 96), 0.5, dtype=torch.float32)
    alphas = torch.full((4, 1, 64, 96), 0.7, dtype=torch.float32)

    aug_low = WebcamDegradation(
        noise_prob=0.0,
        exposure_prob=0.0,
        motion_blur_prob=0.0,
        compression_prob=0.0,
        occluder_prob=0.0,
        low_light_prob=1.0,
        strength=1.0,
        use_pil_jpeg=False,
    )
    g = torch.Generator().manual_seed(1234)
    out_f, out_a, out_fg, out_bg = aug_low.apply(frames, alphas, fgs, bgs, rng=g)
    assert out_a is not None and out_fg is not None and out_bg is not None

    # Alphas untouched.
    assert torch.equal(out_a, alphas)
    # Linear darkening brings 0.5 into [0.03 * 0.65 * 0.5, 0.22 * 1.30 * 0.5] per channel.
    assert out_fg.mean().item() < 0.20
    assert out_fg.mean().item() > 0.01
    # fg and bg darkened identically.
    assert torch.equal(out_fg, out_bg)
    # Warm indoor tungsten white-balance: R > B on clean darkened targets.
    assert out_fg[:, 0].mean().item() > out_fg[:, 2].mean().item()
    # High-ISO CMOS noise injected into frames only (per-channel clean fgs/bgs, noisy frames).
    for ch in range(3):
        assert out_fg[:, ch].std().item() < 1e-6
    noise = out_f - out_fg
    assert noise.abs().mean().item() > 1e-3
    assert (noise[:, 0] - noise[:, 2]).abs().mean().item() > 1e-3
    assert out_f.min().item() >= 0.0 and out_f.max().item() <= 1.0


def test_distill_consensus_and_dataset_roundtrip(tmp_path: Path) -> None:
    t, h, w = 4, 48, 64
    a_bi = np.full((t, h, w), 0.5, dtype=np.float32)
    a_rv = np.full((t, h, w), 0.5, dtype=np.float32)
    # Force high disagreement on frame 2 so it gets dropped.
    a_rv[2] = 1.0
    a_bi[2] = 0.0

    consensus = compute_consensus_alpha(
        a_bi,
        a_rv,
        k=8.0,
        birefnet_weight=0.5,
        max_disagreement=0.25,
        min_frame_confidence=0.4,
    )
    assert consensus.kept_indices.tolist() == [0, 1, 3]
    assert np.allclose(consensus.confidence[0], 1.0, atol=1e-5)
    assert np.allclose(consensus.confidence[2], np.exp(-8.0), atol=1e-4)

    frames = np.random.default_rng(0).random((3, 3, h, w), dtype=np.float32)
    shard_path = tmp_path / "shard_00000.npz"
    save_clip_shard(
        shard_path,
        frames,
        consensus.alpha[consensus.kept_indices, None, :, :],
        consensus.confidence[consensus.kept_indices, None, :, :],
        {"source": "unit.mp4"},
    )

    ds = DistilledClipDataset(roots=[tmp_path], clip_length=3, height=h, width=w, seed=0)
    sample = ds[0]
    assert sample["frames"].shape == (3, 3, h, w)
    assert sample["alphas"].shape == (3, 1, h, w)
    assert sample["confidences"].shape == (3, 1, h, w)
    assert torch.allclose(sample["alphas"], torch.full_like(sample["alphas"], 0.5), atol=5e-3)


def test_eval_metrics_and_markdown_table() -> None:
    h, w = 32, 48
    gt = np.zeros((h, w), dtype=np.float32)
    gt[:, w // 2 :] = 1.0

    assert compute_sad(gt, gt) == 0.0
    assert compute_mad(gt, gt) == 0.0
    assert compute_mse(gt, gt) == 0.0
    assert compute_grad_error(gt, gt) == 0.0
    assert compute_conn_error(gt, gt) == 0.0
    assert compute_dtssd(gt, gt, gt, gt) == 0.0

    shifted = np.clip(gt + 0.1, 0.0, 1.0)
    # Only the left half (value 0.0) shifts by +0.1; right half stays clamped at 1.0.
    assert compute_mad(shifted, gt) == pytest.approx(0.05, abs=1e-5)
    assert compute_mse(shifted, gt) == pytest.approx(0.005, abs=1e-5)
    assert compute_sad(shifted, gt) == pytest.approx(0.05 * h * w / 1000.0, abs=1e-5)

    # Constant temporal offset between frames gives zero dtSSD; jitter gives positive dtSSD.
    assert compute_dtssd(shifted, shifted, gt, gt) == pytest.approx(0.0, abs=1e-5)
    assert compute_dtssd(shifted, gt, gt, gt) > 1.0

    blurred = np.copy(gt)
    blurred[:, w // 2 - 2 : w // 2 + 2] = 0.5
    assert compute_grad_error(blurred, gt) > 0.0

    metrics = compute_frame_metrics(blurred, gt, pred_prev=gt, gt_prev=gt)
    table = format_markdown_table({"test": metrics})
    assert "| Method | SAD | MAD | MSE | Grad | Conn | dtSSD |" in table
    assert "| test |" in table


def test_evaluate_model_and_state_drift(tmp_path: Path) -> None:
    model = MicroMatte(variant="s").eval()
    ds = SyntheticMattingDataset(num_samples=2, clip_length=3, height=112, width=192, seed=21)
    grid_path = tmp_path / "grid.png"

    results, table = evaluate_model(
        model,
        ds,
        device=torch.device("cpu"),
        max_clips=2,
        save_grid_path=grid_path,
        grid_rows=2,
    )
    assert "MicroMatte (coarse 1/2x)" in results
    assert "MicroMatte (FGF full)" in results
    assert "dtSSD" in results["MicroMatte (FGF full)"]
    assert "| MicroMatte (FGF full) |" in table
    assert grid_path.exists() and grid_path.stat().st_size > 0

    drift = run_state_drift_test(
        model,
        steps=200,
        input_height=112,
        input_width=192,
        device=torch.device("cpu"),
        max_norm=1e4,
        use_fp16=True,
    )
    assert drift["passed"] is True
    assert drift["non_finite_count"] == 0
    assert drift["r1_max_norm"] < 1e4
    assert drift["r2_max_norm"] < 1e4


@pytest.mark.parametrize("variant", ["s", "v2", "v25", "v3"])
def test_train_smoke_test_end_to_end(tmp_path: Path, variant: str) -> None:
    ckpt_dir = tmp_path / f"smoke_ckpt_{variant}"
    export_dir = tmp_path / f"smoke_export_{variant}"
    argv = [
        "--smoke-test",
        "--variant",
        variant,
        "--device",
        "cpu",
        "--checkpoint-dir",
        str(ckpt_dir),
        "--export-dir",
        str(export_dir),
    ]
    if variant in ("v25", "v3"):
        argv.extend(["--state-reset-prob", "0.5"])
    rc = train_main(argv)
    assert rc == 0
    assert (ckpt_dir / "latest.pt").exists()
    assert (ckpt_dir / "best.pt").exists()

    metrics_lines = (ckpt_dir / "metrics.jsonl").read_text(encoding="utf-8").strip().splitlines()
    logged_stages = [json.loads(line)["stage"] for line in metrics_lines]
    assert logged_stages == ["stage1", "stage2", "stage3", "stage4"]

    weights_path = export_dir / f"micromatte-{variant}.fp16.bin"
    manifest_path = export_dir / "manifest.json"
    golden_path = export_dir / "golden_vectors.bin"
    assert weights_path.exists() and weights_path.stat().st_size > 0
    assert manifest_path.exists()
    assert golden_path.exists() and golden_path.stat().st_size > 0

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert manifest["variant"] == variant
    assert manifest["weights_file"] == f"micromatte-{variant}.fp16.bin"
    assert manifest["architecture"]["output_scale"] == (1 if variant in ("v2", "v25", "v3") else 2)


def test_refine_mask_with_birefnet_band_enforces_strict_bounds() -> None:
    h, w = 64, 64
    binary_mask = torch.zeros((1, 1, h, w), dtype=torch.float32)
    binary_mask[:, :, 20:44, 20:44] = 1.0

    # BiRefNet falsely predicts 1.0 on a background shelf/fan far from the human,
    # 0.0 deep inside the torso, and a continuous ramp 0.35 in the boundary band.
    birefnet_alpha = torch.full((1, 1, h, w), 0.35, dtype=torch.float32)
    birefnet_alpha[:, :, 0:8, 0:8] = 1.0
    birefnet_alpha[:, :, 28:36, 28:36] = 0.0

    refined = refine_mask_with_birefnet_band(binary_mask, birefnet_alpha, dilate_px=5, erode_px=4)
    assert refined.shape == (1, 1, h, w)
    # Far outside dilate_px (distance >= 6 from [20:44, 20:44]) -> strictly 0.0 even when BiRefNet says 1.0.
    assert (refined[:, :, 0:15, :] == 0.0).all()
    assert (refined[:, :, 49:, :] == 0.0).all()
    assert (refined[:, :, :, 0:15] == 0.0).all()
    assert (refined[:, :, :, 49:] == 0.0).all()
    # Deep inside erode_px (distance >= 4 inside [20:44, 20:44]) -> strictly 1.0 even when BiRefNet says 0.0.
    assert (refined[:, :, 24:40, 24:40] == 1.0).all()
    # Boundary band preserves continuous BiRefNet alpha.
    assert refined[0, 0, 18, 32].item() == pytest.approx(0.35, abs=1e-6)
    assert refined[0, 0, 22, 32].item() == pytest.approx(0.35, abs=1e-6)


def test_real_scene_matting_dataset_and_real_scene_loss(tmp_path: Path) -> None:
    root = tmp_path / "real_rooms"
    img_dir = root / "image"
    alpha_dir = root / "alpha"
    img_dir.mkdir(parents=True)
    alpha_dir.mkdir(parents=True)

    # Create a known mid-gray sRGB image (128/255) and centered person mask.
    rgb = np.full((64, 96, 3), 128, dtype=np.uint8)
    mask = np.zeros((64, 96), dtype=np.uint8)
    mask[16:48, 32:64] = 255
    mask[14:16, 32:64] = 128
    Image.fromarray(rgb, mode="RGB").save(img_dir / "ade_00000.jpg", format="JPEG", quality=98)
    Image.fromarray(mask, mode="L").save(alpha_dir / "ade_00000.png", format="PNG")

    # Verify linear RGB conversion and no synthetic occluders painted over the room.
    ds_clean = RealSceneMattingDataset(
        roots=[root],
        clip_length=1,
        height=64,
        width=96,
        degradation=WebcamDegradation(
            noise_prob=0.0,
            exposure_prob=0.0,
            motion_blur_prob=0.0,
            compression_prob=0.0,
            occluder_prob=1.0,
            use_pil_jpeg=False,
        ),
        seed=0,
        static_clip_prob=1.0,
    )
    sample_clean = ds_clean[0]
    assert set(sample_clean.keys()) == {"frames", "alphas", "fgs", "bgs", "confidences"}
    assert sample_clean["frames"].shape == (1, 3, 64, 96)
    assert sample_clean["alphas"].shape == (1, 1, 64, 96)
    assert torch.equal(sample_clean["fgs"], sample_clean["frames"])
    assert torch.equal(sample_clean["bgs"], sample_clean["frames"])
    assert (sample_clean["confidences"] == 1.0).all()
    expected_lin = float(srgb_to_linear(torch.tensor(128.0 / 255.0)).item())
    assert sample_clean["frames"].mean().item() == pytest.approx(expected_lin, abs=0.02)

    ds_clip = RealSceneMattingDataset(
        roots=[root],
        clip_length=3,
        height=112,
        width=192,
        degradation=WebcamDegradation(strength=0.6, occluder_prob=1.0, use_pil_jpeg=False),
        seed=5,
        static_clip_prob=0.5,
    )
    clip = ds_clip[0]
    assert clip["frames"].shape == (3, 3, 112, 192)
    assert clip["alphas"].shape == (3, 1, 112, 192)
    assert torch.isfinite(clip["frames"]).all()
    assert torch.isfinite(clip["alphas"]).all()

    batch = {k: v.unsqueeze(0) for k, v in clip.items()}
    model = MicroMatte(variant="s")
    fgf = FastGuidedFilter(radius=2, eps=1e-4, mode="rgb", gamma_guide=True)
    criterion = MattingLossSuite(fp_boost=3.0)
    loss, parts = _compute_clip_loss(
        model,
        fgf,
        criterion,
        batch,
        stage="stage3",
        is_distilled=False,
        is_real_scene=True,
        device=torch.device("cpu"),
    )
    assert torch.isfinite(loss)
    assert "comp" not in parts
    assert "fg" not in parts
    assert "kd" not in parts
    for required_key in ("alpha", "dice", "bce", "laplacian", "grad", "temporal", "jitter", "coarse_aux"):
        assert required_key in parts
        assert np.isfinite(parts[required_key])


def test_combine_rvm_and_birefnet_bounds_and_hand_band() -> None:
    h, w = 80, 96
    rvm_alpha = torch.zeros((1, 1, h, w), dtype=torch.float32)
    # Torso core.
    rvm_alpha[:, :, 20:60, 20:56] = 0.95
    # Outstretched hand region just above the 0.35 threshold (below 0.5).
    rvm_alpha[:, :, 34:44, 56:76] = 0.42

    birefnet_alpha = torch.zeros((1, 1, h, w), dtype=torch.float32)
    # Crisp soft finger alpha across the outstretched hand band.
    birefnet_alpha[:, :, 34:44, 56:76] = 0.72
    # False hole deep inside the torso core.
    birefnet_alpha[:, :, 30:50, 30:46] = 0.0
    # Detached background clutter far (> dilate_px=8) from the human+hand mask.
    birefnet_alpha[:, :, 0:10, 80:96] = 1.0

    refined = combine_rvm_and_birefnet(
        rvm_alpha,
        birefnet_alpha,
        rvm_threshold=0.35,
        dilate_px=8,
        erode_px=4,
    )
    assert refined.shape == (1, 1, h, w)
    # Outstretched hand pixels (RVM=0.42 > 0.35) near the hand edge keep BiRefNet continuous alpha.
    assert refined[0, 0, 35, 66].item() == pytest.approx(0.72, abs=1e-6)
    assert refined[0, 0, 42, 74].item() == pytest.approx(0.72, abs=1e-6)
    # Detached background clutter > dilate_px away is strictly zeroed to 0.0.
    assert (refined[:, :, 0:10, 80:96] == 0.0).all()
    # Torso interior core > erode_px inside is strictly forced to 1.0 despite BiRefNet hole.
    assert (refined[:, :, 30:50, 30:46] == 1.0).all()


def test_prepare_hagrid_end_to_end_and_dataset_loading(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import micromatte.prepare_hagrid as ph

    class _FakeStream:
        def __init__(self, rows: list[dict[str, object]]) -> None:
            self._rows = rows

        def shuffle(self, seed: int = 0, buffer_size: int = 256) -> _FakeStream:
            return self

        def __iter__(self):
            return iter(self._rows)

    def _rgb_img(w: int, h: int, r: int) -> Image.Image:
        arr = np.zeros((h, w, 3), dtype=np.uint8)
        arr[..., 0] = r
        arr[..., 1] = 100
        arr[..., 2] = 140
        return Image.fromarray(arr, mode="RGB")

    # Identify each row by its red channel value.
    rows = [
        {"image": _rgb_img(96, 128, 10)},   # portrait -> skipped when landscape_only=True
        {"image": _rgb_img(160, 120, 20)},  # landscape, coverage ~0.02 -> rejected (< 0.06)
        {"image": _rgb_img(160, 120, 30)},  # landscape, coverage ~0.95 -> rejected (> 0.88)
        {"image": _rgb_img(160, 120, 40)},  # landscape, valid coverage ~0.35 -> kept
        {"image": _rgb_img(128, 128, 50)},  # square (w >= h), valid coverage ~0.35 -> kept
    ]

    def _fake_load_stream(repo_id: str, split: str = "train", retries: int = 3) -> _FakeStream:
        return _FakeStream(rows)

    rvm_rec_args: list[tuple[object, ...]] = []

    class _FakeRVMModel:
        def __call__(self, src: torch.Tensor, r1, r2, r3, r4, downsample_ratio: float):
            rvm_rec_args.append((r1, r2, r3, r4))
            b, _, h, w = src.shape
            pha = torch.zeros((b, 1, h, w), dtype=src.dtype, device=src.device)
            for i in range(b):
                r_val = round(float(src[i, 0, 0, 0].item()) * 255.0)
                if r_val == 20:
                    pha[i, 0, :4, :4] = 1.0  # tiny foreground
                elif r_val == 30:
                    pha[i, 0, :, :] = 1.0  # almost full foreground
                else:
                    pha[i, 0, 12:52, 24:72] = 0.9
                    pha[i, 0, 26:38, 72:88] = 0.42  # outstretched hand above 0.35
            return src, pha, torch.ones(1), torch.ones(1), torch.ones(1), torch.ones(1)

    class _FakeRVMTeacher:
        name = "fake_rvm"

        def __init__(self, device: torch.device, backbone: str = "resnet50", downsample_ratio: float = 1.0) -> None:
            self.device = device
            self.downsample_ratio = downsample_ratio
            self.model = _FakeRVMModel()

    class _FakeBiRefNetModel:
        def __call__(self, x: torch.Tensor) -> torch.Tensor:
            b, _, h, w = x.shape
            logits = torch.full((b, 1, h, w), -10.0, dtype=x.dtype, device=x.device)
            # Soft boundary alpha (~0.65) in the hand region and false clutter at top-left.
            hand_logit = torch.logit(torch.tensor(0.65, device=x.device, dtype=x.dtype))
            logits[:, :, :, :] = hand_logit
            logits[:, :, :8, :8] = 10.0
            return logits

    class _FakeBiRefNetTeacher:
        name = "fake_birefnet"

        def __init__(self, device: torch.device, model_id: str = "", infer_size: int = 64) -> None:
            self.device = device
            self.infer_size = 64
            self.model = _FakeBiRefNetModel()
            self.mean = torch.zeros(1, 3, 1, 1, device=device)
            self.std = torch.ones(1, 3, 1, 1, device=device)

    monkeypatch.setattr(ph, "_load_streaming_dataset", _fake_load_stream)
    monkeypatch.setattr(ph, "RVMTeacher", _FakeRVMTeacher)
    monkeypatch.setattr(ph, "BiRefNetTeacher", _FakeBiRefNetTeacher)

    out_dir = tmp_path / "hagrid_hands"
    target_h, target_w = 64, 96
    rc = prepare_hagrid_main(
        [
            "--output-dir",
            str(out_dir),
            "--max-images",
            "10",
            "--height",
            str(target_h),
            "--width",
            str(target_w),
            "--landscape-only",
            "--min-coverage",
            "0.06",
            "--max-coverage",
            "0.88",
            "--rvm-batch-size",
            "2",
            "--birefnet-batch-size",
            "2",
            "--dilate-px",
            "4",
            "--erode-px",
            "2",
            "--device",
            "cpu",
        ]
    )
    assert rc == 0
    assert rvm_rec_args and all(rec == (None, None, None, None) for rec in rvm_rec_args)

    summary = json.loads((out_dir / "summary.json").read_text(encoding="utf-8"))
    assert summary["total_pairs"] == 2
    assert summary["stage1"]["skipped_portrait"] == 1
    assert summary["stage1"]["skipped_coverage"] == 2
    assert summary["refinement"]["status"] == "ok"

    img_paths = sorted((out_dir / "image").glob("hagrid_*.jpg"))
    alpha_paths = sorted((out_dir / "alpha").glob("hagrid_*.png"))
    assert [p.stem for p in img_paths] == ["hagrid_00000", "hagrid_00001"]
    assert [p.stem for p in alpha_paths] == ["hagrid_00000", "hagrid_00001"]

    for ip, ap in zip(img_paths, alpha_paths):
        with Image.open(ip) as im:
            assert im.size == (target_w, target_h)
        with Image.open(ap) as am:
            assert am.size == (target_w, target_h)
            arr = np.asarray(am.convert("L"), dtype=np.float32) / 255.0
            # Detached top-left clutter forced to 0.0 despite BiRefNet logit=10.
            assert float(arr[:6, :6].max()) == 0.0
            # Eroded torso core forced to 1.0.
            assert float(arr[20:44, 32:64].min()) == 1.0
            # Hand boundary band (within erode_px=2 / dilate_px=4 of the 0.42 hand edge)
            # keeps BiRefNet continuous alpha (~0.65).
            assert arr[27, 80] == pytest.approx(0.65, abs=0.03)
            assert arr[32, 89] == pytest.approx(0.65, abs=0.03)

    ds = RealSceneMattingDataset(
        roots=[out_dir],
        clip_length=2,
        height=target_h,
        width=target_w,
        seed=0,
    )
    assert len(ds) == 2
    sample = ds[0]
    assert sample["frames"].shape == (2, 3, target_h, target_w)
    assert sample["alphas"].shape == (2, 1, target_h, target_w)
    assert torch.isfinite(sample["frames"]).all()
    assert torch.isfinite(sample["alphas"]).all()

    # Stage 1 direct call is resume-safe once max_images are already saved.
    cached_res = _prepare_hagrid_images(
        out_dir / "image",
        out_dir / "alpha",
        max_images=2,
        height=target_h,
        width=target_w,
        device_str="cpu",
    )
    assert cached_res["status"] == "cached"
    assert cached_res["written"] == 0
