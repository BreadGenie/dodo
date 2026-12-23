from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pytest
import torch

from micromatte import (
    FastGuidedFilter,
    MattingLossSuite,
    MicroMatte,
    export_fp16_bundle,
    load_fp16_bundle,
    profile_model,
)
from micromatte.model import ConvBNAct, RepConv3x3


def _randomize_bn_stats(model: MicroMatte, seed: int = 123) -> None:
    model.train()
    gen = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for _ in range(3):
            x = torch.rand(2, 3, 112, 192, generator=gen) * 2.0 - 0.5
            model(x)
        for mod in model.modules():
            if isinstance(mod, torch.nn.BatchNorm2d):
                mod.weight.copy_(0.5 + torch.rand(mod.num_features, generator=gen))
                mod.bias.copy_(torch.randn(mod.num_features, generator=gen) * 0.25)
    model.eval()


@pytest.mark.parametrize(
    ("variant", "param_min", "param_max", "mac_min", "mac_max", "r1_ch", "r2_ch"),
    [
        ("s", 54_000, 76_000, 16_000_000, 24_500_000, 24, 8),
        ("m", 95_000, 128_000, 27_000_000, 39_500_000, 32, 10),
    ],
)
def test_profile_targets(
    variant: str,
    param_min: int,
    param_max: int,
    mac_min: int,
    mac_max: int,
    r1_ch: int,
    r2_ch: int,
) -> None:
    model = MicroMatte(variant=variant)  # type: ignore[arg-type]
    stats = profile_model(model, height=112, width=192)

    assert param_min <= stats["params"] <= param_max, f"{variant} params={stats['params']}"
    assert mac_min <= stats["macs"] <= mac_max, f"{variant} macs={stats['macs']}"
    assert stats["flops"] == stats["macs"] * 2
    assert stats["fp16_bytes"] == stats["params"] * 2
    expected_state_bytes = (r1_ch * 7 * 12 + r2_ch * 14 * 24) * 2
    assert stats["state_fp16_bytes"] == expected_state_bytes


@pytest.mark.parametrize("variant", ["s", "m"])
@pytest.mark.parametrize(("h", "w"), [(96, 160), (112, 192), (144, 256)])
def test_multi_resolution_and_recurrence(variant: str, h: int, w: int) -> None:
    torch.manual_seed(7)
    model = MicroMatte(variant=variant).eval()  # type: ignore[arg-type]
    x = torch.rand(2, 3, h, w)

    with torch.no_grad():
        a0, df0, r1_0, r2_0 = model(x)
        a1, df1, r1_1, r2_1 = model(x, r1_0, r2_0)

    assert a0.shape == (2, 1, h // 2, w // 2)
    assert df0.shape == (2, 3, h // 2, w // 2)
    assert r1_0.shape == (2, model.r1_channels, h // 16, w // 16)
    assert r2_0.shape == (2, model.r2_channels, h // 8, w // 8)
    assert df0.min().item() >= -1.0 and df0.max().item() <= 1.0
    assert torch.isfinite(a0).all() and torch.isfinite(df0).all()

    assert a1.shape == a0.shape
    assert df1.shape == df0.shape
    assert (a1 - a0).abs().max().item() > 1e-6
    assert (r1_1 - r1_0).abs().max().item() > 1e-6
    assert (r2_1 - r2_0).abs().max().item() > 1e-6


def test_invalid_resolution_raises() -> None:
    model = MicroMatte(variant="s").eval()
    with pytest.raises(ValueError, match="divisible by 16"):
        model(torch.rand(1, 3, 100, 192))


@pytest.mark.parametrize("variant", ["s", "m", "v25", "v3"])
def test_fuse_numerical_equivalence(variant: str) -> None:
    torch.manual_seed(11)
    model = MicroMatte(variant=variant)  # type: ignore[arg-type]
    _randomize_bn_stats(model)

    fused = model.fuse()
    assert fused.is_fused is True
    assert not model.is_fused

    for mod in fused.modules():
        if isinstance(mod, RepConv3x3):
            assert mod.is_fused and mod.fused_conv is not None
            assert mod.branch_3x3 is None and mod.branch_1x1 is None and mod.branch_id is None
        if isinstance(mod, ConvBNAct):
            assert mod.is_fused and mod.bn is None and mod.conv.bias is not None

    x0 = torch.rand(1, 3, 112, 192)
    x1 = torch.rand(1, 3, 112, 192)
    with torch.no_grad():
        a0_ref, f0_ref, r1_ref, r2_ref = model(x0)
        a1_ref, f1_ref, r1_1_ref, r2_1_ref = model(x1, r1_ref, r2_ref)

        a0_fus, f0_fus, r1_fus, r2_fus = fused(x0)
        a1_fus, f1_fus, r1_1_fus, r2_1_fus = fused(x1, r1_fus, r2_fus)

    for ref, fus in [
        (a0_ref, a0_fus),
        (f0_ref, f0_fus),
        (r1_ref, r1_fus),
        (r2_ref, r2_fus),
        (a1_ref, a1_fus),
        (f1_ref, f1_fus),
        (r1_1_ref, r1_1_fus),
        (r2_1_ref, r2_1_fus),
    ]:
        assert (ref - fus).abs().max().item() < 1e-4


@pytest.mark.parametrize("mode", ["luma", "rgb"])
def test_fast_guided_filter_range_and_gradients(mode: str) -> None:
    torch.manual_seed(5)
    fgf = FastGuidedFilter(radius=4, eps=1e-3, subsample=4, mode=mode)  # type: ignore[arg-type]

    guide = torch.zeros(2, 3, 64, 64)
    guide[:, :, :, 32:] = 0.85
    guide = (guide + 0.05 * torch.rand_like(guide)).clamp(0.0, 1.0)

    coarse = torch.zeros(2, 1, 32, 32)
    coarse[:, :, :, 16:] = 0.9
    coarse = (coarse + 0.05 * torch.rand_like(coarse)).clamp(0.05, 0.95).requires_grad_(True)

    out = fgf(guide, coarse)
    assert out.shape == (2, 1, 64, 64)
    assert torch.isfinite(out).all()
    assert out.min().item() >= 0.0 and out.max().item() <= 1.0

    loss = out.mean()
    loss.backward()
    assert coarse.grad is not None
    assert torch.isfinite(coarse.grad).all()
    assert coarse.grad.abs().sum().item() > 0.0


def test_matting_loss_suite_all_terms_and_optimization() -> None:
    torch.manual_seed(19)
    criterion = MattingLossSuite()

    gt_alpha = torch.zeros(2, 1, 56, 96)
    gt_alpha[:, :, 12:44, 24:72] = 1.0
    gt_alpha[:, :, 10:14, 24:72] = 0.5
    prev_gt_alpha = gt_alpha.clone()

    gt_fg = torch.rand(2, 3, 56, 96)
    bg = torch.rand(2, 3, 56, 96)
    composite = gt_alpha * gt_fg + (1.0 - gt_alpha) * bg
    teacher_alpha = gt_alpha.clone()
    rgb_diff = torch.zeros(2, 3, 56, 96)
    rgb_diff[:, :, :28, :] = 0.005
    rgb_diff[:, :, 28:, :] = 0.2
    confidence = torch.ones(2, 1, 56, 96)

    # Minimal call omits optional keys cleanly.
    minimal = criterion(gt_alpha.clone(), gt_alpha)
    assert set(minimal.keys()) == {"alpha", "dice", "bce", "laplacian", "grad", "total"}
    assert torch.isfinite(minimal["total"])

    pred_alpha_logit = torch.randn(2, 1, 56, 96, requires_grad=True)
    pred_fg = torch.rand(2, 3, 56, 96, requires_grad=True)
    prev_pred_alpha = torch.sigmoid(pred_alpha_logit.detach())
    opt = torch.optim.Adam([pred_alpha_logit, pred_fg], lr=0.2)

    losses_before = criterion(
        pred_alpha=torch.sigmoid(pred_alpha_logit),
        gt_alpha=gt_alpha,
        pred_fg=pred_fg,
        gt_fg=gt_fg,
        bg=bg,
        composite=composite,
        teacher_alpha=teacher_alpha,
        prev_pred_alpha=prev_pred_alpha,
        prev_gt_alpha=prev_gt_alpha,
        rgb_diff=rgb_diff,
        confidence=confidence,
    )
    expected_keys = {
        "alpha",
        "dice",
        "bce",
        "laplacian",
        "grad",
        "comp",
        "temporal",
        "jitter",
        "fg",
        "kd",
        "total",
    }
    assert set(losses_before.keys()) == expected_keys
    for name, val in losses_before.items():
        assert val.ndim == 0 and torch.isfinite(val), f"Invalid loss {name}={val}"

    opt.zero_grad()
    losses_before["total"].backward()
    assert pred_alpha_logit.grad is not None and pred_alpha_logit.grad.abs().sum().item() > 0.0
    assert pred_fg.grad is not None and pred_fg.grad.abs().sum().item() > 0.0
    opt.step()

    losses_after = criterion(
        pred_alpha=torch.sigmoid(pred_alpha_logit),
        gt_alpha=gt_alpha,
        pred_fg=pred_fg,
        gt_fg=gt_fg,
        bg=bg,
        composite=composite,
        teacher_alpha=teacher_alpha,
        prev_pred_alpha=prev_pred_alpha,
        prev_gt_alpha=prev_gt_alpha,
        rgb_diff=rgb_diff,
        confidence=confidence,
    )
    assert losses_after["total"].item() < losses_before["total"].item()


@pytest.mark.parametrize("variant", ["s", "m"])
def test_export_load_roundtrip_and_golden(tmp_path: Path, variant: str) -> None:
    torch.manual_seed(23)
    model = MicroMatte(variant=variant)  # type: ignore[arg-type]
    _randomize_bn_stats(model, seed=29)

    out_dir = tmp_path / f"bundle_{variant}"
    artifacts = export_fp16_bundle(model, out_dir, input_height=112, input_width=192, generate_golden=True)
    assert set(artifacts.keys()) == {"weights", "manifest", "golden_vectors", "golden_manifest"}
    for path in artifacts.values():
        assert path.exists()

    manifest = json.loads(artifacts["manifest"].read_text(encoding="utf-8"))
    assert manifest["version"] == 1
    assert manifest["variant"] == variant
    assert manifest["fuse_max_abs_diff"] < 1e-4
    weights_bytes = artifacts["weights"].read_bytes()
    assert hashlib.sha256(weights_bytes).hexdigest() == manifest["sha256"]
    assert len(weights_bytes) == manifest["byte_length"]
    assert len(manifest["ops"]) > 0
    for entry in manifest["tensors"]:
        assert entry["dtype"] == "float16"
        assert entry["offsetBytes"] % 16 == 0
        assert entry["offsetBytes"] + entry["byteLength"] <= len(weights_bytes)

    reloaded = load_fp16_bundle(out_dir)
    assert reloaded.is_fused

    # Compare reloaded model against golden vectors.
    g_manifest = json.loads(artifacts["golden_manifest"].read_text(encoding="utf-8"))
    g_bytes = artifacts["golden_vectors"].read_bytes()
    assert hashlib.sha256(g_bytes).hexdigest() == g_manifest["sha256"]
    g_map = {}
    for entry in g_manifest["vectors"]:
        assert entry["offsetBytes"] % 16 == 0
        chunk = g_bytes[entry["offsetBytes"] : entry["offsetBytes"] + entry["byteLength"]]
        g_map[entry["name"]] = torch.from_numpy(
            np.frombuffer(chunk, dtype="<f2").reshape(entry["shape"]).copy()
        ).to(torch.float32)

    expected_keys = {
        "frame0_input",
        "frame0_alpha_logit",
        "frame0_delta_f",
        "frame0_r1",
        "frame0_r2",
        "frame1_input",
        "frame1_alpha_logit",
        "frame1_delta_f",
        "frame1_r1",
        "frame1_r2",
    }
    assert expected_keys.issubset(g_map.keys())
    assert "frame0_tap_stem" in g_map and "frame1_tap_dec3" in g_map

    with torch.no_grad():
        a0, df0, r1_0, r2_0 = reloaded(g_map["frame0_input"])
        a1, df1, r1_1, r2_1 = reloaded(g_map["frame1_input"], r1_0.to(torch.float16).to(torch.float32), r2_0.to(torch.float16).to(torch.float32))

    # Max tolerance reflects FP16 quantization of stored golden outputs (< 2e-2 worst case).
    assert (a0 - g_map["frame0_alpha_logit"]).abs().max().item() < 2e-2
    assert (df0 - g_map["frame0_delta_f"]).abs().max().item() < 2e-2
    assert (r1_0 - g_map["frame0_r1"]).abs().max().item() < 2e-2
    assert (r2_0 - g_map["frame0_r2"]).abs().max().item() < 2e-2
    assert (a1 - g_map["frame1_alpha_logit"]).abs().max().item() < 2e-2
    assert (df1 - g_map["frame1_delta_f"]).abs().max().item() < 2e-2
    assert (r1_1 - g_map["frame1_r1"]).abs().max().item() < 2e-2
    assert (r2_1 - g_map["frame1_r2"]).abs().max().item() < 2e-2

    # Tampered binary must fail SHA-256 verification.
    tampered = bytearray(weights_bytes)
    tampered[0] ^= 0xFF
    artifacts["weights"].write_bytes(tampered)
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        load_fp16_bundle(out_dir)


@pytest.mark.parametrize(("h", "w"), [(96, 160), (112, 192), (144, 256)])
def test_v2_full_res_shapes_and_recurrence(h: int, w: int) -> None:
    torch.manual_seed(31)
    model = MicroMatte(variant="v2", pretrained_backbone=False).eval()
    x = torch.rand(2, 3, h, w)

    with torch.no_grad():
        a0, df0, r1_0, r2_0 = model(x)
        a1, df1, r1_1, r2_1 = model(x, r1_0, r2_0)

    assert model.output_scale == 1
    assert a0.shape == (2, 1, h, w)
    assert df0.shape == (2, 3, h, w)
    assert r1_0.shape == (2, 32, h // 16, w // 16)
    assert r2_0.shape == (2, 12, h // 8, w // 8)
    assert df0.min().item() >= -1.0 and df0.max().item() <= 1.0
    assert torch.isfinite(a0).all() and torch.isfinite(df0).all()
    assert a1.shape == a0.shape
    assert (a1 - a0).abs().max().item() > 1e-6


def test_v2_torchvision_backbone_parity_and_export(tmp_path: Path) -> None:
    from torchvision.models import MobileNet_V3_Small_Weights, mobilenet_v3_small

    model = MicroMatte(variant="v2", pretrained_backbone=True).eval()
    tv_features = mobilenet_v3_small(weights=MobileNet_V3_Small_Weights.DEFAULT).features[:9].eval()

    gen = torch.Generator().manual_seed(17)
    x_norm = torch.randn(2, 3, 112, 192, generator=gen)
    with torch.no_grad():
        e0, e1, e2, e3 = model._forward_encoder_v2(x_norm)
        tv_e0 = tv_features[0](x_norm)
        tv_e1 = tv_features[1](tv_e0)
        tv_e2 = tv_features[3](tv_features[2](tv_e1))
        tv_e3 = tv_features[8](tv_features[7](tv_features[6](tv_features[5](tv_features[4](tv_e2)))))

    for name, ours, ref in [
        ("enc0", e0, tv_e0),
        ("enc1", e1, tv_e1),
        ("enc2", e2, tv_e2),
        ("enc3", e3, tv_e3),
    ]:
        diff = (ours - ref).abs().max().item()
        assert diff < 1e-5, f"{name} max_abs_diff={diff:.3e}"

    _randomize_bn_stats(model, seed=37)
    fused = model.fuse()
    assert fused.is_fused

    stats = profile_model(fused, height=112, width=192)
    assert 150_000 <= stats["params"] <= 300_000
    assert stats["fp16_bytes"] == stats["params"] * 2
    assert stats["state_fp16_bytes"] == (32 * 7 * 12 + 12 * 14 * 24) * 2

    out_dir = tmp_path / "bundle_v2"
    artifacts = export_fp16_bundle(model, out_dir, input_height=112, input_width=192, generate_golden=True)
    manifest = json.loads(artifacts["manifest"].read_text(encoding="utf-8"))
    assert manifest["variant"] == "v2"
    assert manifest["architecture"]["output_scale"] == 1
    assert manifest["fuse_max_abs_diff"] < 5e-4

    g_manifest = json.loads(artifacts["golden_manifest"].read_text(encoding="utf-8"))
    assert g_manifest["output_scale"] == 1
    g_names = {entry["name"]: entry["shape"] for entry in g_manifest["vectors"]}
    assert "frame0_tap_dec4" in g_names
    assert g_names["frame0_alpha_logit"] == [1, 1, 112, 192]
    assert g_names["frame0_delta_f"] == [1, 3, 112, 192]

    reloaded = load_fp16_bundle(out_dir)
    assert reloaded.is_fused and reloaded.output_scale == 1

    g_bytes = artifacts["golden_vectors"].read_bytes()
    assert hashlib.sha256(g_bytes).hexdigest() == g_manifest["sha256"]
    g_map = {
        entry["name"]: torch.from_numpy(
            np.frombuffer(
                g_bytes[entry["offsetBytes"] : entry["offsetBytes"] + entry["byteLength"]],
                dtype="<f2",
            )
            .reshape(entry["shape"])
            .copy()
        ).to(torch.float32)
        for entry in g_manifest["vectors"]
    }
    with torch.no_grad():
        a0, df0, r1_0, r2_0 = reloaded(g_map["frame0_input"])
        a1, df1, r1_1, r2_1 = reloaded(
            g_map["frame1_input"],
            r1_0.to(torch.float16).to(torch.float32),
            r2_0.to(torch.float16).to(torch.float32),
        )
    for pred, ref in [
        (a0, g_map["frame0_alpha_logit"]),
        (df0, g_map["frame0_delta_f"]),
        (r1_0, g_map["frame0_r1"]),
        (r2_0, g_map["frame0_r2"]),
        (a1, g_map["frame1_alpha_logit"]),
        (df1, g_map["frame1_delta_f"]),
        (r1_1, g_map["frame1_r1"]),
        (r2_1, g_map["frame1_r2"]),
    ]:
        assert (pred - ref).abs().max().item() < 2e-2


@pytest.mark.parametrize(("h", "w"), [(112, 192), (144, 256), (192, 320)])
def test_v25_full_res_shapes_and_recurrence(h: int, w: int) -> None:
    torch.manual_seed(41)
    model = MicroMatte(variant="v25", pretrained_backbone=False).eval()
    x = torch.rand(2, 3, h, w)

    with torch.no_grad():
        a0, df0, r1_0, r2_0 = model(x)
        a1, df1, r1_1, r2_1 = model(x, r1_0, r2_0)

    assert model.output_scale == 1
    assert a0.shape == (2, 1, h, w)
    assert df0.shape == (2, 3, h, w)
    assert r1_0.shape == (2, 40, h // 16, w // 16)
    assert r2_0.shape == (2, 12, h // 8, w // 8)
    assert df0.min().item() >= -1.0 and df0.max().item() <= 1.0
    assert torch.isfinite(a0).all() and torch.isfinite(df0).all()
    assert a1.shape == a0.shape
    assert df1.shape == df0.shape
    assert (a1 - a0).abs().max().item() > 1e-6


def test_v25_torchvision_backbone_parity_and_export(tmp_path: Path) -> None:
    from torchvision.models import MobileNet_V3_Small_Weights, mobilenet_v3_small

    model = MicroMatte(variant="v25", pretrained_backbone=True).eval()
    tv_features = mobilenet_v3_small(weights=MobileNet_V3_Small_Weights.DEFAULT).features[:10].eval()
    tv_f9_dw = tv_features[9].block[1][0]
    tv_f9_dw.stride = (1, 1)
    tv_f9_dw.dilation = (2, 2)
    tv_f9_dw.padding = (4, 4)

    gen = torch.Generator().manual_seed(17)
    x_norm = torch.randn(2, 3, 144, 256, generator=gen)
    with torch.no_grad():
        e0, e1, e2, e3 = model._forward_encoder_v2(x_norm)
        tv_e0 = tv_features[0](x_norm)
        tv_e1 = tv_features[1](tv_e0)
        tv_e2 = tv_features[3](tv_features[2](tv_e1))
        tv_e3_pre = tv_features[8](tv_features[7](tv_features[6](tv_features[5](tv_features[4](tv_e2)))))
        tv_e3 = tv_features[9](tv_e3_pre)

    for name, ours, ref in [
        ("enc0", e0, tv_e0),
        ("enc1", e1, tv_e1),
        ("enc2", e2, tv_e2),
        ("enc3", e3, tv_e3),
    ]:
        diff = (ours - ref).abs().max().item()
        assert diff == 0.0, f"{name} max_abs_diff={diff:.3e}"

    fused = model.fuse()
    assert fused.is_fused
    assert fused.enc3[5].dw.conv.dilation == (2, 2)
    assert fused.lraspp.ctx_dw.conv.dilation == (2, 2)

    x0 = torch.rand(1, 3, 112, 192, generator=gen)
    x1 = torch.rand(1, 3, 112, 192, generator=gen)
    with torch.no_grad():
        a0_ref, f0_ref, r1_ref, r2_ref = model(x0)
        a1_ref, f1_ref, r1_1_ref, r2_1_ref = model(x1, r1_ref, r2_ref)
        a0_fus, f0_fus, r1_fus, r2_fus = fused(x0)
        a1_fus, f1_fus, r1_1_fus, r2_1_fus = fused(x1, r1_fus, r2_fus)
    for ref, fus in [
        (a0_ref, a0_fus),
        (f0_ref, f0_fus),
        (r1_ref, r1_fus),
        (r2_ref, r2_fus),
        (a1_ref, a1_fus),
        (f1_ref, f1_fus),
        (r1_1_ref, r1_1_fus),
        (r2_1_ref, r2_1_fus),
    ]:
        assert (ref - fus).abs().max().item() < 1e-5

    stats = profile_model(fused, height=112, width=192)
    assert stats["fp16_bytes"] == stats["params"] * 2
    assert stats["state_fp16_bytes"] == (40 * 7 * 12 + 12 * 14 * 24) * 2

    out_dir = tmp_path / "bundle_v25"
    artifacts = export_fp16_bundle(model, out_dir, input_height=112, input_width=192, generate_golden=True)
    manifest = json.loads(artifacts["manifest"].read_text(encoding="utf-8"))
    assert manifest["variant"] == "v25"
    assert manifest["architecture"]["output_scale"] == 1
    assert manifest["fuse_max_abs_diff"] < 5e-4

    ops_by_name = {op["name"]: op for op in manifest["ops"]}
    assert all("dilation" in op for op in manifest["ops"])
    for expected_op in (
        "enc3.5.dw.conv",
        "lraspp.local_pw.conv",
        "lraspp.ctx_dw.conv",
        "lraspp.ctx_pw.conv",
        "lraspp.global_conv",
    ):
        assert expected_op in ops_by_name, f"missing op {expected_op}"
    assert ops_by_name["enc3.5.dw.conv"]["dilation"] == 2
    assert ops_by_name["enc3.5.dw.conv"]["padding"] == [4, 4]
    assert ops_by_name["lraspp.ctx_dw.conv"]["dilation"] == 2
    assert ops_by_name["lraspp.ctx_dw.conv"]["padding"] == [2, 2]
    assert ops_by_name["lraspp.local_pw.conv"]["dilation"] == 1

    g_manifest = json.loads(artifacts["golden_manifest"].read_text(encoding="utf-8"))
    assert g_manifest["output_scale"] == 1
    g_names = {entry["name"]: entry["shape"] for entry in g_manifest["vectors"]}
    assert "frame0_tap_lraspp" in g_names
    assert "frame0_tap_dec4" in g_names
    assert g_names["frame0_alpha_logit"] == [1, 1, 112, 192]
    assert g_names["frame0_delta_f"] == [1, 3, 112, 192]

    reloaded = load_fp16_bundle(out_dir)
    assert reloaded.is_fused and reloaded.output_scale == 1

    g_bytes = artifacts["golden_vectors"].read_bytes()
    assert hashlib.sha256(g_bytes).hexdigest() == g_manifest["sha256"]
    g_map = {
        entry["name"]: torch.from_numpy(
            np.frombuffer(
                g_bytes[entry["offsetBytes"] : entry["offsetBytes"] + entry["byteLength"]],
                dtype="<f2",
            )
            .reshape(entry["shape"])
            .copy()
        ).to(torch.float32)
        for entry in g_manifest["vectors"]
    }
    with torch.no_grad():
        a0, df0, r1_0, r2_0 = reloaded(g_map["frame0_input"])
        a1, df1, r1_1, r2_1 = reloaded(
            g_map["frame1_input"],
            r1_0.to(torch.float16).to(torch.float32),
            r2_0.to(torch.float16).to(torch.float32),
        )
    for pred, ref in [
        (a0, g_map["frame0_alpha_logit"]),
        (df0, g_map["frame0_delta_f"]),
        (r1_0, g_map["frame0_r1"]),
        (r2_0, g_map["frame0_r2"]),
        (a1, g_map["frame1_alpha_logit"]),
        (df1, g_map["frame1_delta_f"]),
        (r1_1, g_map["frame1_r1"]),
        (r2_1, g_map["frame1_r2"]),
    ]:
        assert (pred - ref).abs().max().item() < 2e-2


@pytest.mark.parametrize(("h", "w"), [(112, 192), (144, 256), (192, 320)])
def test_v3_full_res_shapes_and_recurrence(h: int, w: int) -> None:
    torch.manual_seed(43)
    model = MicroMatte(variant="v3", pretrained_backbone=False).eval()
    x = torch.rand(2, 3, h, w)

    with torch.no_grad():
        a0, df0, r1_0, r2_0 = model(x)
        a1, df1, r1_1, r2_1 = model(x, r1_0, r2_0)

    assert model.output_scale == 1
    assert model.enc_channels == [16, 24, 40, 160]
    assert model.dec_channels == [64, 40, 24, 20]
    assert a0.shape == (2, 1, h, w)
    assert df0.shape == (2, 3, h, w)
    assert r1_0.shape == (2, 64, h // 16, w // 16)
    assert r2_0.shape == (2, 20, h // 8, w // 8)
    assert model.gru1.split_mode is False
    assert model.gru2.split_mode is True
    assert df0.min().item() >= -1.0 and df0.max().item() <= 1.0
    assert torch.isfinite(a0).all() and torch.isfinite(df0).all()
    assert a1.shape == a0.shape
    assert df1.shape == df0.shape
    assert (a1 - a0).abs().max().item() > 1e-6


def test_v3_torchvision_backbone_parity_and_export(tmp_path: Path) -> None:
    from torchvision.models import mobilenet_v3_large

    torch.manual_seed(53)
    tv_features = mobilenet_v3_large(weights=None).features[:14].eval()
    # Initialize BN running stats and affine params to non-trivial values so parity is thorough.
    gen = torch.Generator().manual_seed(59)
    with torch.no_grad():
        for mod in tv_features.modules():
            if isinstance(mod, torch.nn.BatchNorm2d):
                mod.weight.copy_(0.5 + torch.rand(mod.num_features, generator=gen))
                mod.bias.copy_(torch.randn(mod.num_features, generator=gen) * 0.25)
                assert mod.running_mean is not None and mod.running_var is not None
                mod.running_mean.copy_(torch.randn(mod.num_features, generator=gen) * 0.3)
                mod.running_var.copy_(0.5 + torch.rand(mod.num_features, generator=gen))

    model = MicroMatte(variant="v3", pretrained_backbone=False).eval()
    model._copy_v3_backbone_features(tv_features)

    x_norm = torch.randn(2, 3, 144, 256, generator=gen)
    with torch.no_grad():
        e0 = model.enc0(x_norm)
        e1 = model.enc1(e0)
        e2 = model.enc2(e1)
        e3_pre = e2
        for blk in model.enc3[:6]:
            e3_pre = blk(e3_pre)
        e3 = model.enc3[6](e3_pre)

        tv_e0 = tv_features[1](tv_features[0](x_norm))
        tv_e1 = tv_features[3](tv_features[2](tv_e0))
        tv_e2 = tv_features[6](tv_features[5](tv_features[4](tv_e1)))
        tv_e3_pre = tv_e2
        for idx in range(7, 13):
            tv_e3_pre = tv_features[idx](tv_e3_pre)

        tv_f13_dw = tv_features[13].block[1][0]
        tv_f13_dw.stride = (1, 1)
        tv_f13_dw.dilation = (2, 2)
        tv_f13_dw.padding = (4, 4)
        tv_e3 = tv_features[13](tv_e3_pre)

    for name, ours, ref in [
        ("enc0", e0, tv_e0),
        ("enc1", e1, tv_e1),
        ("enc2", e2, tv_e2),
        ("enc3_pre13", e3_pre, tv_e3_pre),
        ("enc3_dilated", e3, tv_e3),
    ]:
        diff = (ours - ref).abs().max().item()
        assert diff < 1e-5, f"{name} max_abs_diff={diff:.3e}"

    _randomize_bn_stats(model, seed=61)
    fused = model.fuse()
    assert fused.is_fused
    assert fused.enc3[6].dw.conv.dilation == (2, 2)
    assert fused.lraspp.ctx_dw.conv.dilation == (2, 2)

    stats = profile_model(fused, height=112, width=192)
    assert stats["fp16_bytes"] == stats["params"] * 2
    assert stats["state_fp16_bytes"] == (64 * 7 * 12 + 20 * 14 * 24) * 2

    out_dir = tmp_path / "bundle_v3"
    artifacts = export_fp16_bundle(model, out_dir, input_height=112, input_width=192, generate_golden=True)
    manifest = json.loads(artifacts["manifest"].read_text(encoding="utf-8"))
    assert manifest["variant"] == "v3"
    assert manifest["weights_file"] == "micromatte-v3.fp16.bin"
    assert manifest["architecture"]["output_scale"] == 1
    assert manifest["architecture"]["enc_channels"] == [16, 24, 40, 160]
    assert manifest["architecture"]["dec_channels"] == [64, 40, 24, 20]
    assert manifest["fuse_max_abs_diff"] < 1e-4

    ops_by_name = {op["name"]: op for op in manifest["ops"]}
    assert all("dilation" in op for op in manifest["ops"])
    assert ops_by_name["enc3.6.dw.conv"]["dilation"] == 2
    assert ops_by_name["enc3.6.dw.conv"]["padding"] == [4, 4]
    assert ops_by_name["lraspp.ctx_dw.conv"]["dilation"] == 2
    assert ops_by_name["lraspp.ctx_dw.conv"]["padding"] == [2, 2]
    assert ops_by_name["head.proj"]["inChannels"] == 16
    assert ops_by_name["head.proj"]["outChannels"] == 4

    g_manifest = json.loads(artifacts["golden_manifest"].read_text(encoding="utf-8"))
    assert g_manifest["variant"] == "v3"
    assert g_manifest["output_scale"] == 1
    g_names = {entry["name"]: entry["shape"] for entry in g_manifest["vectors"]}
    assert "frame0_tap_lraspp" in g_names
    assert "frame0_tap_dec4" in g_names
    assert g_names["frame0_alpha_logit"] == [1, 1, 112, 192]
    assert g_names["frame0_delta_f"] == [1, 3, 112, 192]
    assert g_names["frame0_r1"] == [1, 64, 7, 12]
    assert g_names["frame0_r2"] == [1, 20, 14, 24]

    reloaded = load_fp16_bundle(out_dir)
    assert reloaded.is_fused and reloaded.output_scale == 1

    g_bytes = artifacts["golden_vectors"].read_bytes()
    assert hashlib.sha256(g_bytes).hexdigest() == g_manifest["sha256"]
    g_map = {
        entry["name"]: torch.from_numpy(
            np.frombuffer(
                g_bytes[entry["offsetBytes"] : entry["offsetBytes"] + entry["byteLength"]],
                dtype="<f2",
            )
            .reshape(entry["shape"])
            .copy()
        ).to(torch.float32)
        for entry in g_manifest["vectors"]
    }
    with torch.no_grad():
        a0, df0, r1_0, r2_0 = reloaded(g_map["frame0_input"])
        a1, df1, r1_1, r2_1 = reloaded(
            g_map["frame1_input"],
            r1_0.to(torch.float16).to(torch.float32),
            r2_0.to(torch.float16).to(torch.float32),
        )
    for pred, ref in [
        (a0, g_map["frame0_alpha_logit"]),
        (df0, g_map["frame0_delta_f"]),
        (r1_0, g_map["frame0_r1"]),
        (r2_0, g_map["frame0_r2"]),
        (a1, g_map["frame1_alpha_logit"]),
        (df1, g_map["frame1_delta_f"]),
        (r1_1, g_map["frame1_r1"]),
        (r2_1, g_map["frame1_r2"]),
    ]:
        assert (pred - ref).abs().max().item() < 2e-2


def test_fast_guided_filter_dark_linear_edge_preservation() -> None:
    # Synthetic dark indoor hair strand in linear RGB (background ~0.06, hair ~0.01).
    guide = torch.full((1, 3, 64, 64), 0.06, dtype=torch.float32)
    guide[:, :, :, 32:] = 0.01
    gt_alpha = torch.zeros((1, 1, 64, 64), dtype=torch.float32)
    gt_alpha[:, :, :, 32:] = 1.0

    # Blurry coarse alpha ramp across the boundary.
    coarse = torch.zeros((1, 1, 64, 64), dtype=torch.float32)
    ramp = torch.linspace(0.0, 1.0, 16)
    coarse[:, :, :, 24:40] = ramp.view(1, 1, 1, 16)
    coarse[:, :, :, 40:] = 1.0

    fgf_v2 = FastGuidedFilter(radius=4, eps=1e-4, subsample=2, mode="luma", gamma_guide=True)
    fgf_old = FastGuidedFilter(radius=4, eps=1e-3, subsample=4, mode="luma", gamma_guide=False)

    out_v2 = fgf_v2(guide, coarse)
    out_old = fgf_old(guide, coarse)

    err_v2 = (out_v2 - gt_alpha).abs().mean().item()
    err_old = (out_old - gt_alpha).abs().mean().item()
    assert err_v2 < err_old, f"expected gamma FGF to preserve dark edges better: v2={err_v2:.4f} vs old={err_old:.4f}"
    # Verify sharp step directly across the boundary pixels x=31 vs x=32.
    jump_v2 = (out_v2[0, 0, 32, 32] - out_v2[0, 0, 32, 31]).item()
    jump_old = (out_old[0, 0, 32, 32] - out_old[0, 0, 32, 31]).item()
    assert jump_v2 > jump_old * 1.5
