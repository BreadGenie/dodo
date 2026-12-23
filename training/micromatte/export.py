from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from torch import Tensor

from .model import ConvBNAct, MicroMatte, RepConv3x3

ALIGNMENT_BYTES = 16


def _align_up(offset: int, alignment: int = ALIGNMENT_BYTES) -> int:
    rem = offset % alignment
    return offset if rem == 0 else offset + (alignment - rem)


def _write_aligned_fp16_tensors(
    named_tensors: list[tuple[str, Tensor]],
    out_path: Path,
) -> tuple[list[dict[str, Any]], int, str]:
    buf = bytearray()
    entries: list[dict[str, Any]] = []

    for name, tensor in named_tensors:
        arr = tensor.detach().to(device="cpu", dtype=torch.float16).contiguous().numpy()
        arr_le = np.ascontiguousarray(arr, dtype="<f2")
        raw = arr_le.tobytes()

        offset = _align_up(len(buf), ALIGNMENT_BYTES)
        if offset > len(buf):
            buf.extend(b"\x00" * (offset - len(buf)))
        buf.extend(raw)

        entries.append(
            {
                "name": name,
                "shape": list(tensor.shape),
                "dtype": "float16",
                "offsetBytes": offset,
                "byteLength": len(raw),
            }
        )

    final_len = _align_up(len(buf), ALIGNMENT_BYTES)
    if final_len > len(buf):
        buf.extend(b"\x00" * (final_len - len(buf)))

    out_path.write_bytes(buf)
    sha256 = hashlib.sha256(buf).hexdigest()
    return entries, len(buf), sha256


def _conv_meta(name: str, conv: nn.Conv2d, input_shape: list[int], output_shape: list[int], act: str = "none") -> dict[str, Any]:
    return {
        "name": name,
        "op": "conv2d",
        "inShape": input_shape,
        "outShape": output_shape,
        "inChannels": conv.in_channels,
        "outChannels": conv.out_channels,
        "kernelSize": list(conv.kernel_size),
        "stride": list(conv.stride),
        "padding": list(conv.padding),
        "dilation": int(conv.dilation[0]),
        "groups": conv.groups,
        "activation": act,
        "weight": f"{name}.weight",
        "bias": f"{name}.bias" if conv.bias is not None else None,
    }


def _collect_ops_metadata(model: MicroMatte, input_height: int, input_width: int) -> list[dict[str, Any]]:
    ops: list[dict[str, Any]] = []
    shapes: dict[int, list[int]] = {}
    hooks: list[torch.utils.hooks.RemovableHandle] = []

    module_to_name = {m: n for n, m in model.named_modules()}
    act_by_conv: dict[str, str] = {}
    for name, mod in model.named_modules():
        if isinstance(mod, ConvBNAct):
            act_by_conv[f"{name}.conv"] = mod.act_name
        elif isinstance(mod, RepConv3x3):
            act_by_conv[f"{name}.fused_conv"] = mod.act_name

    def _hook(module: nn.Module, inputs: tuple[Any, ...], output: Any) -> None:
        name = module_to_name[module]
        if isinstance(module, nn.Conv2d) and isinstance(output, Tensor):
            in_shape = list(inputs[0].shape) if inputs and isinstance(inputs[0], Tensor) else []
            out_shape = list(output.shape)
            ops.append(
                _conv_meta(
                    name=name,
                    conv=module,
                    input_shape=in_shape,
                    output_shape=out_shape,
                    act=act_by_conv.get(name, "none"),
                )
            )
            shapes[id(output)] = out_shape

    for mod in model.modules():
        if isinstance(mod, nn.Conv2d):
            hooks.append(mod.register_forward_hook(_hook))

    try:
        x = torch.zeros(1, 3, input_height, input_width, dtype=torch.float32)
        with torch.no_grad():
            model(x)
    finally:
        for hook in hooks:
            hook.remove()

    return ops


def _make_fp16_simulated_model(fused: MicroMatte) -> MicroMatte:
    sim = copy.deepcopy(fused).eval()
    with torch.no_grad():
        for p in sim.parameters():
            p.copy_(p.to(torch.float16).to(torch.float32))
    return sim


def _generate_golden_vectors(
    fused: MicroMatte,
    output_dir: Path,
    input_height: int,
    input_width: int,
) -> tuple[Path, Path]:
    sim = _make_fp16_simulated_model(fused)
    gen = torch.Generator(device="cpu").manual_seed(42)

    frame0_in = torch.rand(1, 3, input_height, input_width, generator=gen, dtype=torch.float32)
    frame0_in_q = frame0_in.to(torch.float16).to(torch.float32)

    delta = (torch.rand(1, 3, input_height, input_width, generator=gen, dtype=torch.float32) - 0.5) * 0.1
    frame1_in = (frame0_in + delta).clamp(0.0, 1.0)
    frame1_in_q = frame1_in.to(torch.float16).to(torch.float32)

    with torch.no_grad():
        f0_alpha, f0_df, f0_r1, f0_r2, f0_taps = sim._forward_with_taps(frame0_in_q, None, None)
        f1_alpha, f1_df, f1_r1, f1_r2, f1_taps = sim._forward_with_taps(
            frame1_in_q,
            f0_r1.to(torch.float16).to(torch.float32),
            f0_r2.to(torch.float16).to(torch.float32),
        )

    named_vectors: list[tuple[str, Tensor]] = [
        ("frame0_input", frame0_in_q),
        ("frame0_alpha_logit", f0_alpha),
        ("frame0_delta_f", f0_df),
        ("frame0_r1", f0_r1),
        ("frame0_r2", f0_r2),
        ("frame1_input", frame1_in_q),
        ("frame1_alpha_logit", f1_alpha),
        ("frame1_delta_f", f1_df),
        ("frame1_r1", f1_r1),
        ("frame1_r2", f1_r2),
    ]
    for tap_name, tap_tensor in f0_taps.items():
        named_vectors.append((f"frame0_tap_{tap_name}", tap_tensor))
    for tap_name, tap_tensor in f1_taps.items():
        named_vectors.append((f"frame1_tap_{tap_name}", tap_tensor))

    vec_path = output_dir / "golden_vectors.bin"
    entries, byte_length, sha256 = _write_aligned_fp16_tensors(named_vectors, vec_path)

    golden_manifest = {
        "version": 1,
        "variant": fused.variant,
        "output_scale": fused.output_scale,
        "input_height": input_height,
        "input_width": input_width,
        "precision": "fp16_weights_fp32_acc",
        "alignment_bytes": ALIGNMENT_BYTES,
        "vectors_file": vec_path.name,
        "sha256": sha256,
        "byte_length": byte_length,
        "vectors": entries,
    }
    manifest_path = output_dir / "golden_manifest.json"
    manifest_path.write_text(json.dumps(golden_manifest, indent=2) + "\n", encoding="utf-8")
    return vec_path, manifest_path


def export_fp16_bundle(
    model: MicroMatte,
    output_dir: str | Path,
    input_height: int = 112,
    input_width: int = 192,
    generate_golden: bool = True,
) -> dict[str, Path]:
    if input_height % 16 != 0 or input_width % 16 != 0:
        raise ValueError(f"Export dimensions must be divisible by 16, got ({input_height}, {input_width})")

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    eval_model = copy.deepcopy(model).to(device="cpu", dtype=torch.float32).eval()
    fused = eval_model.fuse()

    # Verify exact numerical equivalence between unfused eval model and fused model.
    gen = torch.Generator(device="cpu").manual_seed(0)
    probe = torch.rand(1, 3, input_height, input_width, generator=gen, dtype=torch.float32)
    with torch.no_grad():
        a_ref, f_ref, r1_ref, r2_ref = eval_model(probe)
        a_fus, f_fus, r1_fus, r2_fus = fused(probe)
    max_diff = max(
        (a_ref - a_fus).abs().max().item(),
        (f_ref - f_fus).abs().max().item(),
        (r1_ref - r1_fus).abs().max().item(),
        (r2_ref - r2_fus).abs().max().item(),
    )
    if max_diff >= 5e-4:
        raise RuntimeError(f"Fused parity check failed: max_abs_diff={max_diff:.3e} >= 5e-4")

    weights_path = out_dir / f"micromatte-{fused.variant}.fp16.bin"
    named_params = list(fused.state_dict().items())
    tensor_entries, byte_length, sha256 = _write_aligned_fp16_tensors(named_params, weights_path)
    ops_meta = _collect_ops_metadata(fused, input_height, input_width)

    manifest: dict[str, Any] = {
        "version": 1,
        "model": "micromatte",
        "variant": fused.variant,
        "architecture": {
            "enc_channels": fused.enc_channels,
            "dec_channels": fused.dec_channels,
            "r1_channels": fused.r1_channels,
            "r2_channels": fused.r2_channels,
            "output_scale": fused.output_scale,
            "input_height": input_height,
            "input_width": input_width,
            "alignment_bytes": ALIGNMENT_BYTES,
        },
        "weights_file": weights_path.name,
        "sha256": sha256,
        "byte_length": byte_length,
        "fuse_max_abs_diff": max_diff,
        "tensors": tensor_entries,
        "ops": ops_meta,
    }

    manifest_path = out_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    result: dict[str, Path] = {
        "weights": weights_path,
        "manifest": manifest_path,
    }

    if generate_golden:
        vec_path, golden_manifest_path = _generate_golden_vectors(
            fused,
            out_dir,
            input_height,
            input_width,
        )
        result["golden_vectors"] = vec_path
        result["golden_manifest"] = golden_manifest_path

    return result


def load_fp16_bundle(bundle_dir: str | Path) -> MicroMatte:
    bdir = Path(bundle_dir)
    manifest_path = bdir / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    if manifest.get("version") != 1:
        raise ValueError(f"Unsupported bundle manifest version: {manifest.get('version')}")

    weights_path = bdir / manifest["weights_file"]
    raw_bytes = weights_path.read_bytes()
    actual_sha = hashlib.sha256(raw_bytes).hexdigest()
    expected_sha = manifest["sha256"]
    if actual_sha != expected_sha:
        raise ValueError(f"SHA-256 mismatch for {weights_path.name}: expected {expected_sha}, got {actual_sha}")

    variant = manifest["variant"]
    model = MicroMatte(variant=variant).fuse().eval()
    state_dict: dict[str, Tensor] = {}

    for entry in manifest["tensors"]:
        name = entry["name"]
        shape = tuple(entry["shape"])
        offset = int(entry["offsetBytes"])
        byte_len = int(entry["byteLength"])
        if entry["dtype"] != "float16":
            raise ValueError(f"Unsupported tensor dtype for {name}: {entry['dtype']}")
        chunk = raw_bytes[offset : offset + byte_len]
        if len(chunk) != byte_len:
            raise ValueError(f"Truncated tensor bytes for {name}")
        arr = np.frombuffer(chunk, dtype="<f2").reshape(shape).copy()
        state_dict[name] = torch.from_numpy(arr).to(dtype=torch.float32)

    model.load_state_dict(state_dict, strict=True)
    return model
