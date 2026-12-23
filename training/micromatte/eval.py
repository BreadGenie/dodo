from __future__ import annotations

import argparse
import json
import math
import time
from collections import deque
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Literal

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw
from torch.utils.data import DataLoader

from micromatte.data import (
    CompositeMattingDataset,
    SyntheticMattingDataset,
    WebcamDegradation,
    linear_to_srgb,
)
from micromatte.export import load_fp16_bundle
from micromatte.fgf import FastGuidedFilter
from micromatte.model import MicroMatte

_SOBEL_X = np.array([[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]], dtype=np.float32) / 4.0
_SOBEL_Y = np.array([[-1.0, -2.0, -1.0], [0.0, 0.0, 0.0], [1.0, 2.0, 1.0]], dtype=np.float32) / 4.0


def _to_hw(alpha: np.ndarray) -> np.ndarray:
    arr = np.asarray(alpha, dtype=np.float32)
    if arr.ndim == 3 and arr.shape[0] == 1:
        arr = arr[0]
    elif arr.ndim == 3 and arr.shape[-1] == 1:
        arr = arr[..., 0]
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D alpha matte, got shape {arr.shape}")
    return np.clip(arr, 0.0, 1.0)


def _conv2d_replicate_3x3(img: np.ndarray, kernel: np.ndarray) -> np.ndarray:
    padded = np.pad(img, ((1, 1), (1, 1)), mode="edge")
    out = np.zeros_like(img, dtype=np.float32)
    for dy in range(3):
        for dx in range(3):
            out += kernel[dy, dx] * padded[dy : dy + img.shape[0], dx : dx + img.shape[1]]
    return out


def compute_sad(pred: np.ndarray, gt: np.ndarray) -> float:
    """Standard matting SAD scaled by 1/1000."""
    p, g = _to_hw(pred), _to_hw(gt)
    return float(np.abs(p - g).sum() / 1000.0)


def compute_mad(pred: np.ndarray, gt: np.ndarray) -> float:
    p, g = _to_hw(pred), _to_hw(gt)
    return float(np.abs(p - g).mean())


def compute_mse(pred: np.ndarray, gt: np.ndarray) -> float:
    p, g = _to_hw(pred), _to_hw(gt)
    return float(np.square(p - g).mean())


def compute_grad_error(pred: np.ndarray, gt: np.ndarray) -> float:
    """Sobel gradient magnitude squared error scaled by 1/1000."""
    p, g = _to_hw(pred), _to_hw(gt)
    pgx = _conv2d_replicate_3x3(p, _SOBEL_X)
    pgy = _conv2d_replicate_3x3(p, _SOBEL_Y)
    ggx = _conv2d_replicate_3x3(g, _SOBEL_X)
    ggy = _conv2d_replicate_3x3(g, _SOBEL_Y)
    pmag = np.sqrt(pgx * pgx + pgy * pgy + 1e-12)
    gmag = np.sqrt(ggx * ggx + ggy * ggy + 1e-12)
    return float(np.square(pmag - gmag).sum() / 1000.0)


def _largest_component_mask(binary: np.ndarray) -> np.ndarray:
    try:
        from scipy import ndimage  # type: ignore[import-not-found]

        labeled, num = ndimage.label(binary)
        if num == 0:
            return np.zeros_like(binary, dtype=bool)
        counts = np.bincount(labeled.ravel())[1:]
        return labeled == (int(np.argmax(counts)) + 1)
    except ImportError:
        pass

    h, w = binary.shape
    visited = np.zeros((h, w), dtype=bool)
    best_pixels: list[tuple[int, int]] = []
    ys, xs = np.nonzero(binary)
    for sy, sx in zip(ys.tolist(), xs.tolist()):
        if visited[sy, sx]:
            continue
        q: deque[tuple[int, int]] = deque([(sy, sx)])
        visited[sy, sx] = True
        comp: list[tuple[int, int]] = []
        while q:
            y, x = q.popleft()
            comp.append((y, x))
            for ny, nx in ((y - 1, x), (y + 1, x), (y, x - 1), (y, x + 1)):
                if 0 <= ny < h and 0 <= nx < w and binary[ny, nx] and not visited[ny, nx]:
                    visited[ny, nx] = True
                    q.append((ny, nx))
        if len(comp) > len(best_pixels):
            best_pixels = comp
    out = np.zeros((h, w), dtype=bool)
    if best_pixels:
        rr, cc = zip(*best_pixels)
        out[list(rr), list(cc)] = True
    return out


def compute_conn_error(pred: np.ndarray, gt: np.ndarray, step: float = 0.1, p: float = 1.0) -> float:
    """Connectivity error approximated via threshold-sweep largest connected component agreement."""
    p_arr, g_arr = _to_hw(pred), _to_hw(gt)
    diff = np.abs(p_arr - g_arr)
    l_map = np.zeros_like(p_arr, dtype=np.float32)
    thresholds = np.arange(0.0, 1.0 + 1e-6, step)
    for thresh in thresholds:
        omega = _largest_component_mask((p_arr >= thresh) & (g_arr >= thresh))
        l_map[~omega & (diff >= 0.15)] = np.maximum(
            l_map[~omega & (diff >= 0.15)], float(thresh)
        )
    phi_p = np.clip((p_arr - l_map) / np.maximum(1.0 - l_map, 1e-6), 0.0, 1.0)
    phi_g = np.clip((g_arr - l_map) / np.maximum(1.0 - l_map, 1e-6), 0.0, 1.0)
    return float(np.power(np.abs(phi_p - phi_g), p).sum() / 1000.0)


def compute_dtssd(
    pred_t: np.ndarray,
    pred_prev: np.ndarray,
    gt_t: np.ndarray,
    gt_prev: np.ndarray,
) -> float:
    """Temporal consistency error dtSSD scaled by 100 (standard video matting unit)."""
    pt, pp = _to_hw(pred_t), _to_hw(pred_prev)
    gt, gp = _to_hw(gt_t), _to_hw(gt_prev)
    dt_diff = (pt - pp) - (gt - gp)
    return float(math.sqrt(float(np.square(dt_diff).mean())) * 100.0)


def compute_frame_metrics(
    pred: np.ndarray,
    gt: np.ndarray,
    pred_prev: np.ndarray | None = None,
    gt_prev: np.ndarray | None = None,
) -> dict[str, float]:
    out = {
        "SAD": compute_sad(pred, gt),
        "MAD": compute_mad(pred, gt),
        "MSE": compute_mse(pred, gt),
        "Grad": compute_grad_error(pred, gt),
        "Conn": compute_conn_error(pred, gt),
    }
    if pred_prev is not None and gt_prev is not None:
        out["dtSSD"] = compute_dtssd(pred, pred_prev, gt, gt_prev)
    return out


def format_markdown_table(results: dict[str, dict[str, float]]) -> str:
    cols = ["SAD", "MAD", "MSE", "Grad", "Conn", "dtSSD"]
    header = "| Method | " + " | ".join(cols) + " |"
    sep = "| --- | " + " | ".join("---:" for _ in cols) + " |"
    rows = [header, sep]
    for name, metrics in results.items():
        vals = [f"{metrics[c]:.4f}" if c in metrics else "n/a" for c in cols]
        rows.append(f"| {name} | " + " | ".join(vals) + " |")
    return "\n".join(rows)


def _tensor_rgb_to_pil(rgb_linear_chw: torch.Tensor) -> Image.Image:
    srgb = linear_to_srgb(rgb_linear_chw.detach().cpu().clamp(0.0, 1.0))
    arr = (srgb.permute(1, 2, 0).numpy() * 255.0).round().astype(np.uint8)
    return Image.fromarray(arr, mode="RGB")


def _alpha_to_pil(alpha_hw: np.ndarray) -> Image.Image:
    arr = (np.clip(_to_hw(alpha_hw), 0.0, 1.0) * 255.0).round().astype(np.uint8)
    return Image.fromarray(np.stack([arr, arr, arr], axis=-1), mode="RGB")


def save_visual_grid(
    rows: list[dict[str, Image.Image]],
    output_path: Path,
) -> Path:
    if not rows:
        raise ValueError("No rows provided to save_visual_grid.")
    labels = list(rows[0].keys())
    cell_w, cell_h = next(iter(rows[0].values())).size
    header_h = 24
    pad = 4
    canvas_w = len(labels) * cell_w + (len(labels) + 1) * pad
    canvas_h = header_h + len(rows) * cell_h + (len(rows) + 1) * pad
    canvas = Image.new("RGB", (canvas_w, canvas_h), (24, 24, 28))
    draw = ImageDraw.Draw(canvas)

    for c_idx, label in enumerate(labels):
        draw.text((pad + c_idx * (cell_w + pad) + 4, 5), label, fill=(235, 235, 240))

    for r_idx, row in enumerate(rows):
        y = header_h + pad + r_idx * (cell_h + pad)
        for c_idx, label in enumerate(labels):
            x = pad + c_idx * (cell_w + pad)
            canvas.paste(row[label].resize((cell_w, cell_h)), (x, y))

    output_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(output_path)
    return output_path


def _try_load_mediapipe():
    try:
        import mediapipe as mp  # type: ignore[import-not-found]

        return mp.solutions.selfie_segmentation.SelfieSegmentation(model_selection=1)
    except Exception:
        return None


def _run_mediapipe(segmenter: Any, frame_linear_chw: torch.Tensor) -> np.ndarray:
    pil = _tensor_rgb_to_pil(frame_linear_chw)
    arr = np.asarray(pil, dtype=np.uint8)
    result = segmenter.process(arr)
    return np.clip(result.segmentation_mask.astype(np.float32), 0.0, 1.0)


def _load_model_from_source(
    checkpoint_path: Path | None,
    bundle_dir: Path | None,
    variant: Literal["s", "m", "v2", "v25", "v3"],
    device: torch.device,
) -> MicroMatte:
    if bundle_dir is not None:
        return load_fp16_bundle(bundle_dir).to(device).eval()

    model = MicroMatte(variant=variant)
    if checkpoint_path is not None:
        payload = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        if payload.get("fused", False):
            model = model.fuse()
        if "ema" in payload and "shadow" in payload["ema"]:
            model.load_state_dict(payload["ema"]["shadow"], strict=True)
        elif "model" in payload:
            model.load_state_dict(payload["model"], strict=True)
        else:
            model.load_state_dict(payload, strict=True)
    return model.to(device).eval()


@torch.inference_mode()
def evaluate_model(
    model: MicroMatte,
    dataset: Any,
    *,
    device: torch.device | None = None,
    max_clips: int = 8,
    infer_height: int | None = None,
    infer_width: int | None = None,
    fgf_radius: int = 2,
    fgf_eps: float = 1e-4,
    fgf_subsample: int = 1,
    fgf_mode: Literal["luma", "rgb"] = "rgb",
    compare_mediapipe: bool = False,
    save_grid_path: Path | None = None,
    grid_rows: int = 4,
) -> tuple[dict[str, dict[str, float]], str]:
    dev = device or next(model.parameters()).device
    model = model.to(dev).eval()
    fgf = FastGuidedFilter(
        radius=fgf_radius,
        eps=fgf_eps,
        subsample=fgf_subsample,
        mode=fgf_mode,
        gamma_guide=True,
    ).to(dev)

    mp_seg = _try_load_mediapipe() if compare_mediapipe else None
    if compare_mediapipe and mp_seg is None:
        print("[eval] warning: mediapipe is not installed; skipping side-by-side comparison.")

    loader = DataLoader(dataset, batch_size=1, shuffle=False, num_workers=0)
    buckets: dict[str, list[dict[str, float]]] = {"MicroMatte (coarse 1/2x)": [], "MicroMatte (FGF full)": []}
    if mp_seg is not None:
        buckets["MediaPipe Selfie"] = []

    visual_rows: list[dict[str, Image.Image]] = []

    for c_idx, batch in enumerate(loader):
        if c_idx >= max_clips:
            break
        frames = batch["frames"].to(dev)
        alphas = batch["alphas"].to(dev)
        _, t, _, h, w = frames.shape

        r1: torch.Tensor | None = None
        r2: torch.Tensor | None = None
        prev_coarse: np.ndarray | None = None
        prev_fgf: np.ndarray | None = None
        prev_mp: np.ndarray | None = None
        prev_gt: np.ndarray | None = None

        for ti in range(t):
            frame_t = frames[:, ti]
            gt_t = alphas[0, ti, 0].cpu().numpy()

            model_in = (
                F.interpolate(frame_t, size=(infer_height, infer_width), mode="bilinear", align_corners=False)
                if (infer_height is not None and infer_width is not None and (infer_height, infer_width) != (h, w))
                else frame_t
            )
            alpha_logit, _, r1, r2 = model(model_in, r1, r2)
            coarse = torch.sigmoid(alpha_logit)
            fgf_out = fgf(frame_t, coarse)
            coarse_up = F.interpolate(coarse, size=(h, w), mode="bilinear", align_corners=False)

            coarse_np = coarse_up[0, 0].cpu().numpy()
            fgf_np = fgf_out[0, 0].cpu().numpy()

            buckets["MicroMatte (coarse 1/2x)"].append(compute_frame_metrics(coarse_np, gt_t, prev_coarse, prev_gt))
            buckets["MicroMatte (FGF full)"].append(compute_frame_metrics(fgf_np, gt_t, prev_fgf, prev_gt))

            mp_np: np.ndarray | None = None
            if mp_seg is not None:
                mp_np = _run_mediapipe(mp_seg, frame_t[0])
                buckets["MediaPipe Selfie"].append(compute_frame_metrics(mp_np, gt_t, prev_mp, prev_gt))

            if save_grid_path is not None and len(visual_rows) < grid_rows and ti == t // 2:
                row = {
                    "Input": _tensor_rgb_to_pil(frame_t[0]),
                    "GT": _alpha_to_pil(gt_t),
                    "Coarse 1/2x": _alpha_to_pil(coarse_np),
                    "FGF Full": _alpha_to_pil(fgf_np),
                }
                if mp_np is not None:
                    row["MediaPipe"] = _alpha_to_pil(mp_np)
                visual_rows.append(row)

            prev_coarse, prev_fgf, prev_mp, prev_gt = coarse_np, fgf_np, mp_np, gt_t

    if mp_seg is not None:
        mp_seg.close()

    aggregated: dict[str, dict[str, float]] = {}
    for method, items in buckets.items():
        if not items:
            continue
        keys = set().union(*(d.keys() for d in items))
        aggregated[method] = {
            k: round(float(np.mean([d[k] for d in items if k in d])), 6) for k in sorted(keys)
        }

    table = format_markdown_table(aggregated)
    if save_grid_path is not None and visual_rows:
        save_visual_grid(visual_rows, save_grid_path)
    return aggregated, table


@torch.inference_mode()
def run_state_drift_test(
    model: MicroMatte,
    steps: int = 108_000,
    input_height: int = 112,
    input_width: int = 192,
    device: torch.device | None = None,
    max_norm: float = 1e4,
    use_fp16: bool = True,
    seed: int = 123,
) -> dict[str, Any]:
    """Run continuous streaming steps checking NaN/Inf absence and bounded recurrent state norms."""
    dev = device or next(model.parameters()).device
    run_model = model if model.is_fused else model.fuse()
    run_dtype = torch.float16 if (use_fp16 and dev.type in {"cuda", "mps"}) else torch.float32
    run_model = run_model.to(device=dev, dtype=run_dtype).eval()

    gen = torch.Generator(device="cpu").manual_seed(seed)
    base = torch.rand(1, 3, input_height, input_width, generator=gen, dtype=torch.float32).to(dev)
    r1: torch.Tensor | None = None
    r2: torch.Tensor | None = None

    r1_max_norm = 0.0
    r2_max_norm = 0.0
    r1_final_norm = 0.0
    r2_final_norm = 0.0
    non_finite = 0
    t0 = time.perf_counter()

    for step in range(steps):
        wave = 0.15 * math.sin(step * 0.017)
        noise = (torch.randn(1, 3, input_height, input_width, generator=gen, dtype=torch.float32).to(dev)) * 0.02
        frame = (base + wave + noise).clamp(0.0, 1.0)
        if use_fp16:
            frame = frame.to(torch.float16).to(run_dtype)

        alpha_logit, delta_f, r1, r2 = run_model(frame, r1, r2)
        if use_fp16 and run_dtype == torch.float32:
            r1 = r1.to(torch.float16).to(torch.float32)
            r2 = r2.to(torch.float16).to(torch.float32)

        for out in (alpha_logit, delta_f, r1, r2):
            if not bool(torch.isfinite(out).all().item()):
                non_finite += 1

        r1_norm = float(torch.linalg.vector_norm(r1.float()).item())
        r2_norm = float(torch.linalg.vector_norm(r2.float()).item())
        r1_max_norm = max(r1_max_norm, r1_norm)
        r2_max_norm = max(r2_max_norm, r2_norm)
        r1_final_norm = r1_norm
        r2_final_norm = r2_norm

        if non_finite > 0:
            break

    elapsed = time.perf_counter() - t0
    passed = (non_finite == 0) and (r1_max_norm <= max_norm) and (r2_max_norm <= max_norm)
    return {
        "passed": passed,
        "steps": steps,
        "non_finite_count": non_finite,
        "r1_max_norm": round(r1_max_norm, 6),
        "r2_max_norm": round(r2_max_norm, 6),
        "r1_final_norm": round(r1_final_norm, 6),
        "r2_final_norm": round(r2_final_norm, 6),
        "max_norm_limit": max_norm,
        "elapsed_s": round(elapsed, 3),
    }


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate MicroMatte quality and recurrent state stability.")
    parser.add_argument("--checkpoint", type=Path, default=None, help="Path to .pt checkpoint.")
    parser.add_argument("--bundle-dir", type=Path, default=None, help="Path to exported FP16 bundle directory.")
    parser.add_argument("--variant", choices=["s", "m", "v2", "v25", "v3"], default="s")
    parser.add_argument("--fgf-radius", type=int, default=2)
    parser.add_argument("--fgf-eps", type=float, default=1e-4)
    parser.add_argument("--fgf-subsample", type=int, default=1)
    parser.add_argument("--fgf-mode", choices=["luma", "rgb"], default="rgb")
    parser.add_argument("--fg-roots", nargs="*", default=[])
    parser.add_argument("--bg-roots", nargs="*", default=[])
    parser.add_argument("--height", type=int, default=112)
    parser.add_argument("--width", type=int, default=192)
    parser.add_argument("--infer-height", type=int, default=None, help="Optional CNN input height (e.g. 112) while FGF guides at height x width.")
    parser.add_argument("--infer-width", type=int, default=None, help="Optional CNN input width (e.g. 192) while FGF guides at height x width.")
    parser.add_argument("--clip-len", type=int, default=8)
    parser.add_argument("--max-clips", type=int, default=8)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--compare-mediapipe", action="store_true")
    parser.add_argument("--save-grid", type=Path, default=None)
    parser.add_argument("--report-md", type=Path, default=None)
    parser.add_argument("--drift-steps", type=int, default=0, help="If > 0, run N-step FP16 state drift test.")
    parser.add_argument("--drift-max-norm", type=float, default=1e4)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    if args.device == "auto":
        if torch.cuda.is_available():
            device = torch.device("cuda")
        elif hasattr(torch.backends, "mps") and bool(torch.backends.mps.is_available()):
            device = torch.device("mps")
        else:
            device = torch.device("cpu")
    else:
        device = torch.device(args.device)
    model = _load_model_from_source(args.checkpoint, args.bundle_dir, args.variant, device)

    if args.fg_roots and args.bg_roots:
        dataset: Any = CompositeMattingDataset(
            fg_roots=args.fg_roots,
            bg_roots=args.bg_roots,
            clip_length=args.clip_len,
            height=args.height,
            width=args.width,
            degradation=WebcamDegradation(strength=0.35),
        )
    else:
        dataset = SyntheticMattingDataset(
            num_samples=max(2, args.max_clips),
            clip_length=args.clip_len,
            height=args.height,
            width=args.width,
            degradation=WebcamDegradation(strength=0.35, use_pil_jpeg=False),
            seed=2025,
        )

    metrics, table = evaluate_model(
        model,
        dataset,
        device=device,
        max_clips=args.max_clips,
        infer_height=args.infer_height,
        infer_width=args.infer_width,
        fgf_radius=args.fgf_radius,
        fgf_eps=args.fgf_eps,
        fgf_subsample=args.fgf_subsample,
        fgf_mode=args.fgf_mode,
        compare_mediapipe=args.compare_mediapipe,
        save_grid_path=args.save_grid,
    )
    print(table)
    if args.report_md is not None:
        args.report_md.parent.mkdir(parents=True, exist_ok=True)
        args.report_md.write_text(table + "\n", encoding="utf-8")

    exit_code = 0
    if args.drift_steps > 0:
        drift = run_state_drift_test(
            model,
            steps=args.drift_steps,
            input_height=args.height,
            input_width=args.width,
            device=device,
            max_norm=args.drift_max_norm,
        )
        print("\nState-Drift Stress Test:")
        print(json.dumps(drift, indent=2))
        if not drift["passed"]:
            exit_code = 1
    _ = metrics
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
