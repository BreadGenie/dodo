from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, Protocol

import numpy as np
import torch
import torch.nn.functional as F

from micromatte.data import VIDEO_EXTENSIONS, _read_video_frames, srgb_to_linear

TeacherMode = Literal["ensemble", "rvm", "birefnet"]


class MattingTeacher(Protocol):
    name: str

    def predict_clip(self, frames_srgb_01: np.ndarray) -> np.ndarray:
        """Predict alpha mattes (T, H, W) float32 in [0, 1] from (T, H, W, 3) sRGB in [0, 1]."""
        ...


@dataclass
class ConsensusResult:
    alpha: np.ndarray
    confidence: np.ndarray
    kept_indices: np.ndarray
    frame_mean_confidence: np.ndarray
    frame_transition_disagreement: np.ndarray


def check_teacher_availability(mode: TeacherMode = "ensemble") -> dict[str, bool | str]:
    has_cv2 = importlib.util.find_spec("cv2") is not None
    has_imageio = importlib.util.find_spec("imageio") is not None
    has_transformers = importlib.util.find_spec("transformers") is not None
    has_torch_hub = hasattr(torch, "hub")
    has_mps = hasattr(torch.backends, "mps") and bool(torch.backends.mps.is_available())
    return {
        "mode": mode,
        "cuda_available": torch.cuda.is_available(),
        "mps_available": has_mps,
        "video_reader": has_cv2 or has_imageio,
        "cv2": has_cv2,
        "imageio": has_imageio,
        "rvm_available": has_torch_hub,
        "birefnet_available": has_transformers,
    }


def compute_consensus_alpha(
    alpha_birefnet: np.ndarray,
    alpha_rvm: np.ndarray,
    k: float = 8.0,
    birefnet_weight: float = 0.5,
    max_disagreement: float = 0.30,
    min_frame_confidence: float = 0.30,
) -> ConsensusResult:
    """Fuse two teacher alpha clips (T, H, W) and compute transition-band consensus confidence."""
    a_bi = np.clip(alpha_birefnet.astype(np.float32), 0.0, 1.0)
    a_rv = np.clip(alpha_rvm.astype(np.float32), 0.0, 1.0)
    if a_bi.shape != a_rv.shape:
        raise ValueError(f"Teacher alpha shapes mismatch: {a_bi.shape} vs {a_rv.shape}")

    w = float(np.clip(birefnet_weight, 0.0, 1.0))
    fused = w * a_bi + (1.0 - w) * a_rv
    disagreement = np.abs(a_bi - a_rv)
    confidence = np.exp(-float(k) * disagreement).astype(np.float32)

    transition = (fused > 0.05) & (fused < 0.95)
    t_count = a_bi.shape[0]
    frame_trans_dis = np.zeros(t_count, dtype=np.float32)
    frame_mean_conf = np.zeros(t_count, dtype=np.float32)
    for i in range(t_count):
        mask = transition[i]
        if np.any(mask):
            frame_trans_dis[i] = float(disagreement[i][mask].mean())
            frame_mean_conf[i] = float(confidence[i][mask].mean())
        else:
            frame_trans_dis[i] = float(disagreement[i].mean())
            frame_mean_conf[i] = float(confidence[i].mean())

    kept = np.nonzero(
        (frame_trans_dis <= max_disagreement) & (frame_mean_conf >= min_frame_confidence)
    )[0]
    if kept.size == 0:
        # Preserve single highest-confidence frame so downstream callers never receive empty shards.
        kept = np.array([int(np.argmax(frame_mean_conf))], dtype=np.int64)

    return ConsensusResult(
        alpha=fused.astype(np.float32),
        confidence=confidence,
        kept_indices=kept,
        frame_mean_confidence=frame_mean_conf,
        frame_transition_disagreement=frame_trans_dis,
    )


class RVMTeacher:
    """RobustVideoMatting ResNet50 teacher loaded via torch.hub."""

    name = "rvm_resnet50"

    def __init__(
        self,
        device: torch.device,
        backbone: str = "resnet50",
        downsample_ratio: float = 0.25,
        repo: str = "PeterL1n/RobustVideoMatting",
    ) -> None:
        self.device = device
        self.downsample_ratio = downsample_ratio
        self.model = torch.hub.load(repo, backbone, trust_repo=True)
        self.model.to(device).eval()

    @torch.inference_mode()
    def predict_clip(self, frames_srgb_01: np.ndarray) -> np.ndarray:
        rec = [None, None, None, None]
        alphas: list[np.ndarray] = []
        for i in range(frames_srgb_01.shape[0]):
            src = (
                torch.from_numpy(frames_srgb_01[i])
                .permute(2, 0, 1)
                .unsqueeze(0)
                .to(self.device, dtype=torch.float32)
            )
            _, pha, *rec = self.model(src, *rec, self.downsample_ratio)
            alphas.append(pha[0, 0].clamp(0.0, 1.0).cpu().numpy())
        return np.stack(alphas, axis=0)


class BiRefNetTeacher:
    """BiRefNet-matting teacher loaded via HuggingFace transformers."""

    name = "birefnet_matting"

    def __init__(
        self,
        device: torch.device,
        model_id: str = "ZhengPeng7/BiRefNet-matting",
        infer_size: int = 1024,
    ) -> None:
        try:
            from transformers import AutoModelForImageSegmentation  # type: ignore[import-not-found]
        except ImportError as exc:
            raise ImportError(
                "BiRefNet teacher requires `transformers` (`pip install transformers timm kornia`)."
            ) from exc

        self.device = device
        self.infer_size = infer_size
        self.model = AutoModelForImageSegmentation.from_pretrained(
            model_id, trust_remote_code=True
        )
        self.model.to(device).eval()
        self.mean = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
        self.std = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)

    @torch.inference_mode()
    def predict_clip(self, frames_srgb_01: np.ndarray) -> np.ndarray:
        _, orig_h, orig_w, _ = frames_srgb_01.shape
        alphas: list[np.ndarray] = []
        for i in range(frames_srgb_01.shape[0]):
            src = (
                torch.from_numpy(frames_srgb_01[i])
                .permute(2, 0, 1)
                .unsqueeze(0)
                .to(self.device, dtype=torch.float32)
            )
            inp = F.interpolate(
                src, size=(self.infer_size, self.infer_size), mode="bilinear", align_corners=False
            )
            inp = (inp - self.mean) / self.std
            out = self.model(inp)
            logits = out[-1] if isinstance(out, (list, tuple)) else out
            pha = torch.sigmoid(logits)
            pha = F.interpolate(pha, size=(orig_h, orig_w), mode="bilinear", align_corners=False)
            alphas.append(pha[0, 0].clamp(0.0, 1.0).cpu().numpy())
        return np.stack(alphas, axis=0)


def _resize_clip_srgb(frames_srgb: np.ndarray, target_h: int | None, target_w: int | None) -> np.ndarray:
    if target_h is None or target_w is None:
        return frames_srgb
    _, h, w, _ = frames_srgb.shape
    if h == target_h and w == target_w:
        return frames_srgb
    tensor = torch.from_numpy(frames_srgb).permute(0, 3, 1, 2).contiguous()
    resized = F.interpolate(tensor, size=(target_h, target_w), mode="bilinear", align_corners=False)
    return resized.permute(0, 2, 3, 1).contiguous().numpy()


def save_clip_shard(
    output_path: Path,
    frames_linear_tchw: np.ndarray,
    teacher_alphas_t1hw: np.ndarray,
    confidences_t1hw: np.ndarray,
    metadata: dict[str, object],
) -> Path:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output_path,
        frames=np.clip(frames_linear_tchw, 0.0, 1.0).astype(np.float16),
        teacher_alphas=np.clip(teacher_alphas_t1hw, 0.0, 1.0).astype(np.float16),
        confidences=np.clip(confidences_t1hw, 0.0, 1.0).astype(np.float16),
        metadata_json=np.array(json.dumps(metadata)),
    )
    return output_path


def _load_teachers(
    mode: TeacherMode,
    device: torch.device,
    rvm_backbone: str,
    birefnet_id: str,
    birefnet_size: int,
    strict: bool,
) -> tuple[MattingTeacher | None, MattingTeacher | None]:
    rvm: MattingTeacher | None = None
    birefnet: MattingTeacher | None = None

    if mode in {"ensemble", "rvm"}:
        try:
            rvm = RVMTeacher(device=device, backbone=rvm_backbone)
        except Exception as exc:
            if strict or mode == "rvm":
                raise RuntimeError(f"Failed to load RVM teacher: {exc}") from exc
            print(f"[distill] warning: RVM unavailable ({exc}); continuing with remaining teacher.", file=sys.stderr)

    if mode in {"ensemble", "birefnet"}:
        try:
            birefnet = BiRefNetTeacher(device=device, model_id=birefnet_id, infer_size=birefnet_size)
        except Exception as exc:
            if strict or mode == "birefnet":
                raise RuntimeError(f"Failed to load BiRefNet teacher: {exc}") from exc
            print(
                f"[distill] warning: BiRefNet unavailable ({exc}); continuing with remaining teacher.",
                file=sys.stderr,
            )

    if rvm is None and birefnet is None:
        raise RuntimeError(
            "No matting teacher could be loaded. Check network access and optional deps (`transformers`, `timm`)."
        )
    return rvm, birefnet


def distill_directory(
    input_dir: Path,
    output_dir: Path,
    teacher_mode: TeacherMode = "ensemble",
    device_str: str = "auto",
    max_frames: int = 300,
    shard_size: int = 32,
    height: int | None = None,
    width: int | None = None,
    consensus_k: float = 8.0,
    birefnet_weight: float = 0.5,
    max_disagreement: float = 0.30,
    min_frame_confidence: float = 0.30,
    rvm_backbone: str = "resnet50",
    birefnet_id: str = "ZhengPeng7/BiRefNet-matting",
    birefnet_size: int = 1024,
    strict: bool = False,
) -> dict[str, object]:
    if not input_dir.exists():
        raise FileNotFoundError(f"Input directory does not exist: {input_dir}")

    videos = sorted(p for p in input_dir.rglob("*") if p.is_file() and p.suffix.lower() in VIDEO_EXTENSIONS)
    if not videos:
        raise FileNotFoundError(f"No video files ({sorted(VIDEO_EXTENSIONS)}) found under: {input_dir}")

    if device_str == "auto":
        if torch.cuda.is_available():
            device = torch.device("cuda")
        elif hasattr(torch.backends, "mps") and bool(torch.backends.mps.is_available()):
            device = torch.device("mps")
        else:
            device = torch.device("cpu")
    else:
        device = torch.device(device_str)
    rvm, birefnet = _load_teachers(teacher_mode, device, rvm_backbone, birefnet_id, birefnet_size, strict)
    active_teachers = [t.name for t in (rvm, birefnet) if t is not None]

    output_dir.mkdir(parents=True, exist_ok=True)
    shard_records: list[dict[str, object]] = []
    shard_idx = 0

    for video_path in videos:
        raw_u8 = _read_video_frames(video_path, max_frames=max_frames)
        frames_srgb = raw_u8.astype(np.float32) / 255.0
        frames_srgb = _resize_clip_srgb(frames_srgb, height, width)

        alpha_rvm = rvm.predict_clip(frames_srgb) if rvm is not None else None
        alpha_bi = birefnet.predict_clip(frames_srgb) if birefnet is not None else None

        if alpha_bi is not None and alpha_rvm is not None:
            consensus = compute_consensus_alpha(
                alpha_bi,
                alpha_rvm,
                k=consensus_k,
                birefnet_weight=birefnet_weight,
                max_disagreement=max_disagreement,
                min_frame_confidence=min_frame_confidence,
            )
            alpha_out = consensus.alpha[consensus.kept_indices]
            conf_out = consensus.confidence[consensus.kept_indices]
            frames_kept = frames_srgb[consensus.kept_indices]
            kept_list = consensus.kept_indices.tolist()
            mean_conf = float(consensus.frame_mean_confidence[consensus.kept_indices].mean())
        else:
            single_alpha = alpha_bi if alpha_bi is not None else alpha_rvm
            assert single_alpha is not None
            alpha_out = single_alpha
            conf_out = np.full_like(single_alpha, 0.85 if alpha_bi is not None else 0.75, dtype=np.float32)
            frames_kept = frames_srgb
            kept_list = list(range(frames_kept.shape[0]))
            mean_conf = float(conf_out.mean())

        frames_lin_tchw = srgb_to_linear(
            torch.from_numpy(frames_kept).permute(0, 3, 1, 2).contiguous()
        ).numpy()

        for start in range(0, frames_lin_tchw.shape[0], max(1, shard_size)):
            end = min(start + max(1, shard_size), frames_lin_tchw.shape[0])
            shard_name = f"shard_{shard_idx:05d}.npz"
            shard_path = output_dir / shard_name
            meta: dict[str, object] = {
                "source": str(video_path.name),
                "teachers": active_teachers,
                "teacher_mode": teacher_mode,
                "num_frames": int(end - start),
                "kept_indices": kept_list[start:end],
                "mean_confidence": round(mean_conf, 5),
                "consensus_k": consensus_k,
            }
            save_clip_shard(
                shard_path,
                frames_lin_tchw[start:end],
                alpha_out[start:end, None, :, :],
                conf_out[start:end, None, :, :],
                meta,
            )
            shard_records.append({"shard": shard_name, **meta})
            shard_idx += 1

    manifest: dict[str, object] = {
        "input_dir": str(input_dir),
        "output_dir": str(output_dir),
        "teachers": active_teachers,
        "num_videos": len(videos),
        "num_shards": len(shard_records),
        "shards": shard_records,
    }
    (output_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Offline multi-teacher pseudo-labeling for MicroMatte webcam domain adaptation."
    )
    parser.add_argument("--input-dir", type=Path, required=False, help="Directory of raw webcam videos.")
    parser.add_argument("--output-dir", type=Path, required=False, help="Output directory for FP16 .npz shards.")
    parser.add_argument("--teacher", choices=["ensemble", "rvm", "birefnet"], default="ensemble")
    parser.add_argument("--device", default="auto", help="Torch device (auto, cuda, mps, cpu).")
    parser.add_argument("--max-frames", type=int, default=300, help="Maximum frames read per video.")
    parser.add_argument("--shard-size", type=int, default=32, help="Frames per output .npz shard.")
    parser.add_argument("--height", type=int, default=None, help="Optional output frame height.")
    parser.add_argument("--width", type=int, default=None, help="Optional output frame width.")
    parser.add_argument("--consensus-k", type=float, default=8.0, help="Exponential decay factor k.")
    parser.add_argument("--birefnet-weight", type=float, default=0.5, help="Blend weight for BiRefNet alpha.")
    parser.add_argument("--max-disagreement", type=float, default=0.30, help="Max mean transition disagreement.")
    parser.add_argument("--min-frame-confidence", type=float, default=0.30, help="Min mean frame confidence.")
    parser.add_argument("--rvm-backbone", default="resnet50", choices=["mobilenetv3", "resnet50"])
    parser.add_argument("--birefnet-id", default="ZhengPeng7/BiRefNet-matting")
    parser.add_argument("--birefnet-size", type=int, default=1024)
    parser.add_argument("--strict", action="store_true", help="Fail instead of falling back if a teacher fails.")
    parser.add_argument("--check", action="store_true", help="Print teacher/dependency availability and exit.")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    if args.check:
        print(json.dumps(check_teacher_availability(args.teacher), indent=2))
        return 0
    if args.input_dir is None or args.output_dir is None:
        print("error: --input-dir and --output-dir are required unless --check is used.", file=sys.stderr)
        return 2

    manifest = distill_directory(
        input_dir=args.input_dir,
        output_dir=args.output_dir,
        teacher_mode=args.teacher,
        device_str=args.device,
        max_frames=args.max_frames,
        shard_size=args.shard_size,
        height=args.height,
        width=args.width,
        consensus_k=args.consensus_k,
        birefnet_weight=args.birefnet_weight,
        max_disagreement=args.max_disagreement,
        min_frame_confidence=args.min_frame_confidence,
        rvm_backbone=args.rvm_backbone,
        birefnet_id=args.birefnet_id,
        birefnet_size=args.birefnet_size,
        strict=args.strict,
    )
    print(f"Wrote {manifest['num_shards']} shard(s) from {manifest['num_videos']} video(s) to {args.output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
