"""Evaluate a FlashMotion S2G checkpoint on the BEAT2 full25 test split."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from data import EXPECTED_COUNTS, Standardizer, decode_motion, sha256
from evaluation import SemTalkEvaluator, manifest_records, rollout_frames
from loss import matrix_to_rotation_6d, rotation_6d_to_matrix
from model import GestureM2D


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--cache-root", type=Path, required=True)
    parser.add_argument("--raw-root", type=Path, required=True)
    parser.add_argument("--metric-assets", type=Path, required=True)
    parser.add_argument("--encoder-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--split", choices=("val", "test"), default="test")
    parser.add_argument("--steps", type=int, default=1, choices=(1, 4))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cuda:0")
    return parser.parse_args()


def set_deterministic_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False


def project_rotations(
    value: torch.Tensor, normalizer: Standardizer
) -> torch.Tensor:
    mean = torch.as_tensor(normalizer.mean, device=value.device)
    std = torch.as_tensor(normalizer.std, device=value.device)
    physical = value * std + mean
    rotations = physical[..., : 55 * 6].reshape(*physical.shape[:-1], 55, 6)
    projected = matrix_to_rotation_6d(rotation_6d_to_matrix(rotations)).flatten(
        -2
    )
    return (torch.cat((projected, physical[..., -3:]), -1) - mean) / std


def main() -> None:
    args = parse_args()
    checkpoint_path = args.checkpoint.resolve()
    cache_root = args.cache_root.resolve()
    raw_root = args.raw_root.resolve()
    output_dir = args.output.resolve()
    predictions_dir = output_dir / f"predictions_step{args.steps}"
    predictions_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)

    set_deterministic_seed(args.seed)
    manifest = json.loads((cache_root / "manifest.json").read_text(encoding="utf-8"))
    normalizer = Standardizer.load(cache_root / "stats_full55.npz")
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
    arch = ckpt.get("architecture", {})
    model = (
        GestureM2D(
            mode="full55",
            hidden_size=int(arch.get("hidden_size", 512)),
            condition_layers=int(arch.get("condition_layers", 4)),
            motion_layers=int(arch.get("motion_layers", 8)),
            dropout=float(arch.get("dropout", 0.1)),
        )
        .to(device)
        .eval()
    )
    model.load_state_dict(ckpt["model"], strict=True)

    records = manifest_records(manifest, args.split, EXPECTED_COUNTS[args.split])
    checkpoint_digest = sha256(checkpoint_path)
    normalizer_digest = sha256(cache_root / "stats_full55.npz")

    with torch.inference_mode():
        for record in records:
            ident = record["id"]
            with np.load(cache_root / f"{ident}.npz", allow_pickle=False) as archive:
                frames = int(
                    record.get(
                        "frames",
                        record.get(
                            "evaluation_frames",
                            rollout_frames(len(archive["audio"])),
                        ),
                    )
                )
                audio = torch.as_tensor(
                    archive["audio"][:frames].astype(np.float32)[None],
                    device=device,
                )
                text = torch.as_tensor(
                    archive["text"][:frames].astype(np.float32)[None],
                    device=device,
                )
                betas = archive["betas"].copy()
            # Deterministic per-clip seed shared across 1-step and 4-step settings.
            clip_seed = args.seed + int(
                hashlib.sha256(ident.encode()).hexdigest()[:8], 16
            )
            generator = torch.Generator(device=device).manual_seed(clip_seed)
            noise = torch.randn(
                1, frames, model.motion_dim, generator=generator, device=device
            )
            prediction = model.sample(
                noise,
                steps=args.steps,
                project_func=lambda v: project_rotations(v, normalizer),
                audio=audio,
                text=text,
                person_id=torch.tensor(
                    [int(ident.split("_", 1)[0])], device=device
                ),
                padding_mask=torch.ones(
                    1, frames, dtype=torch.bool, device=device
                ),
            )
            physical = normalizer.denormalize(
                prediction[0].float().cpu().numpy()
            )
            physical[0, -3:-1] = 0
            poses, trans = decode_motion(physical, "full55")
            destination = predictions_dir / f"res_{ident}.npz"
            temporary = destination.with_suffix(".npz.tmp")
            with temporary.open("wb") as handle:
                np.savez_compressed(
                    handle,
                    poses=poses,
                    trans=trans,
                    betas=betas,
                    expressions=np.zeros((frames, 100), dtype=np.float32),
                    mocap_frame_rate=np.asarray(30),
                    source_id=np.asarray(ident),
                    model_pose_policy=np.asarray("full55"),
                    seed_pose_used=np.asarray(False),
                    checkpoint_sha256=np.asarray(checkpoint_digest),
                    normalizer_sha256=np.asarray(normalizer_digest),
                    sampling_step=np.asarray(args.steps),
                    sampling_seed=np.asarray(clip_seed),
                )
            os.replace(temporary, destination)

    evaluator = SemTalkEvaluator(
        args.metric_assets, args.encoder_dir, device=str(device)
    )
    result = evaluator.evaluate(
        prediction_root=predictions_dir,
        ground_truth_root=raw_root / "smplxflame_30",
        audio_root=raw_root / "wave16k",
        manifest=manifest,
        split=args.split,
        pose_policy="full55",
        expected_count=EXPECTED_COUNTS[args.split],
        model_pose_policy="full55",
    )
    metrics_path = output_dir / f"metrics_step{args.steps}_full55.json"
    metrics_path.write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    print(json.dumps({k: v for k, v in result.items() if k != "per_clip"}, indent=2))


if __name__ == "__main__":
    main()
