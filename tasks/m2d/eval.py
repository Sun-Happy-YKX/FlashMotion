from __future__ import annotations

import argparse
import json
import pickle
import random
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from dataset.dance_dataset import AISTPPDataset
from dataset.motion_representation import root_velocity_to_position
from dataset.quaternion import ax_from_6v
from model.metric import Metric
from model.model import DanceDecoder
from vis import SMPLSkeleton


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate a FlashMotion M2D checkpoint on the 84 FineDance test clips."
    )
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=1, choices=(1, 4))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--save-motions",
        action="store_true",
        help="Keep generated SMPL motion .pkl files inside the output directory.",
    )
    return parser.parse_args()


def set_deterministic_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def load_test_batch(
    data_dir: Path, device: torch.device
) -> tuple[object, torch.Tensor, torch.Tensor, list[str], torch.Size]:
    backup_dir = data_dir / "dataset_backups"
    train_pkl = backup_dir / "train_tensor_dataset.pkl"
    test_pkl = backup_dir / "test_tensor_dataset.pkl"
    if test_pkl.is_file():
        with test_pkl.open("rb") as handle:
            test_dataset = pickle.load(handle)
    else:
        train_dataset = (
            pickle.load(train_pkl.open("rb"))
            if train_pkl.is_file()
            else AISTPPDataset(
                data_path=str(data_dir),
                backup_path=str(backup_dir),
                train=True,
                force_reload=False,
            )
        )
        test_dataset = AISTPPDataset(
            data_path=str(data_dir),
            backup_path=str(backup_dir),
            train=False,
            normalizer=train_dataset.normalizer,
            cond_normalizer=train_dataset.cond_normalizer,
            force_reload=False,
        )
    xs, conds, filenames, genres = [], [], [], []
    for index in range(len(test_dataset)):
        x, cond, filename, _, genre = test_dataset[index]
        xs.append(x)
        conds.append(cond)
        filenames.append(filename)
        genres.append(genre)
    x_batch = torch.stack(xs, dim=0)
    cond_batch = torch.stack(conds, dim=0).to(device)
    genre_batch = torch.as_tensor(genres, device=device, dtype=torch.long).reshape(-1)
    return (
        test_dataset.normalizer,
        cond_batch,
        genre_batch,
        filenames,
        x_batch.shape,
    )


@torch.no_grad()
def sample_direct_endpoint(
    decoder: DanceDecoder,
    shape: torch.Size,
    cond: torch.Tensor,
    genre: torch.Tensor,
    steps: int,
    seed: int,
) -> torch.Tensor:
    set_deterministic_seed(seed)
    b = shape[0]
    device = cond.device
    x = torch.randn(shape, device=device)
    grid = torch.linspace(1.0, 0.0, steps + 1, device=device)
    for i in range(steps):
        t = torch.full((b,), grid[i], device=device)
        r = torch.full((b,), grid[i + 1], device=device)
        h = t - r
        x0 = decoder.infer_pred(x, cond, genre, t, h)
        ratio = (r[:, None, None] / t[:, None, None].clamp_min(1e-5)).clamp(
            0.0, 1.0
        )
        x = ratio * x + (1.0 - ratio) * x0
    return x.detach().cpu()


def main() -> None:
    args = parse_args()
    checkpoint_path = args.checkpoint.resolve()
    data_dir = args.data_dir.resolve()
    output_dir = args.output.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
    decoder = (
        DanceDecoder(
            nfeats=151,
            seq_len=1200,
            latent_dim=512,
            ff_size=1024,
            num_layers=8,
            num_heads=8,
            dropout=0.1,
            cond_feature_dim=35,
            activation=F.gelu,
            num_genres=16,
            cross_modal_fusion=str(ckpt.get("cross_modal_fusion", "adain")),
            condition_selection=bool(ckpt.get("condition_selection", True)),
            direction_fusion=str(ckpt.get("direction_fusion", "sum")),
            use_genre=bool(ckpt.get("use_genre", True)),
        )
        .to(device)
        .eval()
    )
    decoder.load_state_dict(ckpt["model_state_dict"])

    normalizer, cond, genre, filenames, shape = load_test_batch(
        data_dir, device
    )
    if "normalizer" in ckpt and ckpt["normalizer"] is not None:
        normalizer = ckpt["normalizer"]
    smpl = SMPLSkeleton(device)
    metric = Metric(str(data_dir / "test"), device)

    start_time = time.perf_counter()
    samples = sample_direct_endpoint(
        decoder, shape, cond, genre, args.steps, args.seed
    )
    elapsed = time.perf_counter() - start_time

    unnormalized = normalizer.unnormalize(samples)
    _, motion = torch.split(
        unnormalized, (4, unnormalized.shape[2] - 4), dim=2
    )
    b, s, _ = motion.shape
    pos = root_velocity_to_position(motion[:, :, :3].to(device))
    q = ax_from_6v(motion[:, :, 3:].reshape(b, s, 24, 6)).to(device)
    poses = smpl.forward(q, pos).detach().cpu().numpy()

    motion_dir_ctx = (
        tempfile.TemporaryDirectory(dir=output_dir)
        if not args.save_motions
        else None
    )
    pkl_dir = (
        Path(motion_dir_ctx.name)
        if motion_dir_ctx is not None
        else (output_dir / "motions")
    )
    pkl_dir.mkdir(parents=True, exist_ok=True)

    for qq, pos_, filename, pose in zip(q, pos, filenames, poses):
        stem = Path(filename).stem
        with (pkl_dir / f"{stem}.pkl").open("wb") as handle:
            pickle.dump(
                {
                    "smpl_poses": qq.reshape((-1, 72)).detach().cpu().numpy(),
                    "smpl_trans": pos_.detach().cpu().numpy(),
                    "full_pose": pose,
                },
                handle,
            )

    scores = metric.calculate_metric(str(pkl_dir), device)

    if motion_dir_ctx is not None:
        motion_dir_ctx.cleanup()

    record = {
        "checkpoint": str(checkpoint_path),
        "epoch": int(ckpt.get("epoch", 0)),
        "steps": int(args.steps),
        "seed": int(args.seed),
        "num_test_clips": len(filenames),
        "sampling_seconds": float(elapsed),
        "metrics": scores,
    }
    (output_dir / "metrics.json").write_text(json.dumps(record, indent=2) + "\n")
    print(json.dumps(record, indent=2), flush=True)


if __name__ == "__main__":
    main()
