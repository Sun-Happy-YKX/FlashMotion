from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from t2m_long.babel_long_benchmark import (
    MultiPredictionEmbeddingCollector,
    TRANSITION_FRAMES,
    centered_transition,
    save_shard,
    score_embedding_subset,
    stable_seed,
    transition_metrics,
)
from t2m_long.babel_protocol import effective_segments, pj_auj
from t2m_long.data import MotionTextDataset
from t2m_long.evaluator import FloodT2MEvaluator
from t2m_long.meanflow import T2MMeanFlow
from t2m_long.model import OneShotT2MDecoder
from t2m_long.representation import recover_joints_from_ric


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate a FlashMotion T2M checkpoint on the BABEL long-sequence benchmark."
    )
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument(
        "--flood-root", type=Path, default=Path("third_party/FloodDiffusion")
    )
    parser.add_argument(
        "--embedding-root", type=Path, default=Path("data/umt5_xxl_sentence_features")
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--steps", type=int, nargs="+", default=[1, 4])
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--embedding-batch-size", type=int, default=32)
    parser.add_argument(
        "--cohort-dir",
        type=Path,
        help="Optional directory whose NAME--HASH.npz files define the BABEL episode cohort.",
    )
    parser.add_argument(
        "--canonical",
        type=Path,
        help="Optional canonical_gt.npz defining the 311-episode / 621-segment cohort.",
    )
    return parser.parse_args()


def load_objective(
    checkpoint_path: Path, data_root: Path, device: torch.device
) -> tuple[T2MMeanFlow, dict]:
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    metadata = checkpoint.get("metadata", {})
    cross_modal_fusion = str(metadata.get("cross_modal_fusion", "adain"))
    condition_selection = bool(metadata.get("condition_selection", True))
    direction_fusion = str(metadata.get("direction_fusion", "sum"))
    mean = torch.from_numpy(np.load(data_root / "HumanML3D/Mean.npy"))
    std = torch.from_numpy(np.load(data_root / "HumanML3D/Std.npy"))
    objective = T2MMeanFlow(
        OneShotT2MDecoder(
            cross_modal_fusion=cross_modal_fusion,
            condition_selection=condition_selection,
            direction_fusion=direction_fusion,
        ),
        mean,
        std,
    ).to(device)
    objective.load_state_dict(checkpoint["model"])
    if "ema_decoder" in checkpoint:
        objective.decoder.load_state_dict(checkpoint["ema_decoder"])
    return objective.eval().requires_grad_(False), checkpoint


@torch.inference_mode()
def sample_episode(
    objective: T2MMeanFlow,
    condition: torch.Tensor,
    steps: int,
    seed: int,
) -> torch.Tensor:
    device = next(objective.parameters()).device
    condition = condition[None].to(device, non_blocking=True)
    mask = torch.ones(condition.shape[:2], dtype=torch.bool, device=device)
    generator = torch.Generator(device=device).manual_seed(seed)
    normalized = objective.sample(condition, mask, steps, generator)[0]
    return normalized * objective.motion_std[0] + objective.motion_mean[0]


def workload_view(
    arrays: dict[str, np.ndarray], sampling_steps: int, workload: str
) -> tuple[dict[str, np.ndarray], str, np.ndarray]:
    valid = arrays["segment_length"] >= 4
    if workload != "mixed":
        return arrays, f"prediction__{workload}_{sampling_steps}step", valid
    fields = ("ground_truth", "text", "caption", "episode_id")
    view = {field: np.concatenate([arrays[field], arrays[field]]) for field in fields}
    prediction_key = f"prediction__mixed_{sampling_steps}step"
    view[prediction_key] = np.concatenate(
        [
            arrays[f"prediction__single_{sampling_steps}step"],
            arrays[f"prediction__multi_{sampling_steps}step"],
        ]
    )
    return view, prediction_key, np.concatenate([valid, valid])


def score(
    arrays: dict[str, np.ndarray], steps: list[int], device: torch.device, seed: int
) -> dict:
    tables: dict[str, dict] = {}
    for workload in ("single", "multi", "mixed"):
        tables[workload] = {}
        for sampling_steps in steps:
            name = f"{sampling_steps}step"
            view, prediction_key, selected = workload_view(
                arrays, sampling_steps, workload
            )
            metrics = score_embedding_subset(
                view,
                prediction_key,
                selected,
                device,
                seed=seed,
            )
            if workload in {"multi", "mixed"}:
                transition_name = f"multi_{sampling_steps}step"
                transition = transition_metrics(arrays, transition_name)
                official = pj_auj(list(arrays[f"transition__{transition_name}"]))
                official_gt = pj_auj(list(arrays["transition__ground_truth"]))
                transition.update(
                    {
                        "AUJ": official["AUJ"],
                        "gt_AUJ": official_gt["AUJ"],
                    }
                )
                metrics["transition"] = transition
            else:
                metrics["transition"] = {
                    "transitions": 0,
                    "PJ": None,
                    "AUJ": None,
                    "AUJ_gap_to_cohort_GT": None,
                }
            tables[workload][name] = metrics
    return tables


def main() -> None:
    args = parse_args()
    if not args.steps or any(step < 1 for step in args.steps):
        raise ValueError("--steps must contain positive integers")
    checkpoint_path = args.checkpoint.resolve()
    flood_root = args.flood_root.resolve()
    data_root = flood_root / "raw_data"
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda")
    torch.set_float32_matmul_precision("high")

    dataset = MotionTextDataset(
        data_root, args.embedding_root.resolve(), "babel", "val", max_length=None
    )
    if args.canonical is not None:
        with np.load(args.canonical.resolve(), allow_pickle=False) as canonical:
            allowed = set(canonical["episode_id"].tolist())
        indices = [i for i, name in enumerate(dataset.ids) if name in allowed]
    elif args.cohort_dir is not None:
        cohort_dir = args.cohort_dir.resolve()
        cohort_ids = {
            path.name.split("--", 1)[0]
            for path in cohort_dir.glob("*.npz")
            if "--" in path.name
        }
        index_by_id = {name: index for index, name in enumerate(dataset.ids)}
        indices = [index_by_id[name] for name in sorted(cohort_ids)]
    else:
        indices = list(range(len(dataset)))

    objective, checkpoint = load_objective(checkpoint_path, data_root, device)
    evaluator = FloodT2MEvaluator(flood_root, device, seed=args.seed)
    prediction_names = [
        f"{workload}_{step}step"
        for workload in ("single", "multi")
        for step in args.steps
    ]
    collector = MultiPredictionEmbeddingCollector(
        evaluator, prediction_names, args.embedding_batch_size
    )
    transition_parts: dict[str, list[np.ndarray]] = defaultdict(list)

    for dataset_index in tqdm(indices, desc="FlashMotion T2M BABEL"):
        item = dataset[dataset_index]
        name = item["name"]
        length = int(item["length"])
        segments = effective_segments(item["text_ends"], length)
        ground_truth = (
            item["motion"].to(device) * objective.motion_std[0]
            + objective.motion_mean[0]
        )
        # Shared deterministic per-episode initial noise seed across all step counts.
        episode_seed = stable_seed(args.seed, name)
        torch.set_float32_matmul_precision("high")
        full_predictions = {
            step: sample_episode(
                objective,
                item["condition"],
                step,
                episode_seed,
            )[:length]
            for step in args.steps
        }

        ground_truth_joints = recover_joints_from_ric(ground_truth[None])[0]
        prediction_joints = {
            step: recover_joints_from_ric(value[None])[0]
            for step, value in full_predictions.items()
        }
        for transition_index, segment in enumerate(segments[1:]):
            gt_curve = centered_transition(
                ground_truth_joints, segment.start, TRANSITION_FRAMES
            )
            if gt_curve is None:
                continue
            transition_parts["transition__ground_truth"].append(gt_curve)
            transition_parts["transition_key"].append(
                np.asarray(f"{name}::{transition_index}", dtype=np.str_)
            )
            transition_parts["transition_episode_id"].append(
                np.asarray(name, dtype=np.str_)
            )
            for step in args.steps:
                curve = centered_transition(
                    prediction_joints[step], segment.start, TRANSITION_FRAMES
                )
                if curve is None:
                    raise RuntimeError("Prediction transition unexpectedly missing")
                transition_parts[f"transition__multi_{step}step"].append(curve)

        for segment_index, segment in enumerate(segments):
            standalone_condition = item["condition"][segment.start : segment.end]
            # Shared deterministic per-segment initial noise seed across all step counts.
            segment_seed = stable_seed(args.seed, name, segment_index, "single")
            standalone_predictions = {
                step: sample_episode(
                    objective,
                    standalone_condition,
                    step,
                    segment_seed,
                )
                for step in args.steps
            }
            torch.set_float32_matmul_precision("highest")
            collector.add(
                ground_truth[segment.start : segment.end],
                item["text_tokens"][segment.annotation_index],
                {
                    **{
                        f"single_{step}step": standalone_predictions[step]
                        for step in args.steps
                    },
                    **{
                        f"multi_{step}step": full_predictions[step][
                            segment.start : segment.end
                        ]
                        for step in args.steps
                    },
                },
                {
                    "segment_key": f"{name}::{segment_index}",
                    "episode_id": name,
                    "caption": item["captions"][segment.annotation_index],
                    "segment_index": segment_index,
                    "segment_length": segment.end - segment.start,
                    "episode_length": length,
                },
            )

    torch.set_float32_matmul_precision("highest")
    arrays = collector.finish()
    for key, values in transition_parts.items():
        arrays[key] = np.stack(values) if values else np.empty((0,), dtype=np.float32)
    shard_path = output / "embeddings.npz"
    save_shard(
        shard_path,
        arrays,
        {
            "checkpoint": str(checkpoint_path),
            "checkpoint_step": int(checkpoint.get("step", 0)),
            "checkpoint_epoch": float(checkpoint.get("epoch", 0.0)),
            "steps": args.steps,
            "episodes": len(indices),
            "segments": len(arrays["segment_key"]),
            "transitions": len(arrays.get("transition_key", [])),
        },
    )
    record = {
        "checkpoint": str(checkpoint_path),
        "checkpoint_step": int(checkpoint.get("step", 0)),
        "checkpoint_epoch": float(checkpoint.get("epoch", 0.0)),
        "episodes": len(indices),
        "tables": score(arrays, args.steps, torch.device("cpu"), args.seed),
    }
    (output / "metrics.json").write_text(json.dumps(record, indent=2) + "\n")
    print(json.dumps(record, indent=2), flush=True)


if __name__ == "__main__":
    main()
