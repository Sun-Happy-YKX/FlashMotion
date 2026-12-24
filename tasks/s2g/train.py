"""FlashMotion Speech-to-Gesture (S2G) distributed training and evaluation."""
from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import math
import os
import random
import subprocess
import sys
import time
import traceback
from datetime import timedelta
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.optim import Optimizer
from torch.utils.data import DataLoader, DistributedSampler

from data import ClipWindowDataset, EXPECTED_COUNTS, Standardizer, atomic_json, decode_motion, sha256
from loss import MeanFlowLoss, matrix_to_rotation_6d, rotation_6d_to_matrix
from model import GestureM2D

SEED, EPOCHS, SAVE_EVERY, WORLD_SIZE = 42, 10000, 50, 8
SOURCE_FILES = (
    "model.py", "loss.py", "data.py", "evaluation.py", "train.py",
    "prepare.py", "render.py", "native_higherorder_jvp.py",
)


class Adan(Optimizer):
    """Adan optimizer with decoupled weight decay."""

    def __init__(self, params, lr=2e-4, betas=(0.02, 0.08, 0.01), eps=1e-8,
                 weight_decay=0.02, restart_cond=None):
        if len(betas) != 3:
            raise ValueError("Adan requires three beta values")
        super().__init__(params, dict(lr=lr, betas=betas, eps=eps,
                         weight_decay=weight_decay, restart_cond=restart_cond))

    @torch.no_grad()
    def step(self, closure=None):
        loss = closure() if closure is not None else None
        for group in self.param_groups:
            lr = group["lr"]
            beta1, beta2, beta3 = group["betas"]
            for parameter in group["params"]:
                if parameter.grad is None:
                    continue
                data, gradient = parameter.data, parameter.grad
                if gradient.is_sparse:
                    raise RuntimeError("Adan does not support sparse gradients")
                state = self.state[parameter]
                if not state:
                    state.update(step=0, prev_grad=torch.zeros_like(gradient),
                                 m=torch.zeros_like(gradient), v=torch.zeros_like(gradient),
                                 n=torch.zeros_like(gradient))
                step = state["step"]
                first, difference_average, square_average = state["m"], state["v"], state["n"]
                previous_gradient = state["prev_grad"]
                if step > 0:
                    first.mul_(1-beta1).add_(gradient, alpha=beta1)
                    difference = gradient-previous_gradient
                    difference_average.mul_(1-beta2).add_(difference, alpha=beta2)
                    square_average.mul_(1-beta3).add_((gradient+(1-beta2)*difference).square(), alpha=beta3)
                step += 1
                correction1 = 1/(1-(1-beta1)**step)
                correction2 = 1/(1-(1-beta2)**step)
                correction3 = 1/(1-(1-beta3)**step)

                def update():
                    step_size = lr/(square_average*correction3).sqrt().add_(group["eps"])
                    data.addcmul_(step_size, first*correction1+(1-beta2)*difference_average*correction2,
                                  value=-1).div_(1+group["weight_decay"]*lr)

                update()
                if group["restart_cond"] is not None and group["restart_cond"](state):
                    first.copy_(gradient)
                    difference_average.zero_()
                    square_average.copy_(gradient.square())
                    update()
                previous_gradient.copy_(gradient)
                state["step"] = step
        return loss


def load_config(path):
    value = json.loads(Path(path).read_text(encoding="utf-8"))
    if "runtime" in value:
        value = {**value, **value["runtime"]}
    required = ("output_root", "manifest", "cache_root", "raw_root", "metric_assets", "evaluator_assets", "smplx")
    missing = [key for key in required if not value.get(key)]
    if missing:
        raise ValueError(f"Runtime configuration missing {missing}")
    return value


def config_hash(config):
    return hashlib.sha256(json.dumps(config, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False


def capture_rng(device):
    return dict(python=random.getstate(), numpy=np.random.get_state(),
                torch=torch.get_rng_state(), cuda=torch.cuda.get_rng_state(device).cpu())


def restore_rng(state, device):
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"].cpu())
    torch.cuda.set_rng_state(state["cuda"].cpu(), device)


@contextlib.contextmanager
def evaluation_rng(device):
    """Preserve training RNG streams across periodic evaluation."""
    state = capture_rng(device)
    try:
        with torch.random.fork_rng(devices=[device.index]):
            seed_all(SEED)
            yield
    finally:
        restore_rng(state, device)


def build_evaluator(config, device):
    from evaluation import SemTalkEvaluator
    with evaluation_rng(device):
        return SemTalkEvaluator(config["metric_assets"], config["evaluator_assets"],
            device=str(device), smplx_batch_size=int(config.get("metric_batch_size", 128)))


def torch_save_atomic(value, path):
    path = Path(path)
    temporary = path.with_suffix(path.suffix+".tmp")
    torch.save(value, temporary)
    os.replace(temporary, path)


def append_json(path, value):
    with Path(path).open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(value, allow_nan=False)+"\n")
        handle.flush()


def batch_on_device(batch, device):
    batch = {key: torch.as_tensor(value).to(device, non_blocking=True) for key, value in batch.items()}
    condition = {key: batch[key] for key in ("audio", "text", "person_id", "padding_mask")}
    return batch["motion"], batch["rest_joints"], condition


def load_pose_mean(config, manifest):
    """Load the static SMPL-X default pose_mean vector from cached clips."""
    reference = None
    for ident in sum((manifest["splits"][split] for split in ("train", "val", "test")), []):
        if isinstance(ident, dict):
            ident = ident["id"]
        with np.load(Path(config["cache_root"])/(ident+".npz"), allow_pickle=False) as archive:
            pose_mean = np.asarray(archive["pose_mean"], dtype=np.float32).reshape(-1)
            if pose_mean.shape != (165,) or not np.isfinite(pose_mean).all():
                raise RuntimeError(f"Invalid SMPL-X static pose_mean in {ident}")
            if reference is None:
                reference = pose_mean.copy()
            elif not np.array_equal(reference, pose_mean):
                raise RuntimeError(f"SMPL-X pose_mean differs across clip caches: {ident}")
    return reference


def build_model(config, mode, normalizer, device, pose_mean):
    model = GestureM2D(mode=mode, **config.get("architecture", {})).to(device)
    if model.test_backend:
        raise RuntimeError("Test backend is disabled during training")
    loss = MeanFlowLoss(model, torch.as_tensor(normalizer.mean), torch.as_tensor(normalizer.std),
                        mode=mode, pose_mean=torch.as_tensor(pose_mean), **config.get("loss", {})).to(device)
    optimizer = Adan(model.parameters(), lr=float(config.get("learning_rate", 2e-4)),
                     weight_decay=float(config.get("weight_decay", 0.02)))
    return model, loss, optimizer


def project_rotations(value, normalizer, mode):
    mean = torch.as_tensor(normalizer.mean, device=value.device)
    std = torch.as_tensor(normalizer.std, device=value.device)
    physical = value*std+mean
    joints = 55 if mode == "full55" else 22
    rotations = physical[..., :joints*6].reshape(*physical.shape[:-1], joints, 6)
    projected = matrix_to_rotation_6d(rotation_6d_to_matrix(rotations)).flatten(-2)
    return (torch.cat((projected, physical[..., -3:]), -1)-mean)/std


def export_predictions(model, normalizer, config, manifest, split, step, output, device, checkpoint_digest):
    """Generate and save full-clip motion predictions for all split IDs."""
    from evaluation import manifest_records, rollout_frames
    records = manifest_records(manifest, split, EXPECTED_COUNTS[split])
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    sampled = []
    normalizer_digest = sha256(Path(config["cache_root"])/f"stats_{model.mode}.npz")
    with torch.inference_mode():
        for record in records:
            ident = record["id"]
            with np.load(Path(config["cache_root"])/(ident+".npz"), allow_pickle=False) as archive:
                frames = int(record.get("frames", record.get("evaluation_frames", rollout_frames(len(archive["audio"])))))
                if frames > len(archive["audio"]):
                    raise RuntimeError(f"Features shorter than fixed evaluation budget: {ident}")
                audio = torch.as_tensor(archive["audio"][:frames].astype(np.float32)[None], device=device)
                text = torch.as_tensor(archive["text"][:frames].astype(np.float32)[None], device=device)
                betas = archive["betas"].copy()
            clip_seed = SEED+int(hashlib.sha256(ident.encode()).hexdigest()[:8], 16)
            destination = output/("res_"+ident+".npz")
            if destination.exists():
                with np.load(destination, allow_pickle=False) as previous:
                    compatible = (str(previous["source_id"].item()) == ident,
                        str(previous["model_pose_policy"].item()) == model.mode,
                        str(previous["checkpoint_sha256"].item()) == checkpoint_digest,
                        str(previous["normalizer_sha256"].item()) == normalizer_digest,
                        str(previous["config_sha256"].item()) == config_hash(config),
                        int(previous["sampling_step"].item()) == step,
                        int(previous["sampling_seed"].item()) == clip_seed,
                        previous["poses"].shape == (frames, 165),
                        previous["trans"].shape == (frames, 3),
                        np.isfinite(previous["poses"]).all(), np.isfinite(previous["trans"]).all())
                    if not all(compatible):
                        raise RuntimeError("Partial prediction belongs to another checkpoint/configuration")
                sampled.append({"id": ident, "frames": frames, "sampling_seed": clip_seed})
                continue
            generator = torch.Generator(device=device).manual_seed(clip_seed)
            noise = torch.randn(1, frames, model.motion_dim, generator=generator, device=device)
            prediction = model.sample(noise, steps=step,
                project_func=lambda value: project_rotations(value, normalizer, model.mode),
                audio=audio, text=text, person_id=torch.tensor([int(ident.split("_", 1)[0])], device=device),
                padding_mask=torch.ones(1, frames, dtype=torch.bool, device=device))
            physical = normalizer.denormalize(prediction[0].float().cpu().numpy())
            physical[0, -3:-1] = 0
            poses, trans = decode_motion(physical, model.mode)
            temporary = destination.with_suffix(".npz.tmp")
            with temporary.open("wb") as handle:
                np.savez_compressed(handle, poses=poses, trans=trans, betas=betas,
                         expressions=np.zeros((frames, 100), dtype=np.float32),
                         mocap_frame_rate=np.asarray(30), source_id=np.asarray(ident),
                         model_pose_policy=np.asarray(model.mode), seed_pose_used=np.asarray(False),
                         checkpoint_sha256=np.asarray(checkpoint_digest), normalizer_sha256=np.asarray(normalizer_digest),
                         config_sha256=np.asarray(config_hash(config)), sampling_step=np.asarray(step),
                         sampling_seed=np.asarray(clip_seed))
            os.replace(temporary, destination)
            sampled.append({"id": ident, "frames": frames, "sampling_seed": clip_seed})
    return sampled


def fixed_render_clips(manifest, split):
    ids = [value["id"] if isinstance(value, dict) else value for value in manifest["splits"][split]]
    result = []
    for person in (1, 2, 30):
        candidates = [value for value in ids if int(value.split("_", 1)[0]) == person]
        if not candidates:
            raise RuntimeError(f"No fixed render clip for person {person} in {split}")
        result.append(candidates[0])
    return result


def render_checkpoint(config, manifest, split, predictions, output, mode):
    clips = fixed_render_clips(manifest, split)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    reports, missing = [], []
    for ident in clips:
        audit_path = output/(ident+"_render_audit.json")
        video_path = output/(ident+"_gt_pred_smplx.mp4")
        if not audit_path.exists():
            if video_path.exists():
                raise RuntimeError("Partial render video has no audit")
            missing.append(ident)
            continue
        report = json.loads(audit_path.read_text())
        gt_path = Path(config["raw_root"])/"smplxflame_30"/(ident+".npz")
        pred_path = Path(predictions)/("res_"+ident+".npz")
        checks = (report.get("id") == ident, report.get("pose_policy") == mode,
                  report.get("split") == split,
                  report.get("sampling_step") == 4, report.get("finite") is True,
                  report.get("native_y_up") is True, report.get("nonempty_all_frames") is True,
                  report.get("audio_muxed") is True, video_path.is_file(),
                  report.get("prediction_sha256") == sha256(pred_path),
                  report.get("gt_sha256") == sha256(gt_path))
        if not all(checks) or report.get("video_sha256") != sha256(video_path):
            raise RuntimeError("Existing render audit does not match checkpoint sources")
        reports.append(report)
    command = [sys.executable, str(Path(__file__).parent/"render.py"),
        "--manifest", config["manifest"], "--predictions", str(predictions),
        "--raw-root", config["raw_root"], "--smplx", config["smplx"],
        "--output", str(output), "--clips", *missing, "--pose-policy", mode,
        "--sampling-step", "4", "--split", split, "--device", "cuda:0", "--seconds", "10"]
    if missing:
        with (output/"render.log").open("a", encoding="utf-8") as log:
            subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, check=True,
                           timeout=int(config.get("render_timeout_seconds", 21600)))
        return render_checkpoint(config, manifest, split, predictions, output, mode)
    videos = [output/(ident+"_gt_pred_smplx.mp4") for ident in clips]
    qa = [output/(ident+"_render_audit.json") for ident in clips]
    atomic_json(output/"training_render_bundle_complete.json", {"completed": True, "clips": reports,
        "pose_policy": mode, "split": split, "sampling_step": 4})
    qa.append(output/"training_render_bundle_complete.json")
    return {"fixed_clip_ids": clips, "sampling_step": 4, "pose_policy": mode,
            "videos": [str(path) for path in videos], "qa": [str(path) for path in qa]}


def completed_bundle(path, config, checkpoint):
    if not Path(path).is_file():
        return None
    result = json.loads(Path(path).read_text())
    if result.get("status") != "complete" or result.get("config_sha256") != config_hash(config):
        raise RuntimeError("Existing bundle is incompatible")
    if result.get("checkpoint_sha256") != sha256(checkpoint):
        raise RuntimeError("Checkpoint changed under an existing completed bundle")
    return result


def prediction_artifact_inventory(config, split, mode, checkpoint_digest, predictions, sampled_records):
    """Record SHA256 digests of exported prediction archives."""
    inventory = {"schema": "m2g-prediction-artifacts-v1", "config_sha256": config_hash(config),
                 "checkpoint_sha256": checkpoint_digest, "split": split,
                 "model_pose_policy": mode, "steps": {}}
    for step in ("1", "2", "4"):
        records = sampled_records[step]
        ids = [record["id"] for record in records]
        files = []
        for record in records:
            path = Path(predictions[step])/("res_"+record["id"]+".npz")
            files.append({"id": record["id"], "path": str(path), "sha256": sha256(path),
                          "frames": record["frames"], "sampling_step": int(step),
                          "sampling_seed": record["sampling_seed"], "checkpoint_sha256": checkpoint_digest})
        inventory["steps"][step] = {"count": len(files), "files": files,
            "ids_sha256": hashlib.sha256(json.dumps(ids, separators=(",", ":")).encode()).hexdigest()}
    return inventory


def evaluate_bundle(model, normalizer, config, manifest, evaluator, checkpoint, epoch, split, device, output):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    previous = completed_bundle(output/"complete.json", config, checkpoint)
    if previous:
        return previous
    pending = dict(status="pending", epoch=epoch, split=split, mode=model.mode,
                   checkpoint=str(checkpoint), checkpoint_sha256=sha256(checkpoint),
                   config_sha256=config_hash(config), started_at_unix=time.time())
    atomic_json(output/"pending.json", pending)
    model.eval()
    try:
        with evaluation_rng(device):
            metrics, artifacts, predictions, sampled_records = {}, [], {}, {}
            policies = (model.mode,)
            for step in (1, 2, 4):
                prediction_root = output/f"predictions_step{step}"
                records = export_predictions(model, normalizer, config, manifest, split, step, prediction_root, device,
                                             pending["checkpoint_sha256"])
                predictions[str(step)] = str(prediction_root)
                sampled_records[str(step)] = records
                atomic_json(output/f"sampling_step{step}.json", records)
                for policy in policies:
                    result = evaluator.evaluate(prediction_root=prediction_root,
                        ground_truth_root=Path(config["raw_root"])/"smplxflame_30",
                        audio_root=Path(config["raw_root"])/"wave16k", manifest=manifest,
                        split=split, pose_policy=policy, expected_count=EXPECTED_COUNTS[split],
                        model_pose_policy=model.mode)
                    if not math.isfinite(result["fgd"]):
                        raise FloatingPointError("Nonfinite validation/test FGD")
                    metrics.setdefault(str(step), {})[policy] = result
                    metric_path = output/f"metrics_step{step}_{policy}.json"
                    atomic_json(metric_path, result)
                    artifacts.append(metric_path)
            renders = {}
            for policy in policies:
                render = render_checkpoint(config, manifest, split, predictions["4"],
                                           output/f"render_step4_{policy}", policy)
                renders[policy] = render
                artifacts.extend(Path(path) for path in render["videos"]+render["qa"])
            inventory = prediction_artifact_inventory(config, split, model.mode,
                pending["checkpoint_sha256"], predictions, sampled_records)
            inventory_path = output/"prediction_artifacts.json"
            atomic_json(inventory_path, inventory)
            artifacts.append(inventory_path)
            artifact_hashes = [{"path": str(path), "sha256": sha256(path)} for path in artifacts]
            artifact_hashes.extend({"path": item["path"], "sha256": item["sha256"]}
                                   for group in inventory["steps"].values() for item in group["files"])
            result = {**pending, "status": "complete", "completed_at_unix": time.time(),
                      "metrics": metrics, "predictions": predictions, "renders": renders,
                      "prediction_artifact_manifest": str(inventory_path),
                      "primary_pose_policy": model.mode,
                      "selection_fgd_4step": metrics["4"][model.mode]["fgd"],
                      "artifact_hashes": artifact_hashes}
            atomic_json(output/"complete.json", result)
            atomic_json(output/"pending.json", {**pending, "status": "complete",
                        "completed_bundle": str(output/"complete.json")})
            return result
    except Exception:
        atomic_json(output/"failed.json", {**pending, "status": "failed", "traceback": traceback.format_exc()})
        raise
    finally:
        model.train()


def rank_zero_action(rank, action):
    result = [None]
    if rank == 0:
        try:
            result[0] = {"passed": True, "result": action()}
        except Exception:
            result[0] = {"passed": False, "traceback": traceback.format_exc()}
    dist.broadcast_object_list(result, src=0)
    if not result[0]["passed"]:
        raise RuntimeError("Rank-zero checkpoint evaluation failed:\n"+result[0]["traceback"])
    return result[0]["result"]


def train_run(config, manifest, mode, batch_size, resume, rank, device):
    normalizer = Standardizer.load(Path(config["cache_root"])/f"stats_{mode}.npz")
    dataset = ClipWindowDataset(manifest, config["cache_root"], normalizer, mode, length=240, stride=120)
    sampler = DistributedSampler(dataset, num_replicas=WORLD_SIZE, rank=rank, shuffle=True, seed=SEED, drop_last=False)
    loader = DataLoader(dataset, batch_size=batch_size, sampler=sampler,
        num_workers=int(config.get("num_workers", 4)), pin_memory=True, drop_last=False,
        persistent_workers=int(config.get("num_workers", 4)) > 0)
    pose_mean = load_pose_mean(config, manifest)
    model, objective, optimizer = build_model(config, mode, normalizer, device, pose_mean)
    objective = DDP(objective, device_ids=[device.index], broadcast_buffers=True, find_unused_parameters=False)
    output = Path(config["output_root"])/f"{mode}_bs{batch_size}"
    output.mkdir(parents=True, exist_ok=True)
    state_path = output/"latest_full.pt"
    cfg_hash = config_hash(config)
    metadata = dict(config_sha256=cfg_hash, mode=mode, seed=SEED, epochs=EPOCHS,
        batch_per_gpu=batch_size, global_batch=WORLD_SIZE*batch_size, world_size=WORLD_SIZE,
        unique_training_windows=len(dataset), sampler_windows_per_epoch=sampler.total_size,
        steps_per_epoch=len(loader), optimizer="Adan",
        learning_rate=config.get("learning_rate", 2e-4),
        weight_decay=config.get("weight_decay", 0.02), schedule="constant learning rate",
        architecture=model.architecture_config(), loss=objective.module.protocol_config(),
        smplx_pose_mean_sha256=hashlib.sha256(pose_mean.tobytes()).hexdigest(),
        normalizer_sha256=sha256(Path(config["cache_root"])/f"stats_{mode}.npz"),
        manifest_sha256=sha256(config["manifest"]), save_every_epochs=SAVE_EVERY,
        source_hashes={name: sha256(Path(__file__).parent/name) for name in SOURCE_FILES})

    def initialize_metadata():
        if (output/"run.json").exists():
            old = json.loads((output/"run.json").read_text())
            if not resume or old != metadata:
                raise RuntimeError("Existing run directory; explicit compatible resume required")
        else:
            if resume:
                raise RuntimeError("No existing run to resume")
            atomic_json(output/"run.json", metadata)
        return None
    rank_zero_action(rank, initialize_metadata)
    start_epoch, updates = 0, 0
    seed_all(SEED+rank)
    if resume:
        state = torch.load(state_path, map_location=device, weights_only=False)
        if state["config_sha256"] != cfg_hash or state["metadata"] != metadata:
            raise RuntimeError("Resume configuration is incompatible")
        model.load_state_dict(state["model"], strict=True)
        optimizer.load_state_dict(state["optimizer"])
        start_epoch, updates = state["epoch"], state["updates"]
        restore_rng(state["rng_by_rank"][rank], device)
    evaluator = None
    def initialize_evaluator():
        nonlocal evaluator
        evaluator = build_evaluator(config, device)
        return None
    rank_zero_action(rank, initialize_evaluator)

    def finish_bundle(epoch):
        checkpoint = output/"checkpoints"/f"epoch_{epoch:05d}.pt"
        return evaluate_bundle(model, normalizer, config, manifest, evaluator, checkpoint, epoch, "val",
                               device, output/"validation"/f"epoch_{epoch:05d}")
    if resume and start_epoch and start_epoch % SAVE_EVERY == 0:
        rank_zero_action(rank, lambda: finish_bundle(start_epoch))
    for epoch in range(start_epoch+1, EPOCHS+1):
        sampler.set_epoch(epoch-1)
        objective.train()
        begin, local_samples, local_frames = time.monotonic(), 0, 0
        loss_sum = torch.zeros(1, dtype=torch.float64, device=device)
        for batch_index, batch in enumerate(loader):
            clean, rest, condition = batch_on_device(batch, device)
            optimizer.zero_grad(set_to_none=True)
            total, terms = objective(clean, rest, condition)
            if not torch.isfinite(total):
                raise FloatingPointError(f"Nonfinite loss at epoch {epoch}, batch {batch_index}")
            total.backward()
            grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), float("inf"), error_if_nonfinite=True)
            optimizer.step()
            updates += 1
            local_samples += len(clean)
            local_frames += int(condition["padding_mask"].sum())
            loss_sum += total.detach().double()*len(clean)
            if rank == 0 and updates % int(config.get("log_every_updates", 10)) == 0:
                append_json(output/"train_updates.jsonl", dict(epoch=epoch, batch_index=batch_index, updates=updates,
                    loss=float(total), grad_norm=float(grad_norm), **{key: float(value.detach()) for key, value in terms.items()}))
        counts = torch.tensor([local_samples, local_frames], dtype=torch.long, device=device)
        dist.all_reduce(counts)
        dist.all_reduce(loss_sum)
        if rank == 0:
            append_json(output/"epochs.jsonl", dict(epoch=epoch, updates=updates, real_samples=int(counts[0]),
                unique_windows=len(dataset), valid_frames=int(counts[1]), mean_loss=float(loss_sum/counts[0]),
                seconds=time.monotonic()-begin))
        if epoch % SAVE_EVERY == 0:
            rngs = [None]*WORLD_SIZE
            dist.all_gather_object(rngs, capture_rng(device))
            def save_checkpoint():
                target = output/"checkpoints"/f"epoch_{epoch:05d}.pt"
                target.parent.mkdir(parents=True, exist_ok=True)
                cpu_model = {key: value.detach().cpu() for key, value in model.state_dict().items()}
                torch_save_atomic(dict(model=cpu_model, epoch=epoch, updates=updates,
                    architecture=model.architecture_config(), metadata=metadata, config_sha256=cfg_hash), target)
                torch_save_atomic(dict(model=cpu_model, optimizer=optimizer.state_dict(), epoch=epoch,
                    updates=updates, rng_by_rank=rngs, metadata=metadata, config_sha256=cfg_hash), state_path)
                atomic_json(output/"progress.json", dict(epoch=epoch, updates=updates, checkpoint=str(target),
                    status="checkpoint_saved_evaluation_pending"))
                return str(target)
            rank_zero_action(rank, save_checkpoint)
            result = rank_zero_action(rank, lambda: finish_bundle(epoch))
            if rank == 0:
                atomic_json(output/"progress.json", dict(epoch=epoch, updates=updates, status="bundle_complete",
                    validation_fgd_4step=result["selection_fgd_4step"]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--mode", choices=("full55",), default="full55")
    parser.add_argument("--batch-per-gpu", type=int, default=32)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    config = load_config(args.config)
    if args.batch_per_gpu < 1:
        parser.error("--batch-per-gpu must be positive")
    rank, local_rank = int(os.environ.get("RANK", "-1")), int(os.environ.get("LOCAL_RANK", "-1"))
    if int(os.environ.get("WORLD_SIZE", "0")) != WORLD_SIZE or not 0 <= local_rank < WORLD_SIZE:
        raise RuntimeError("Launch through torchrun --nproc_per_node=8")
    torch.cuda.set_device(local_rank)
    device = torch.device("cuda", local_rank)
    dist.init_process_group("nccl", timeout=timedelta(hours=max(6, int(config.get("ddp_timeout_hours", 8)))))
    try:
        manifest = json.loads(Path(config["manifest"]).read_text())
        seed_all(SEED)
        train_run(config, manifest, args.mode, args.batch_per_gpu, args.resume, rank, device)
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
