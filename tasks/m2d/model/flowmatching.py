import copy
import os
import pickle
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import reduce
from torch.autograd.functional import jvp
from tqdm import tqdm

from dataset.motion_representation import (
    CONTACT_DIM,
    FOOT_JOINTS,
    HEIGHT_AXIS,
    pose_to_joints,
    root_velocity_to_position,
)
from dataset.quaternion import ax_from_6v


class EMA:
    def __init__(self, beta):
        super().__init__()
        self.beta = beta

    def update_model_average(self, ma_model, current_model):
        for current_params, ma_params in zip(
            current_model.parameters(), ma_model.parameters()
        ):
            old_weight, up_weight = ma_params.data, current_params.data
            ma_params.data = self.update_average(old_weight, up_weight)

    def update_average(self, old, new):
        if old is None:
            return new
        return old * self.beta + (1 - self.beta) * new


class FlowMatching(nn.Module):
    def __init__(
        self,
        model,
        horizon,
        repr_dim,
        smpl,
        sigma=0.1,
        loss_type="l2",
        loss_weights=None,
        min_t=0.05,
        min_interval=0.05,
        fm_time_weight_power=2.0,
    ):
        super().__init__()
        self.horizon = horizon
        self.repr_dim = repr_dim
        self.model = model
        self.smpl = smpl
        self.sigma = sigma
        self.loss_fn = F.mse_loss if loss_type == "l2" else F.l1_loss

        self.ema = EMA(0.9999)
        self.master_model = copy.deepcopy(self.model)

        self.alpha = 2
        self.jvp_fn = jvp
        self.loss_weights = {
            "fm": 1.0,
            "rec": 0.636,
            "vel": 0.323,
            "acc": 0.2,
            "fk": 0.646,
            "floor": 1.0,
        }
        if loss_weights is not None:
            self.loss_weights.update(loss_weights)
        self.normalizer = None
        self.min_t = float(min_t)
        self.min_interval = float(min_interval)
        self.fm_time_weight_power = float(fm_time_weight_power)
        if not 0.0 < self.min_t <= 1.0:
            raise ValueError(f"min_t must be in (0, 1], got {self.min_t}")
        if not 0.0 < self.min_interval <= 1.0:
            raise ValueError(
                f"min_interval must be in (0, 1], got {self.min_interval}"
            )
        if self.fm_time_weight_power < 0.0:
            raise ValueError("fm_time_weight_power must be non-negative")

    def sample_two_timesteps(self, b, device):
        lower_t = max(self.min_t, self.min_interval)
        t = lower_t + (1.0 - lower_t) * torch.rand((b, 1, 1), device=device)
        max_r = t - self.min_interval
        r = torch.rand((b, 1, 1), device=device) * max_r
        return t, r

    def set_normalizer(self, normalizer):
        self.normalizer = normalizer

    def _inverse_normalize(self, pose):
        if self.normalizer is None:
            raise RuntimeError(
                "Motion normalizer must be set before computing losses"
            )
        scaler = self.normalizer.scaler
        offset = scaler.min_.to(device=pose.device, dtype=pose.dtype)
        scale = scaler.scale_.to(device=pose.device, dtype=pose.dtype)
        return (pose - offset) / scale

    @staticmethod
    def _x_r_and_velocity(x_t, x0_pred, t, r, eps=1e-5):
        """Interpolate x_r between x0_pred and x_t, and compute the interval velocity."""
        t_safe = t.clamp_min(eps)
        ratio = (r / t_safe).clamp(0.0, 1.0)
        x_r = ratio * x_t + (1.0 - ratio) * x0_pred
        interval = (t - r).clamp_min(eps)
        interval_velocity = (x_t - x_r) / interval
        return x_r, interval_velocity

    def _alignment_losses(self, x0_pred, x0):
        if not any(
            self.loss_weights[name]
            for name in ("rec", "vel", "acc", "fk", "floor")
        ):
            zero = x0_pred.new_zeros(())
            return zero, zero, zero, zero, zero
        rec_loss = self.loss_fn(x0_pred, x0, reduction="none")
        rec_loss = reduce(rec_loss, "b ... -> b", "mean").mean()

        if not any(
            self.loss_weights[name] for name in ("vel", "acc", "fk", "floor")
        ):
            zero = x0_pred.new_zeros(())
            return rec_loss, zero, zero, zero, zero

        pred_pose = self._inverse_normalize(x0_pred)
        target_pose = self._inverse_normalize(x0.detach())
        pred_joints = pose_to_joints(pred_pose, self.smpl)
        target_joints = pose_to_joints(target_pose, self.smpl)

        fk_loss = self.loss_fn(pred_joints, target_joints, reduction="none")
        fk_loss = reduce(fk_loss, "b ... -> b", "mean").mean()

        pred_velocity = pred_joints[:, 1:] - pred_joints[:, :-1]
        target_velocity = target_joints[:, 1:] - target_joints[:, :-1]
        vel_loss = self.loss_fn(
            pred_velocity, target_velocity, reduction="none"
        )
        vel_loss = reduce(vel_loss, "b ... -> b", "mean").mean()

        pred_acc = pred_velocity[:, 1:] - pred_velocity[:, :-1]
        target_acc = target_velocity[:, 1:] - target_velocity[:, :-1]
        acc_loss = self.loss_fn(pred_acc, target_acc, reduction="none")
        acc_loss = reduce(acc_loss, "b ... -> b", "mean").mean()

        pred_feet = pred_joints[..., list(FOOT_JOINTS), :]
        pred_foot_z = pred_feet[..., HEIGHT_AXIS]
        predicted_floor = pred_foot_z.amin(dim=(1, 2))
        floor_anchor = predicted_floor.square()
        penetration = F.relu(-pred_foot_z).square().mean(dim=(1, 2))

        target_contact = target_pose[..., :CONTACT_DIM].clamp(0.0, 1.0)
        pred_foot_velocity = pred_feet[:, 1:] - pred_feet[:, :-1]
        contact_skate = pred_foot_velocity.square().sum(dim=-1)
        contact_skate = (
            contact_skate * target_contact[:, 1:]
        ).mean(dim=(1, 2))
        floor_loss = (floor_anchor + penetration + contact_skate).mean()
        return rec_loss, vel_loss, acc_loss, fk_loss, floor_loss

    def _meanflow_branch(
        self,
        x_t,
        t,
        r,
        driving_velocity,
        cond,
        genre,
        alignment_target,
    ):
        """x0-parameterized MeanFlow/JVP training objective."""
        b, device = x_t.shape[0], x_t.device
        interval = t - r
        fork_devices = [device.index] if device.type == "cuda" else []
        with torch.random.fork_rng(devices=fork_devices):
            x0_pred = self.model(
                x_t,
                cond,
                genre,
                t.view(-1),
                interval.view(-1),
            )
            _, u_pred = self._x_r_and_velocity(x_t, x0_pred, t, r)

        def u_func(current_x_t, current_t, current_r):
            clean = self.model(
                current_x_t,
                cond,
                genre,
                current_t.view(-1),
                (current_t - current_r).view(-1),
            )
            return self._x_r_and_velocity(
                current_x_t, clean, current_t, current_r
            )[1]

        _, dudt = self.jvp_fn(
            u_func,
            (x_t, t, r),
            (driving_velocity, torch.ones_like(t), torch.zeros_like(r)),
        )
        u_target = (driving_velocity - interval * dudt).detach()
        fm_loss = self.loss_fn(u_pred, u_target, reduction="none")
        fm_loss = reduce(fm_loss, "b ... -> b (...)", "mean")
        time_weight = t.reshape(b, 1).pow(self.fm_time_weight_power)
        fm_loss = fm_loss * time_weight
        fm_loss = (fm_loss / ((fm_loss.detach() + 1e-3) ** 0.75)).mean()

        return (fm_loss,) + self._alignment_losses(
            x0_pred, alignment_target.detach()
        )

    def fm_losses(self, x0, cond, genre):
        b, device = x0.shape[0], x0.device
        noise = torch.randn_like(x0)
        t, r = self.sample_two_timesteps(b, device)
        x_t = (1.0 - t) * x0 + t * noise
        path_velocity = noise - x0
        raw_values = self._meanflow_branch(
            x_t, t, r, path_velocity, cond, genre, x0
        )
        fm_loss, rec_loss, vel_loss, acc_loss, fk_loss, floor_loss = raw_values
        raw_losses = {
            "fm": fm_loss,
            "rec": rec_loss,
            "vel": vel_loss,
            "acc": acc_loss,
            "fk": fk_loss,
            "floor": floor_loss,
        }
        losses = tuple(
            self.loss_weights[name] * raw_losses[name]
            for name in ("fm", "rec", "vel", "acc", "fk", "floor")
        )
        return sum(losses), losses

    def forward(self, x, cond, genre, t_override=None):
        return self.fm_losses(x, cond, genre)

    def _inference_model(self):
        return self.model.module if hasattr(self.model, "module") else self.model

    @torch.no_grad()
    def euler_sample(self, shape, cond, genre, n_steps=2):
        b, device = shape[0], cond.device
        x = torch.randn(shape, device=device)
        t_values = torch.linspace(1.0, 0.0, n_steps, device=device)
        for i in tqdm(range(n_steps - 1)):
            t = torch.full((b,), t_values[i], device=device)
            r = torch.full((b,), t_values[i + 1], device=device)
            h = t - r
            x0_pred = self._inference_model().infer_pred(x, cond, genre, t, h)
            x, _ = self._x_r_and_velocity(
                x, x0_pred, t[:, None, None], r[:, None, None]
            )
        return x

    @torch.no_grad()
    def render_sample(
        self,
        shape,
        cond,
        genre,
        normalizer,
        epoch,
        render_out,
        fk_out=None,
        name=None,
        sound=True,
        n_steps=2,
    ):
        start = time.perf_counter()
        samples = self.euler_sample(shape, cond, genre, n_steps=n_steps).detach().cpu()
        end = time.perf_counter()
        print(f"Generated {samples.shape[0]} clips in {(end - start):.2f} s")

        samples = normalizer.unnormalize(samples)
        sample_contact, samples = torch.split(
            samples, (4, samples.shape[2] - 4), dim=2
        )

        b, s, c = samples.shape
        pos = root_velocity_to_position(samples[:, :, :3].to(cond.device))
        q = samples[:, :, 3:].reshape(b, s, 24, 6)
        q = ax_from_6v(q).to(cond.device)

        poses = self.smpl.forward(q, pos).detach().cpu().numpy()

        Path(fk_out).mkdir(parents=True, exist_ok=True)
        for qq, pos_, filename, pose in zip(q, pos, name, poses):
            path = os.path.normpath(filename)
            pathparts = path.split(os.sep)
            pathparts[-1] = pathparts[-1].replace("npy", "wav")
            os.makedirs(os.path.join(fk_out, str(epoch)), exist_ok=True)
            outname = f"{epoch}/{pathparts[-1][:-4]}.pkl"
            with open(f"{fk_out}/{outname}", "wb") as handle:
                pickle.dump(
                    {
                        "smpl_poses": qq.reshape((-1, 72)).cpu().numpy(),
                        "smpl_trans": pos_.cpu().numpy(),
                        "full_pose": pose,
                    },
                    handle,
                )
