from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn
from torch.autograd.functional import jvp

from .representation import recover_joints_from_ric


def _masked_mean(value: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    expanded = mask
    while expanded.ndim < value.ndim:
        expanded = expanded.unsqueeze(-1)
    expanded = expanded.to(dtype=value.dtype)
    feature_count = value[0, 0].numel() if value.ndim > 2 else 1
    denominator = expanded.sum().clamp_min(1.0) * feature_count
    return (value * expanded).sum() / denominator


class T2MMeanFlow(nn.Module):
    """x0-parameterized MeanFlow objective for the 263D T2M representation."""

    def __init__(
        self,
        decoder: nn.Module,
        mean: torch.Tensor,
        std: torch.Tensor,
        min_t: float = 0.05,
        min_interval: float = 0.05,
        fm_time_weight_power: float = 2.0,
        loss_weights: dict[str, float] | None = None,
    ):
        super().__init__()
        self.decoder = decoder
        self.register_buffer("motion_mean", mean.float().reshape(1, 1, -1))
        self.register_buffer("motion_std", std.float().reshape(1, 1, -1))
        self.min_t = float(min_t)
        self.min_interval = float(min_interval)
        self.fm_time_weight_power = float(fm_time_weight_power)
        self.loss_weights = {
            "fm": 1.0,
            "rec": 0.636,
            "vel": 0.323,
            "acc": 0.2,
            "fk": 0.646,
            "floor": 0.0,
        }
        if loss_weights:
            self.loss_weights.update(loss_weights)

    def sample_two_timesteps(
        self, batch: int, device: torch.device
    ) -> tuple[torch.Tensor, torch.Tensor]:
        lower_t = max(self.min_t, self.min_interval)
        t = lower_t + (1.0 - lower_t) * torch.rand((batch, 1, 1), device=device)
        r = torch.rand((batch, 1, 1), device=device) * (t - self.min_interval)
        return t, r

    @staticmethod
    def x_r_and_velocity(
        x_t: torch.Tensor, x0_pred: torch.Tensor, t: torch.Tensor, r: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        ratio = (r / t.clamp_min(1e-5)).clamp(0.0, 1.0)
        x_r = ratio * x_t + (1.0 - ratio) * x0_pred
        velocity = (x_t - x_r) / (t - r).clamp_min(1e-5)
        return x_r, velocity

    def _alignment_losses(
        self, prediction: torch.Tensor, target: torch.Tensor, mask: torch.Tensor
    ) -> dict[str, torch.Tensor]:
        loss_names = ("rec", "vel", "acc", "fk", "floor")
        if not any(self.loss_weights[name] for name in loss_names):
            zero = prediction.new_zeros(())
            return {name: zero for name in loss_names}
        rec = _masked_mean(F.mse_loss(prediction, target, reduction="none"), mask)
        if not any(self.loss_weights[name] for name in ("vel", "acc", "fk", "floor")):
            zero = prediction.new_zeros(())
            return {"rec": rec, "vel": zero, "acc": zero, "fk": zero, "floor": zero}
        prediction_raw = prediction * self.motion_std + self.motion_mean
        target_raw = target.detach() * self.motion_std + self.motion_mean
        prediction_joints = recover_joints_from_ric(prediction_raw)
        target_joints = recover_joints_from_ric(target_raw)
        fk = _masked_mean(
            F.mse_loss(prediction_joints, target_joints, reduction="none"), mask
        )

        velocity_mask = mask[:, 1:] & mask[:, :-1]
        prediction_velocity = prediction_joints[:, 1:] - prediction_joints[:, :-1]
        target_velocity = target_joints[:, 1:] - target_joints[:, :-1]
        vel = _masked_mean(
            F.mse_loss(prediction_velocity, target_velocity, reduction="none"),
            velocity_mask,
        )

        acceleration_mask = velocity_mask[:, 1:] & velocity_mask[:, :-1]
        prediction_acceleration = (
            prediction_velocity[:, 1:] - prediction_velocity[:, :-1]
        )
        target_acceleration = target_velocity[:, 1:] - target_velocity[:, :-1]
        acc = _masked_mean(
            F.mse_loss(prediction_acceleration, target_acceleration, reduction="none"),
            acceleration_mask,
        )

        foot_indices = (7, 10, 8, 11)
        prediction_feet = prediction_joints[:, :, foot_indices]
        foot_height = prediction_feet[..., 1]
        valid_foot_mask = mask.unsqueeze(-1).expand_as(foot_height)
        lowest_foot = foot_height.masked_fill(~valid_foot_mask, torch.inf).amin((1, 2))
        floor_anchor = lowest_foot.square().mean()
        floor_penetration = _masked_mean(F.relu(-foot_height).square(), mask)

        target_contact = target_raw[..., -4:].detach().clamp(0.0, 1.0)
        foot_velocity = prediction_feet[:, 1:] - prediction_feet[:, :-1]
        contact_skate = foot_velocity.square().sum(-1) * target_contact[:, 1:]
        contact_skate = _masked_mean(contact_skate, velocity_mask)
        floor = floor_anchor + floor_penetration + contact_skate
        return {"rec": rec, "vel": vel, "acc": acc, "fk": fk, "floor": floor}

    def _branch(
        self,
        x_t: torch.Tensor,
        t: torch.Tensor,
        r: torch.Tensor,
        path_velocity: torch.Tensor,
        target: torch.Tensor,
        condition: torch.Tensor,
        mask: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        interval = t - r
        fork_devices = [x_t.device.index] if x_t.device.type == "cuda" else []
        with torch.random.fork_rng(devices=fork_devices):
            x0_pred = self.decoder(
                x_t,
                condition,
                mask,
                t.reshape(-1),
                interval.reshape(-1),
            )
            _, predicted_velocity = self.x_r_and_velocity(x_t, x0_pred, t, r)

        def velocity_function(
            current_x_t: torch.Tensor,
            current_t: torch.Tensor,
            current_r: torch.Tensor,
        ) -> torch.Tensor:
            current_x0 = self.decoder(
                current_x_t,
                condition,
                mask,
                current_t.reshape(-1),
                (current_t - current_r).reshape(-1),
            )
            return self.x_r_and_velocity(current_x_t, current_x0, current_t, current_r)[
                1
            ]

        _, derivative = jvp(
            velocity_function,
            (x_t, t, r),
            (path_velocity, torch.ones_like(t), torch.zeros_like(r)),
        )
        target_velocity = (path_velocity - interval * derivative).detach()
        per_frame = F.mse_loss(
            predicted_velocity, target_velocity, reduction="none"
        ).mean(-1)
        per_sample = (per_frame * mask).sum(-1) / mask.sum(-1).clamp_min(1)
        per_sample = per_sample * t.reshape(-1).pow(self.fm_time_weight_power)
        fm = (per_sample / (per_sample.detach().add(1e-3).pow(0.75))).mean()
        return {"fm": fm, **self._alignment_losses(x0_pred, target, mask)}

    def forward(
        self, motion: torch.Tensor, condition: torch.Tensor, mask: torch.Tensor
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        valid = mask[..., None].to(dtype=motion.dtype)
        batch = motion.shape[0]
        noise = torch.randn_like(motion) * valid
        t, r = self.sample_two_timesteps(batch, motion.device)
        x_t = ((1.0 - t) * motion + t * noise) * valid
        path_velocity = (noise - motion) * valid
        raw = self._branch(x_t, t, r, path_velocity, motion, condition, mask)
        weighted = {name: raw[name] * self.loss_weights[name] for name in raw}
        total = sum(weighted.values())
        return total, {f"raw/{name}": value for name, value in raw.items()} | {
            f"weighted/{name}": value for name, value in weighted.items()
        }

    @torch.no_grad()
    def sample(
        self,
        condition: torch.Tensor,
        mask: torch.Tensor,
        steps: int,
        generator: torch.Generator | None = None,
    ) -> torch.Tensor:
        if steps < 1:
            raise ValueError("steps must be >= 1")
        shape = (condition.shape[0], condition.shape[1], self.motion_mean.shape[-1])
        x = torch.randn(shape, device=condition.device, generator=generator)
        x = x * mask[..., None]
        grid = torch.linspace(1.0, 0.0, steps + 1, device=condition.device)
        for index in range(steps):
            t = torch.full((shape[0],), grid[index], device=condition.device)
            r = torch.full((shape[0],), grid[index + 1], device=condition.device)
            interval = t - r
            x0 = self.decoder.infer_pred(x, condition, mask, t, interval)
            ratio = (r[:, None, None] / t[:, None, None].clamp_min(1e-5)).clamp(
                0.0, 1.0
            )
            x = ratio * x + (1.0 - ratio) * x0
            x = x * mask[..., None]
        return x
