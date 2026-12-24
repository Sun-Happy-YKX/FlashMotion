import multiprocessing
import os
import pickle
import random
from functools import partial
from pathlib import Path

import numpy
import torch
import torch.nn.functional as F
import wandb
from accelerate import Accelerator, DistributedDataParallelKwargs
from accelerate.state import AcceleratorState
from accelerate.utils import set_seed
from einops import rearrange
from torch.utils.data import DataLoader
from tqdm import tqdm

from dataset.dance_dataset import AISTPPDataset
from dataset.preprocess import increment_path
from model.adan import Adan
from model.flowmatching import FlowMatching
from model.metric import Metric
from model.model import DanceDecoder
from vis import SMPLSkeleton


def wrap(x):
    return {f"module.{key}": value for key, value in x.items()}


def maybe_wrap(x, num):
    return x if num == 1 else wrap(x)


class EDGE:
    def __init__(
        self,
        feature_type="baseline",
        checkpoint_path="",
        normalizer=None,
        EMA=True,
        learning_rate=2e-4,
        weight_decay=0.02,
        loss_weights=None,
        min_t=0.05,
        min_interval=0.05,
        fm_time_weight_power=2.0,
        cross_modal_fusion="adain",
        condition_selection=True,
        direction_fusion="sum",
        use_genre=True,
    ):
        torch.cuda.set_device(int(os.environ.get("LOCAL_RANK", "0")))
        ddp_kwargs = DistributedDataParallelKwargs(find_unused_parameters=True)
        self.accelerator = Accelerator(kwargs_handlers=[ddp_kwargs])
        set_seed(42)
        state = AcceleratorState()
        num_processes = state.num_processes
        use_baseline_feats = feature_type == "baseline"

        pos_dim = 3
        rot_dim = 24 * 6
        self.repr_dim = repr_dim = pos_dim + rot_dim + 4
        feature_dim = 35 if use_baseline_feats else 4800

        horizon_seconds = 40
        FPS = 30
        self.horizon = horizon = horizon_seconds * FPS

        self.accelerator.wait_for_everyone()

        checkpoint = None
        self.start_epoch = 1
        if checkpoint_path != "":
            checkpoint = torch.load(
                checkpoint_path,
                map_location=self.accelerator.device,
                weights_only=False,
            )
            self.normalizer = checkpoint["normalizer"]
            checkpoint_epoch = checkpoint.get("epoch")
            if checkpoint_epoch is None:
                checkpoint_name = Path(checkpoint_path).stem
                if checkpoint_name.startswith("train-"):
                    checkpoint_epoch = int(checkpoint_name.split("-")[-1])
            if checkpoint_epoch is not None:
                self.start_epoch = int(checkpoint_epoch) + 1

        model = DanceDecoder(
            nfeats=repr_dim,
            seq_len=horizon,
            latent_dim=512,
            ff_size=1024,
            num_layers=8,
            num_heads=8,
            dropout=0.1,
            cond_feature_dim=feature_dim,
            activation=F.gelu,
            num_genres=16,
            cross_modal_fusion=cross_modal_fusion,
            condition_selection=condition_selection,
            direction_fusion=direction_fusion,
            use_genre=use_genre,
        )

        smpl = SMPLSkeleton(self.accelerator.device)
        flow_matching = FlowMatching(
            model,
            horizon,
            repr_dim,
            smpl,
            sigma=0.1,
            loss_type="l2",
            loss_weights=loss_weights,
            min_t=min_t,
            min_interval=min_interval,
            fm_time_weight_power=fm_time_weight_power,
        )
        if checkpoint is not None:
            flow_matching.set_normalizer(self.normalizer)

        print(
            "Model has {} parameters".format(
                sum(y.numel() for y in model.parameters())
            )
        )

        self.model = self.accelerator.prepare(model)
        flow_matching.model = self.model
        self.flow_matching = flow_matching.to(self.accelerator.device)
        optim = Adan(
            model.parameters(), lr=learning_rate, weight_decay=weight_decay
        )
        self.optim = self.accelerator.prepare(optim)

        if checkpoint_path != "":
            self.model.load_state_dict(
                maybe_wrap(checkpoint["model_state_dict"], num_processes)
            )
            if "optimizer_state_dict" in checkpoint:
                self.optim.load_state_dict(checkpoint["optimizer_state_dict"])

    def eval(self):
        self.flow_matching.eval()

    def train(self):
        self.flow_matching.train()

    def prepare(self, objects):
        return self.accelerator.prepare(*objects)

    def train_loop(self, opt):
        # Note: The released FineDance (cross_genre) and FlowerDance dataset packages
        # only provide `train` and `test` splits (`train_tensor_dataset.pkl` and
        # `test_tensor_dataset.pkl`, without a separate `val` split).
        train_tensor_dataset_path = os.path.join(
            opt.processed_data_dir, "train_tensor_dataset.pkl"
        )
        test_tensor_dataset_path = os.path.join(
            opt.processed_data_dir, "test_tensor_dataset.pkl"
        )
        if (
            not opt.no_cache
            and os.path.isfile(train_tensor_dataset_path)
            and os.path.isfile(test_tensor_dataset_path)
        ):
            train_dataset = pickle.load(open(train_tensor_dataset_path, "rb"))
            test_dataset = pickle.load(open(test_tensor_dataset_path, "rb"))
        else:
            train_dataset = AISTPPDataset(
                data_path=opt.data_path,
                backup_path=opt.processed_data_dir,
                train=True,
                force_reload=opt.force_reload,
            )
            test_dataset = AISTPPDataset(
                data_path=opt.data_path,
                backup_path=opt.processed_data_dir,
                train=False,
                normalizer=train_dataset.normalizer,
                cond_normalizer=train_dataset.cond_normalizer,
                force_reload=opt.force_reload,
            )
            if self.accelerator.is_main_process:
                print(f"Saving train dataset to: {train_tensor_dataset_path}")
                print(f"Saving test dataset to: {test_tensor_dataset_path}")
                pickle.dump(
                    train_dataset, open(train_tensor_dataset_path, "wb")
                )
                pickle.dump(test_dataset, open(test_tensor_dataset_path, "wb"))

        self.normalizer = test_dataset.normalizer
        self.flow_matching.set_normalizer(self.normalizer)

        num_cpus = multiprocessing.cpu_count()
        train_data_loader = DataLoader(
            train_dataset,
            batch_size=opt.batch_size,
            shuffle=True,
            num_workers=min(opt.num_workers, num_cpus),
            pin_memory=True,
            drop_last=True,
            worker_init_fn=self.worker_init_fn,
        )
        test_data_loader = DataLoader(
            test_dataset,
            batch_size=len(test_dataset),
            shuffle=False,
            num_workers=2,
            pin_memory=True,
            drop_last=False,
            worker_init_fn=self.worker_init_fn,
        )

        train_data_loader = self.accelerator.prepare(train_data_loader)
        load_loop = (
            partial(tqdm, position=1, desc="Batch")
            if self.accelerator.is_main_process
            else lambda x: x
        )
        if self.accelerator.is_main_process:
            save_dir = str(increment_path(Path(opt.project) / opt.exp_name))
            opt.exp_name = save_dir.split("/")[-1]
            wandb.init(project=opt.wandb_pj_name, name=opt.exp_name)
            save_dir = Path(save_dir)
            wdir = save_dir / "weights"
            wdir.mkdir(parents=True, exist_ok=True)

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        gt_dir = os.path.join(opt.data_path, "test")
        metric = Metric(gt_dir, device) if opt.eval_on_save else None

        self.accelerator.wait_for_everyone()
        for epoch in range(self.start_epoch, opt.epochs + 1):
            avg_fm_loss, avg_rec_loss, avg_vloss = 0, 0, 0
            avg_accloss, avg_fkloss, avg_floorloss = 0, 0, 0
            self.train()
            for step, (x, cond, filename, wavnames, genre) in tqdm(
                enumerate(load_loop(train_data_loader))
            ):
                total_loss, (
                    fm_loss,
                    loss,
                    v_loss,
                    acc_loss,
                    fk_loss,
                    floor_loss,
                ) = self.flow_matching(x, cond, genre)
                self.optim.zero_grad()
                self.accelerator.backward(total_loss)
                if opt.max_grad_norm > 0:
                    self.accelerator.clip_grad_norm_(
                        self.model.parameters(), opt.max_grad_norm
                    )
                self.optim.step()

                if self.accelerator.is_main_process:
                    avg_rec_loss += loss.detach().cpu().numpy()
                    avg_vloss += v_loss.detach().cpu().numpy()
                    avg_accloss += acc_loss.detach().cpu().numpy()
                    avg_fkloss += fk_loss.detach().cpu().numpy()
                    avg_floorloss += floor_loss.detach().cpu().numpy()
                    avg_fm_loss += fm_loss.detach().cpu().numpy()
                    if step % opt.ema_interval == 0:
                        self.flow_matching.ema.update_model_average(
                            self.flow_matching.master_model,
                            self.flow_matching.model,
                        )

            if self.accelerator.is_main_process:
                avg_rec_loss /= len(train_data_loader)
                avg_vloss /= len(train_data_loader)
                avg_accloss /= len(train_data_loader)
                avg_fkloss /= len(train_data_loader)
                avg_floorloss /= len(train_data_loader)
                avg_fm_loss /= len(train_data_loader)
                log_dict = {
                    "FM Loss": avg_fm_loss,
                    "Rec Loss": avg_rec_loss,
                    "V Loss": avg_vloss,
                    "Acc Loss": avg_accloss,
                    "FK Loss": avg_fkloss,
                    "Floor Loss": avg_floorloss,
                }
                print(log_dict)

            if (epoch % opt.save_interval) == 0:
                self.accelerator.wait_for_everyone()
                if self.accelerator.is_main_process:
                    self.eval()
                    wandb.log(log_dict)
                    unwrapped = self.accelerator.unwrap_model(self.model)
                    ckpt = {
                        "model_state_dict": unwrapped.state_dict(),
                        "normalizer": self.normalizer,
                        "prediction_type": "x0",
                        "root_representation": "vx_vy_z",
                        "height_axis": "z",
                        "min_t": self.flow_matching.min_t,
                        "min_interval": self.flow_matching.min_interval,
                        "fm_time_weight_power": self.flow_matching.fm_time_weight_power,
                        "cross_modal_fusion": unwrapped.cross_modal_fusion,
                        "condition_selection": unwrapped.condition_selection,
                        "direction_fusion": unwrapped.direction_fusion,
                        "max_grad_norm": opt.max_grad_norm,
                        "sampling_steps": list(opt.eval_sampling_steps),
                        "epoch": epoch,
                        "optimizer_state_dict": self.optim.state_dict(),
                    }
                    torch.save(ckpt, os.path.join(wdir, f"train-{epoch}.pt"))
                    print(f"[MODEL SAVED at Epoch {epoch}]")

                    if opt.eval_on_save and metric is not None:
                        (x, cond, filename, wavnames, genre) = next(
                            iter(test_data_loader)
                        )
                        cond, genre = cond.to(
                            self.accelerator.device
                        ), genre.to(self.accelerator.device)
                        for sampling_steps in opt.eval_sampling_steps:
                            eval_name = (
                                f"train_{opt.exp_name}_{sampling_steps}step"
                            )
                            self.flow_matching.render_sample(
                                x.shape,
                                cond,
                                genre,
                                self.normalizer,
                                epoch,
                                os.path.join(opt.render_dir, eval_name),
                                os.path.join(opt.eval_dir, eval_name),
                                name=filename,
                                sound=True,
                                n_steps=sampling_steps + 1,
                            )
                            metric.calculate_metric(
                                os.path.join(
                                    opt.eval_dir, eval_name, str(epoch)
                                ),
                                device,
                            )

                self.accelerator.wait_for_everyone()

        if self.accelerator.is_main_process:
            wandb.run.finish()

    def test_loop(self, opt):
        train_tensor_dataset_path = os.path.join(
            opt.processed_data_dir, "train_tensor_dataset.pkl"
        )
        train_dataset = pickle.load(open(train_tensor_dataset_path, "rb"))

        test_tensor_dataset_path = os.path.join(
            opt.processed_data_dir, "test_tensor_dataset.pkl"
        )
        if (
            not opt.no_cache
            and os.path.isfile(train_tensor_dataset_path)
            and os.path.isfile(test_tensor_dataset_path)
        ):
            test_dataset = pickle.load(open(test_tensor_dataset_path, "rb"))
        else:
            test_dataset = AISTPPDataset(
                data_path=opt.data_path,
                backup_path=opt.processed_data_dir,
                train=False,
                normalizer=train_dataset.normalizer,
                cond_normalizer=train_dataset.cond_normalizer,
                force_reload=opt.force_reload,
            )
            pickle.dump(test_dataset, open(test_tensor_dataset_path, "wb"))
        self.normalizer = test_dataset.normalizer
        self.flow_matching.set_normalizer(self.normalizer)

        test_data_loader = DataLoader(
            test_dataset,
            batch_size=len(test_dataset),
            shuffle=False,
            num_workers=2,
            pin_memory=True,
            drop_last=False,
            worker_init_fn=self.worker_init_fn,
        )
        save_dir = str(increment_path(Path(opt.project) / opt.exp_name))
        opt.exp_name = save_dir.split("/")[-1]

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        gt_dir = os.path.join(opt.data_path, "test")
        metric = None if opt.skip_metric else Metric(gt_dir, device)

        self.eval()
        (x, cond, filename, wavnames, genre) = next(iter(test_data_loader))
        cond, genre, epoch = (
            cond.to(self.accelerator.device),
            genre.to(self.accelerator.device),
            0,
        )
        self.flow_matching.render_sample(
            x.shape,
            cond,
            genre,
            self.normalizer,
            epoch,
            os.path.join(opt.render_dir, "train_" + opt.exp_name),
            os.path.join(opt.eval_dir, "train_" + opt.exp_name),
            name=filename,
            sound=True,
            n_steps=opt.sampling_steps + 1,
        )
        if metric is not None:
            metric.calculate_metric(
                os.path.join(opt.eval_dir, "train_" + opt.exp_name, str(epoch)),
                device,
            )

    def worker_init_fn(self, worker_id):
        seed = 42 + worker_id
        numpy.random.seed(seed)
        random.seed(seed)
        torch.manual_seed(seed)

    def render_sample(self, cond, genre, device, output_dir, file_name):
        cond = rearrange(torch.from_numpy(cond).to(device), "t c -> 1 t c")
        genre = torch.tensor([genre]).to(device)
        file_name = [os.path.join(output_dir, file_name.replace(".pkl", ".npy"))]
        b, t, c = cond.shape
        self.flow_matching.render_sample(
            (b, t, 151), cond, genre, self.normalizer, 0, None, output_dir, file_name
        )
