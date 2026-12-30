"""Build the parts of a run: accelerator, wandb, encoder, policy and optimizer."""

import logging
import os
import random
from datetime import timedelta
from pathlib import Path

import hydra
import numpy as np
import torch
import torch.distributed as dist
import wandb
from accelerate import Accelerator, DistributedDataParallelKwargs, InitProcessGroupKwargs
from hydra.core.hydra_config import HydraConfig
from hydra.types import RunMode
from omegaconf import OmegaConf

from models.diffusion_policy.clean_chunk import to_vec7
from training.data import split_demos
from utils.normalizer import LinearNormalizer

logger = logging.getLogger(__name__)


def seed_everything(random_seed: int):
    np.random.seed(random_seed)
    torch.manual_seed(random_seed)
    torch.cuda.manual_seed_all(random_seed)
    random.seed(random_seed)


def is_diffusion(cfg) -> bool:
    """True for the Diffusion Policy, False for VQ-BeT."""
    return "diffusion" in cfg.model["_target_"]


def make_accelerator(cfg) -> Accelerator:
    """Set up the processes, one per GPU, and write cfg.gpu_batch_size."""
    if HydraConfig.get().mode == RunMode.MULTIRUN:
        _init_slurm_process_group()
    process_group_kwargs = InitProcessGroupKwargs(
        timeout=timedelta(hours=2),  # Extended timeout for eval variance
    )
    dist_kwargs = DistributedDataParallelKwargs(find_unused_parameters=True)
    accelerator = Accelerator(log_with="wandb", kwargs_handlers=[process_group_kwargs, dist_kwargs])
    logger.info(f"Mixed precision: {accelerator.mixed_precision}")
    logger.info(f"rank: {accelerator.local_process_index}")
    logger.info(f"device: {accelerator.device}")
    assert cfg.batch_size % accelerator.num_processes == 0, (
        "Batch size must be divisible by the number of processes. "
        f"Batch_size: {cfg.batch_size} num_processes: {accelerator.num_processes}."
    )
    OmegaConf.set_struct(cfg, False)
    cfg.effective_batch_size = cfg.batch_size
    cfg.gpu_batch_size = cfg.batch_size // accelerator.num_processes
    OmegaConf.set_struct(cfg, True)
    return accelerator


def _init_slurm_process_group() -> None:
    """Start torch.distributed from the SLURM variables (hydra multirun)."""
    logger.info(" Multirun setup begin...")
    logger.info(f"SLURM_JOB_NODELIST={os.environ['SLURM_JOB_NODELIST']}")
    logger.info(f"DEBUGVAR={os.environ['DEBUGVAR']}")
    os.environ["RANK"] = os.environ["SLURM_PROCID"]
    os.environ["WORLD_SIZE"] = os.environ["SLURM_NTASKS"]
    os.environ["LOCAL_RANK"] = os.environ["SLURM_LOCALID"]
    try:
        dist.init_process_group(
            backend="nccl",
            init_method="env://",
            timeout=timedelta(hours=2),  # Extended timeout for eval variance
        )
        logger.info("Multirun setup completed.")
    except Exception as e:
        logger.error(f"DDP setup failed: {e}")
        raise
    torch.distributed.barrier()


def init_wandb(cfg, accelerator, snapshot_path: Path) -> str | None:
    """Start the wandb run on the main process, and return its id."""
    # Peek at the snapshot for the wandb run id before initializing wandb, so a
    # resumed job continues logging to the same run instead of starting a new one.
    wandb_run_id = None
    if snapshot_path.exists():
        peek = torch.load(snapshot_path, map_location="cpu", weights_only=False)
        wandb_run_id = peek.get("wandb_run_id")
        del peek

    if accelerator.is_main_process:
        wandb_config = OmegaConf.to_container(cfg, resolve=True)
        wandb_config["slurm_job_id"] = os.environ.get("SLURM_JOB_ID")
        wandb_kwargs = dict(
            project=cfg.wandb.project,
            entity=cfg.wandb.entity,
            config=wandb_config,
            name=os.getcwd().split("outputs/")[-1],  # the run folder, which hydra made current
        )
        if wandb_run_id is not None:
            wandb_kwargs["id"] = wandb_run_id
            wandb_kwargs["resume"] = "must"
        wandb_run_id = wandb.init(**wandb_kwargs).id
    return wandb_run_id


def build_encoder(cfg, accelerator):
    """The frozen visual encoder."""
    encoder = accelerator.prepare(hydra.utils.instantiate(cfg.encoder))
    for param in encoder.parameters():
        param.requires_grad = False
    encoder.eval()
    return encoder


def rollout_encoder(encoder, accelerator):
    """The encoder for the rollouts: its compiled version, if it has one.

    Rollouts keep one input shape. The embedding of the dataset does not, so it uses `encoder`.
    """
    encoder_raw = accelerator.unwrap_model(encoder)
    return encoder_raw.compiled() if hasattr(encoder_raw, "compiled") else encoder


def build_model(cfg, dataset, accelerator):
    """Build or load the policy. Returns (model, optimizer)."""
    # save_model() writes the whole model as one pickled module, so a
    # checkpoint replaces the model outright. It has to be loaded before the
    # setup, or else the normalizer and the optimizer bind to the model object we then discard.
    if cfg.load_path and cfg.get("init_from", None):
        raise ValueError("set load_path or init_from, not both")
    if cfg.load_path:
        ckpt = Path(cfg.load_path)
        if not ckpt.is_file():
            raise FileNotFoundError(f"load_path must be a model_<tag>.pt file written by save_model(), got: {ckpt}")
        print(f"Loading model from {ckpt} ...")
        # the file holds a whole nn.Module, not tensors
        model = torch.load(ckpt, map_location=cfg.device, weights_only=False).to(cfg.device)
    else:
        model = hydra.utils.instantiate(cfg.model).to(cfg.device)

    if cfg.get("init_from", None):
        init_from_checkpoint(model, Path(cfg.init_from))

    if is_diffusion(cfg):
        if model.predict != "noise":
            if getattr(dataset, "action_format", None) != "pose_chunk":
                raise ValueError(f"predict={model.predict} needs a dataset with action_format pose_chunk")
            dataset.use_measured_first_pose()
        _set_action_normalizer(cfg, model, dataset)

    optimizer = model.configure_optimizers(
        weight_decay=cfg.optim.weight_decay,
        learning_rate=cfg.optim.lr,
        betas=cfg.optim.get("betas", (0.9, 0.999)),  # only VQ-BeT reads them
    )
    return accelerator.prepare(model, optimizer)


def _set_action_normalizer(cfg, model, dataset) -> None:
    if getattr(model, "normalizer", None) is not None:
        print("Using the action normalizer stored in the checkpoint")
        return
    normalizer = LinearNormalizer()
    # optional fit settings, e.g. per (chunk position, dim) limits
    fit_kwargs = OmegaConf.to_container(cfg.get("action_normalizer", None) or OmegaConf.create({}), resolve=True)
    if model.predict == "noise":
        actions = dataset.get_all_actions()
    else:  # the 7-value chunks of the training demos
        train_data, _ = split_demos(cfg, dataset)
        actions = to_vec7(
            torch.cat(
                [
                    train_data.get_frames(i, range(train_data.get_seq_length(i)), skip=("obs", "goal"))["action"]
                    for i in range(len(train_data))
                ]
            )
        )
    normalizer.fit(actions, **fit_kwargs)
    model.set_normalizer(normalizer)


def init_from_checkpoint(model, checkpoint: Path) -> None:
    """Start a clean-chunk model from the averaged weights of a noise model that has 10-value pose chunks.

    The weights go into the network and into its average. The optimizer, the count of the average
    and the action normalizer stay new.
    """
    if model.predict == "noise":
        raise ValueError("init_from needs model.predict clean or prodmp. Use load_path for the same kind of model")
    if not checkpoint.is_file():
        raise FileNotFoundError(f"init_from must be a model_<tag>.pt file written by save_model(), got: {checkpoint}")
    old = torch.load(checkpoint, map_location="cpu", weights_only=False)
    if old.predict != "noise":
        raise ValueError(f"init_from needs a checkpoint that predicts the noise, got predict={old.predict}")
    old_weights = old.ema.averaged_model.state_dict()
    weights = model.noise_pred_net.state_dict()
    if old_weights.keys() != weights.keys():
        raise ValueError(f"init_from: layers in only one of the models: {sorted(old_weights.keys() ^ weights.keys())}")

    table = []  # (layer, action)
    for name, value in weights.items():
        source = old_weights[name]
        if name.startswith("head."):
            table.append((name, "new"))
            continue
        action = "copied"
        if name == "input_emb.weight" and source.shape[1] == 10 and value.shape[1] == 7:
            # Columns of [x, y, z, r6, gripper]. For a small rotation vector r, the X column of the
            # rotation matrix is (1, rz, -ry) and the Y column is (-rz, 1, rx)
            rx, ry, rz = source[:, 8], -source[:, 5], source[:, 4] - source[:, 6]
            source = torch.stack([*source[:, :3].unbind(1), rx, ry, rz, source[:, 9]], dim=1)
            action = "converted"
        if name == "input_emb.bias" and old_weights["input_emb.weight"].shape[1] == 10:
            # The dropped columns 3 and 7 are the diagonal values R00 and R11: 1 for a small rotation.
            # Their constant part goes into the bias
            identity = torch.tensor([0.0, 0, 0, 1, 0, 0, 0, 1, 0, 0]).expand(old.pred_horizon, -1)
            value3, value7 = old.normalizer.normalize(identity)[:, [3, 7]].mean(0).to(source)
            columns = old_weights["input_emb.weight"]
            source = source + columns[:, 3] * value3 + columns[:, 7] * value7
            action = "converted"
        if source.shape != value.shape:
            raise ValueError(f"init_from: {name} has shape {tuple(source.shape)}, not {tuple(value.shape)}")
        weights[name] = source
        table.append((name, action))

    model.noise_pred_net.load_state_dict(weights)
    model.ema.averaged_model.load_state_dict(model.noise_pred_net.state_dict())
    print(f"Weights from {checkpoint}:")
    for name, action in table:
        print(f"  {action:<10}{name}")


def count_parameters(model) -> tuple[int, int]:
    """Count total and trainable parameters."""
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total_params, trainable_params


def format_params(num_params: int) -> str:
    """Format parameter count in human-readable format."""
    if num_params >= 1e9:
        return f"{num_params / 1e9:.2f}B"
    elif num_params >= 1e6:
        return f"{num_params / 1e6:.2f}M"
    elif num_params >= 1e3:
        return f"{num_params / 1e3:.2f}K"
    else:
        return str(num_params)


def print_parameter_counts(encoder, model) -> None:
    print("\n" + "=" * 60)
    print("MODEL PARAMETER COUNTS")
    print("=" * 60)
    encoder_counts = count_parameters(encoder)
    model_counts = count_parameters(model)
    for name, (total, trainable) in [
        ("Encoder", encoder_counts),
        ("Policy Model", model_counts),
        ("Combined (Encoder + Policy)", tuple(map(sum, zip(encoder_counts, model_counts)))),
    ]:
        print(f"\n{name}:")
        print(f"  Total parameters:     {format_params(total):>10} ({total:,})")
        print(f"  Trainable parameters: {format_params(trainable):>10} ({trainable:,})")
