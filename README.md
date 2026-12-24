# Patch Policy: Efficient Embodied Control via Dense Visual Representations

[[Project Website]](https://patch-policy.github.io/) [[Paper]](https://arxiv.org/abs/2607.18236v1) [[Dataset]](https://huggingface.co/datasets/gaoyuezhou/patch-policy-datasets)

[Gaoyue Zhou](https://gaoyuezhou.github.io/), [Zichen Jeff Cui](https://jeffcui.com/), [Ada Langford](https://www.linkedin.com/in/ada-langford-231883332/), [Bowen Tan](https://bowen-tan.com/), [Yann LeCun](http://yann.lecun.com/) and [Lerrel Pinto](https://www.lerrelpinto.com/), New York University, Meta AI, AMI Labs


![Method overview](assets/method.png)

This repo contains code for training and reproducing sim environment experiments across four simulation environments: Push-T, Block Pushing, LIBERO Goal, and Cube.

## Getting Started

1. [Setup](#setup)
2. [Datasets](#datasets)
3. [Training a policy](#training-a-policy)
4. [Choosing the visual encoder](#choosing-the-visual-encoder)

## Setup

Dependencies are managed with [uv](https://docs.astral.sh/uv/). It installs Python 3.12 and
everything else, including the CUDA build of PyTorch:

```
uv sync                     # Push-T only
uv sync --all-extras        # all four environments
```

Extras are per environment: `--extra blockpush`, `--extra libero`, `--extra cube`.

Run commands through `uv run` (e.g. `uv run python train_policy.py ...`), or activate the
environment with `source .venv/bin/activate`.

Tested on Ubuntu 22.04 with CUDA 12.8. Training runs log to TensorBoard in each run directory; Weights & Biases logging is off by default.
To turn it on, log in with `wandb login`, set `wandb_entity` to your wandb username in `./configs/env_vars/env_vars.yaml`, and run with `WANDB_MODE=online`.

### Code format

`black` and `flake8` check each commit. Turn this on once per clone:

```
uv run pre-commit install --allow-missing-config
```

To check all files: `uv run pre-commit run --all-files`. The settings are in `pyproject.toml` (black) and `.flake8`.
Use built-in types in type hints: `list[int]` and `int | None`, not `List` and `Optional`.

## Datasets

The datasets for all four simulation environments are hosted on the Hugging Face Hub:
[**gaoyuezhou/patch-policy-datasets**](https://huggingface.co/datasets/gaoyuezhou/patch-policy-datasets).

| Environment    | Folder (after unzip) | Zip size |
| -------------- | -------------------- | -------- |
| Push-T         | `pusht_dataset`      | 61 MB    |
| Cube           | `cube_dataset`       | 2.2 GB   |
| LIBERO Goal    | `libero_dataset`     | 7.7 GB   |
| Block Pushing  | `block_push_dataset` | 5.9 GB   |

### Where the data lives

All datasets go to `~/data`, the dataset directory of this machine. Keep data out of the
repository. This repo uses:

```
~/data/patch_policy_datasets/
```

### Download

1. The Hugging Face Hub CLI is part of the environment already (`uv sync`).
2. Download the dataset repo to that directory (all four datasets live in it):
   ```
   uv run hf download gaoyuezhou/patch-policy-datasets \
     --repo-type dataset --local-dir ~/data/patch_policy_datasets
   ```
   To download only a subset, add e.g. `--include "pusht_dataset.zip"`.
3. Unzip each dataset in place:
   ```
   cd ~/data/patch_policy_datasets
   for f in *.zip; do unzip -q "$f" && rm "$f"; done
   ```

### Point the code at the data

The dataloading code reads from a single `dataset_root` directory — no code changes are needed, you only set this path.

- In `./configs/env_vars/env_vars.yaml`, set `dataset_root` to the unzipped directory (here `~/data/patch_policy_datasets`, written as an absolute path), and set `save_path` to where you want training/rollout results saved (e.g. the root directory of this repo).
- You can also override it per run: `uv run python train_policy.py --config-name train_pusht env_vars.dataset_root=/other/path`.

The expected layout under `dataset_root` is:
```
patch_policy_datasets/
├── pusht_dataset/
├── cube_dataset/
├── libero_dataset/
└── block_push_dataset/
```

> **Note:** The `.pth`/`.npy`/`.pkl` files are loaded with `torch.load` / `numpy`, which unpickle data. Only use datasets you trust.

### How a dataset is cached for training

> **Fork Note:** This storage format is an addition of this fork.

To speed up the load times of datasets with original arbitrary shape, each dataset class in [`datasets/`](./datasets/)
inherits from `TrajectoryDataset` and implements `get_frames`. It returns the raw frames of one episode:
images, actions and the goal.
See also [`template.py`](./datasets/template.py) which acts as a starting point for adding a new dataset.

The cache holds only embeddings of images. The dataset reader serves every other stream, such as the actions,
at every start. Changing the action format or the chunk length therefore needs no new cache.
`get_frames` takes `skip`, a list of stream names the caller already has. The reader does not load them.

So when a new dataset is loaded for the first time, and `train_policy` is invoked with `embedding_cache: file`,
the `FileEmbeddingDataset` class will go over each `sample in dataset` through `dataset[i]` and
build the cache before the first training run, as well as reusing the cache for later training runs.

Only image streams have a file:

- **`obs.dat`**: the camera images, already encoded into ViT patch features: `(N, views, patches, features)`
- **`goal.dat`**: only for image goals. The file exists only if `use_image_goal` is set.
  Dummy goals (a constant `1`, which the policy ignores) and one-hot goals are not stored.
  A dataset with `goal_per_episode = True` has one goal image for each episode.
  Its file then has one row per episode, not one per timestep.

`N` is the number of timesteps in the **whole dataset**. All episodes are joined end to end, without
padding, so these files do not show where an episode starts or ends. **`index.pt`** stores that:

```
              episode 0      episode 1            episode 2
obs.dat      [ 0  1  2  3  |  4  5  6  7  8  9  |  10 11 12 ]
               ^              ^                    ^
index.pt
  offsets      0              4                    10       first row of each episode
  seq_lengths  4              6                    3        number of timesteps
```

To find timestep 2 of episode 1, look up its offset and add the timestep: `4 + 2 = 6`.
Row 6 is that moment in every frame-indexed file. An episode-indexed `goal.dat` has one row for each episode.
Row 1 is the goal of episode 1.

Observations are ViT encodings and usually too large to go into RAM at once.
As such, for each batch during training, the relevant frames encodings are read form
`obs.dat` through `os.preadv` which is pointed to the right offset using `index.pt`.<br/>
One thread reads the batches into `loader_buffers` fixed buffers ([`datasets/loader.py`](./datasets/loader.py)).
The buffers limit the RAM. This loader works with one process (one GPU) only.<br/>

When a cache opens, its `seq_lengths` must equal the episode lengths of the dataset.
If they differ, the run stops with a `ValueError` that names the cache folder and the first episode that differs.
Delete that folder and run again.

#### Adding or changing the shape of a modailty

1. Return it from `get_frames` in the dataset class.
2. If it is an image stream, delete the old folder in `embedding_cache/`. The next run creates it again.
   Other streams need no new cache: the reader serves them.
3. Make the policy use it: pass it to the model in the training loop, add it to the model's input,
   and supply it during rollouts. Without this, it is stored but ignored.

A cache is stale, and needs a new folder, when one of these changes: the encoder config, the dataset directory,
`subset_fraction`, the embedding dtype, `use_image_goal`, or the export fingerprint (`export.yaml` and the size and
modification time of `actions.pth`). Each of them gives a new folder name automatically.
Actions are not part of the cache content.

## Training a policy

Policy training and online evaluation both run through `train_policy.py`, driven by the configs in `configs/`. A run trains the policy on top of a **frozen visual encoder** and periodically rolls it out in the simulator.

- **Diffusion policy** variants are available for every environment — append `_diffusion` to the config name (e.g. `train_pusht_diffusion`). The default configs use a VQ-BeT policy head.
- Checkpoints are written under `save_path`.

### Single-GPU configs

The config names above assume a node of 8 GPUs. We also provide `_1gpu` variants of
every config, tuned to fit within 32 GB of VRAM:

> **Fork Note:** The code in this repository, specifically the dataloader logic,
> was optimized for training and inference on a single 3090 RTX.
>
> Specifically, this repository uses Diffusion-Policy as its main driver, though
> VQ-BeT does work too.

```
python train_policy.py --config-name train_pusht_1gpu
python train_policy.py --config-name train_blockpush_1gpu
python train_policy.py --config-name train_cube_1gpu
MUJOCO_GL=egl python train_policy.py --config-name train_libero_goal_1gpu
```

These runs use DINOv2 ViT-S (`dino_patch`) and precompute the frozen encoder's
features once at startup. Observation windows are shortened where memory requires
it — LIBERO Goal VQ-BeT drops from 10 to 2, and Cube from 5 to 2 — and batch sizes
are set per environment. `_diffusion` variants are available here too (e.g.
`train_pusht_diffusion_1gpu`).

#### RAM limit

Local runs have a RAM limit: `max_ram_gb: 20` in `configs/cluster/local.yaml`. It covers the training
process and all simulators together. The run cannot use swap. SLURM runs do not have this limit.

At the start, `train_policy.py` moves itself into its own Linux memory group. It asks `systemd` for this group.
Without a `systemd` user session, the run stops with an error message.

- **Change the limit:** `max_ram_gb=24`
- **Turn the limit off:** `max_ram_gb=null`
- **`Killed` (exit code 137):** the run needed more RAM than `max_ram_gb`. Linux stopped all its processes.

A run saves `snapshot.pt` in its run directory after each epoch. To resume a stopped run, start it again with
the same config and the same run directory:

```
python train_policy.py --config-name train_libero_goal_diffusion_1gpu \
  hydra.run.dir=/path/to/outputs/libero_goal/2026-01-31/12-00-00
```

Launcher configs for submitting to a SLURM cluster are in `configs/cluster/`.

### Choosing the visual encoder

The encoder is frozen and selected via the `encoder` config group (`configs/encoder/`); off-the-shelf encoders need no training. The default is DINOv2 patch features (`dino_patch`). Override it on the command line:

```
python train_policy.py --config-name train_pusht encoder=webssl_patch
python train_policy.py --config-name train_pusht encoder=vjepa2_patch
python train_policy.py --config-name train_pusht encoder=dinov3_patch
python train_policy.py --config-name train_pusht encoder=siglip2_patch
```

Each of these uses dense patch features. Two pooled variants are also provided for comparison: `*_patch_avg_pool` (patch tokens mean-pooled into a single vector) is available for every encoder above as well as `dino`, and `*_cls` (the CLS token instead of patch tokens) is available for `dino`, `dinov3`, and `webssl`. ResNet-18 baselines (`resnet18_imagenet`, `resnet18_random`) and pretrained [DynaMo](https://dynamo-ssl.github.io/) encoders are also supported — see `configs/encoder/` for the full list.

> **Note (DINOv3):** the DINOv3 weights are hosted in a gated Hugging Face repo. To use the `dinov3_*` encoders, request access at [facebook/dinov3-vits16plus-pretrain-lvd1689m](https://huggingface.co/facebook/dinov3-vits16plus-pretrain-lvd1689m) and log in with `hf auth login` before launching.

## Citation

If you find our work useful, please consider citing:

```bibtex
@misc{zhou2026patchpolicyefficientembodied,
      title={Patch Policy: Efficient Embodied Control via Dense Visual Representations}, 
      author={Gaoyue Zhou and Zichen Jeff Cui and Ada Langford and Bowen Tan and Yann LeCun and Lerrel Pinto},
      year={2026},
      eprint={2607.18236},
      archivePrefix={arXiv},
      primaryClass={cs.RO},
      url={https://arxiv.org/abs/2607.18236}, 
}
```
