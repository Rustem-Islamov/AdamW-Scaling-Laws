# BST-CoScale

A minimal PyTorch setup for training Peri-LN GPT-style models (162M to 1.39B parameters) on
[FineWeb](https://huggingface.co/datasets/kjj0/fineweb100B-gpt2) with **AdamW**, using the **BST**
hyperparameter transfer rule. Runs are tracked with [Weights & Biases](https://wandb.ai).

**Model:** Peri-LN (RMSNorm on the input and output of every residual branch, plus embedding and
final RMSNorm, learnable gains), muP width scaling (base width 256), CompleteP depth scaling (base
depth 12), RoPE, QK-norm, GELU MLP, no biases, untied input/output embeddings, head dimension 64,
bf16 autocast.

**Optimizer:** AdamW with muP learning rates (`lr` for embedding and norm gains, `lr * 256 / n_embd`
for all matrices), fully decoupled weight decay (`weight_decay` is `c = lr * lambda`), gradient
clipping at 1.0. The LR schedule is WSD: linear warmup (10% of the steps), constant, then a
`1 - sqrt` cooldown over the last 20% to `0.1 * lr`.

**BST:** the base configuration is tuned on the 162M model at `T0 = 1.62B` tokens:
`batch_size = 128`, `lr = 2.19e-2`, `weight_decay = 1e-4`. For a token budget `T` and a model with
`N` total parameters, BST keeps `lr` and sets

- `batch_size = 128 * (T / T0)^(2/3)`, rounded to a multiple of 16,
- `weight_decay = 1e-4 * (N / N_162M)^(-1/2) * (T / T0)^(-1/3)`, with `N_162M = 162,240,000`.

At `T = 20B` tokens this gives `batch_size = 688` and, for the 162M model, `weight_decay = 4.33e-5`,
which is the default config.

## Repository layout

```
.
├── train_gpt_adamw.py        # training script (DDP, gradient accumulation, W&B logging)
├── configs/
│   └── adamw.yaml            # BST, 162M model, T = 20B tokens
├── data/
│   └── cached_fineweb100B.py # downloads pre-tokenized FineWeb shards, writes train.bin / val.bin
└── utils/
    ├── gpt.py                # model and optimizer
    ├── dataloader.py         # token loader
    └── configs.py            # YAML loading
```

## Requirements

- Linux with NVIDIA GPUs and a CUDA-enabled PyTorch build
- Python >= 3.10
- PyTorch >= 2.4
- Python packages: `torch`, `numpy`, `pyyaml`, `wandb`, `huggingface_hub`

## Installation

```bash
conda create -n bst python=3.11 -y
conda activate bst

# Install PyTorch matching your CUDA version (see https://pytorch.org/get-started/locally/)
pip install torch --index-url https://download.pytorch.org/whl/cu124

pip install -r requirements.txt
```

## Weights & Biases

1. Log in with `wandb login`.
2. In `configs/adamw.yaml`, replace the placeholder `entity: "wandb_entity"` with your W&B
   username or team.

To run without an account, use `export WANDB_MODE=offline`.

## Data

```bash
python data/cached_fineweb100B.py        # all 1028 chunks (~102.8B tokens)
python data/cached_fineweb100B.py 250    # ~25B tokens, enough for a 20B-token run
```

This writes `data/fineweb100B/train.bin` and `val.bin`. Sequences are drawn in a random order
seeded by `data_seed`; our runs used all 1028 chunks.

## Running training

```bash
torchrun --standalone --nproc_per_node=8 train_gpt_adamw.py --config=configs/adamw.yaml
```

`batch_size % (device_batch_size * n_gpus) == 0` is required; gradient accumulation makes up the
difference. Other model sizes change the model shape and `weight_decay` (`lr` and `batch_size` stay
the same), at `T = 20B` tokens:

| model | parameters | `n_layer` | `n_head` | `n_embd` | `weight_decay` | `device_batch_size` (40 GB GPU) |
|---|---|---|---|---|---|---|
| 162M | 162,240,000 | 12 | 12 | 768 | 4.32871e-5 | 2 |
| 304M | 304,416,768 | 16 | 16 | 1024 | 3.16012e-5 | 2 |
| 834M | 834,161,664 | 24 | 24 | 1536 | 1.90903e-5 | 2 |
| 1.39B | 1,385,715,584 | 29 | 29 | 1856 | 1.48116e-5 | 1, with `gradient_checkpointing: true` |

The 1.39B models in the paper were trained on H200 GPUs with `device_batch_size: 16` and batch
sizes rounded to a multiple of 64 (704 for BST).

## Configuration

| Key | Meaning |
|---|---|
| `project`, `entity`, `run` | W&B project, entity and run name |
| `data_dir` | Directory with `train.bin` and `val.bin` |
| `batch_size` | Global batch size **in sequences** (tokens per step = `batch_size * sequence_length`) |
| `device_batch_size` | Sequences per GPU per forward/backward pass |
| `max_steps`, `warmup_steps` | Training steps (updates at steps `0..max_steps`) and warmup length |
| `cooldown_frac`, `min_lr_ratio` | Fraction of steps in the cooldown and final LR as a fraction of `lr` |
| `val_loss_every`, `val_tokens` | Evaluation interval and validation tokens per evaluation |
| `final_val_tokens` | Validation tokens of the final evaluation |
| `n_layer`, `n_head`, `n_embd` | Model size |
| `lr` | Peak learning rate (muP-scaled per parameter) |
| `weight_decay` | Decoupled weight decay `c = lr * lambda` |
| `beta1`, `beta2`, `eps`, `grad_clip` | AdamW and gradient clipping |
| `seed`, `data_seed` | Initialization seed and data-order seed |

**Token budget:** `tokens = (max_steps + 1) * batch_size * sequence_length`; the default config
gives `28389 * 688 * 1024 ≈ 20.0B` tokens. For another budget, set `batch_size` and `weight_decay` by
the BST rule, `max_steps = round(T / (batch_size * 1024))` and `warmup_steps = round(0.1 * max_steps)`.

## Outputs

- **W&B:** `train_loss`, `val_loss`, `lr`, `grad_norm`, `tokens/sec`, and the final `run/finish_val_loss`.

## Data source

Training data comes from [`kjj0/fineweb100B-gpt2`](https://huggingface.co/datasets/kjj0/fineweb100B-gpt2),
a GPT-2-tokenized version of FineWeb. The model structure follows the
[nanoGPT](https://github.com/karpathy/nanoGPT) lineage.
