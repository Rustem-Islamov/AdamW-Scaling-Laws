# AdamW Scaling Laws

Code for studying optimizer hyperparameters and scaling in GPT-style language
model pretraining on GPT-2-tokenized FineWeb. The repository contains two
independent training codebases:

| Directory | Purpose | Model and optimizers |
|---|---|---|
| [NanoGPT](NanoGPT/) | Hyperparameter studies with a compact GPT baseline | Approximately 124M parameters; AdamW or Scion |
| [Peri-LN](Peri-LN/) | Width, depth, and token-budget scaling with BST hyperparameter transfer | Peri-LN GPT models from 162M to 1.39B parameters; AdamW |

Each directory has its own requirements, configuration, data preparation script,
and detailed README. **Run its commands from inside that directory**, since
configuration and data paths are relative to the working directory.

## Repository layout

```text
.
├── NanoGPT/
│   ├── train_gpt_adamw.py
│   ├── train_gpt_scion.py
│   ├── optimizers/scion.py
│   ├── configs/                 # AdamW and Scion configurations
│   ├── data/cached_fineweb100B.py
│   ├── utils/                  # Model, sharded loader, configuration helpers
│   ├── requirements.txt
│   └── README.md
└── Peri-LN/
    ├── train_gpt_adamw.py
    ├── configs/adamw.yaml       # BST defaults for a 162M model and 20B tokens
    ├── data/cached_fineweb100B.py
    ├── utils/                  # Model, optimizer setup, flat-file loader
    ├── requirements.txt
    ├── LICENSE
    └── README.md
```

## Setup

The intended training environment is Linux with NVIDIA GPUs, Python 3.10 or
newer, and a CUDA-enabled PyTorch 2.4 or newer build. Install PyTorch for your
CUDA version using the [official installation instructions](https://pytorch.org/get-started/locally/),
then install the requirements for the codebase you want to run.

Both codebases use Weights & Biases. Run `wandb login` and replace
`entity: "wandb_entity"` in the selected YAML configuration with your username
or team. To log locally without an account, set `WANDB_MODE=offline`.

## NanoGPT

The baseline has 12 layers, 6 attention heads, and width 768. It uses RoPE,
QK normalization, RMSNorm without learnable gains, a squared-ReLU MLP, and tied
input/output embeddings. Training uses distributed data parallelism, gradient
accumulation, bf16 autocast, and `torch.compile`.

- **AdamW:** separate hidden and embedding parameter groups. Embedding learning
  rates are multiplied by `emb_lr_ratio`, and their weight decay is divided by
  that ratio to keep the effective per-step decay equal across groups.
- **Scion:** spectral-norm updates for hidden matrices and sign-norm updates for
  embeddings, with independently configurable learning rates and norm scales.
- **Schedule:** configurable linear warmup, a constant phase, and linear warmdown.
- **Default budget:** `5100 * 512 * 1024`, approximately 2.67B training tokens.

From the repository root:

```bash
cd NanoGPT
python -m pip install -r requirements.txt

# Download approximately 3B training tokens plus the validation shard.
python data/cached_fineweb100B.py 31

# Run either optimizer on one GPU.
torchrun --standalone --nproc_per_node=1 train_gpt_adamw.py --config=configs/adamw.yaml
torchrun --standalone --nproc_per_node=1 train_gpt_scion.py --config=configs/scion.yaml
```

Data remains in header-bearing `fineweb_train_*.bin` and `fineweb_val_*.bin`
shards under `NanoGPT/data/fineweb100B/`. Increase the shard count for larger
token budgets. Training records W&B metrics and local run metadata in `logs/`.
The `save_every` configuration field is currently unused; checkpoints are not
written.

See the [NanoGPT README](NanoGPT/README.md) for configuration keys and more examples.

## Peri-LN

This codebase uses RMSNorm with learnable gains before and after each residual
branch, plus embedding and final normalization. The model combines RoPE,
QK normalization, a GELU MLP, untied input/output embeddings, muP width scaling
with base width 256, and CompleteP depth scaling with base depth 12.

AdamW uses parameter-specific learning rates and epsilon scaling, fully
decoupled weight decay, and gradient clipping. Its WSD schedule has linear
warmup, a constant phase, and a square-root cooldown to a configurable minimum
learning rate. **Here, `weight_decay` denotes the decay coefficient
`c = lr * lambda`; its meaning differs from NanoGPT's AdamW setting.**

BST transfers hyperparameters from a 162M-parameter reference model trained for
`T0 = 1.62B` tokens. For a model with `N` parameters and token budget `T`, it
keeps the base learning rate and sets:

```text
batch_size   = 128 * (T / 1.62e9)^(2/3), rounded to a multiple of 16
weight_decay = 1e-4 * (N / 162240000)^(-1/2) * (T / 1.62e9)^(-1/3)
```

The supplied configuration targets approximately 20B tokens with the 162M model,
global batch size 688, learning rate `2.19116e-2`, and decay `4.32871e-5`.
Apply the transfer rule by editing the YAML configuration; the training script
does not automatically derive these settings from a token budget.

From the repository root:

```bash
cd Peri-LN
python -m pip install -r requirements.txt

# Download approximately 25B training tokens and prepare flat token files.
python data/cached_fineweb100B.py 250

# Eight GPUs with device_batch_size=2 gives 43 accumulation steps.
torchrun --standalone --nproc_per_node=8 train_gpt_adamw.py --config=configs/adamw.yaml
```

Data preparation strips shard headers and concatenates tokens into
`Peri-LN/data/fineweb100B/train.bin` and `val.bin`. The loader samples a seeded
permutation of sequences. Running the downloader without an argument selects
all 1028 training shards, as used in the source experiments. The 250-shard
example has a different data order. Downloaded shards are retained alongside
the concatenated files, so allow disk space for both.

The token budget is `(max_steps + 1) * batch_size * sequence_length`.
See the [Peri-LN README](Peri-LN/README.md) for model configurations from 162M
to 1.39B parameters, memory settings, and the full configuration reference.

## Distributed training and data

For both codebases, `batch_size` is the global number of **sequences**, and it
must be divisible by `device_batch_size * number_of_GPUs`. Gradient accumulation
preserves that global batch size when the per-device batch is reduced. NanoGPT
also requires its validation-token count to be divisible by
`device_batch_size * sequence_length_eval * number_of_GPUs`.

Both downloaders use [kjj0/fineweb100B-gpt2](https://huggingface.co/datasets/kjj0/fineweb100B-gpt2).
The loaders expect different on-disk formats, so prepare data separately using
the downloader inside each codebase. Data, run logs, and model weights are not
included in this repository.

## Sources and licensing

- `NanoGPT/` was imported from the supplied `Simple-NanoGPT-main.zip` archive;
  its README retains the original attribution and citation.
- `Peri-LN/` was imported from the supplied `coscale-gpt-33B4.zip` archive;
  its README identifies the codebase as BST-CoScale. Its
  [MIT license](Peri-LN/LICENSE) is preserved in that directory.

The imported source files and their documentation are preserved as supplied.
