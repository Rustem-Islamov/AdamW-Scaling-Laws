import os
import math
import time
import wandb
import torch
import torch.distributed as dist

from argparse import ArgumentParser
from contextlib import nullcontext
from torch.nn.parallel import DistributedDataParallel as DDP
from utils.gpt import GPT, GPTConfig
from utils.dataloader import DataLoader
from utils.configs import load_config

parser = ArgumentParser()
parser.add_argument("--config", type=str, required=True, help="Path to YAML config")
args = load_config(parser.parse_args().config)

cuda = torch.cuda.is_available()
dist.init_process_group(backend='nccl' if cuda else 'gloo')
ddp_rank = int(os.environ['RANK'])
ddp_local_rank = int(os.environ['LOCAL_RANK'])
ddp_world_size = int(os.environ['WORLD_SIZE'])
device = f'cuda:{ddp_local_rank}' if cuda else 'cpu'
if cuda:
    torch.cuda.set_device(device)
master_process = (ddp_rank == 0)

# rank-offset seed; DDP broadcasts the weights of rank 0 (seed = args.seed)
torch.manual_seed(args.seed + ddp_rank)
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
ctx = torch.amp.autocast(device_type='cuda', dtype=torch.bfloat16) if cuda else nullcontext()

B, T = args.device_batch_size, args.sequence_length
assert args.batch_size % (B * ddp_world_size) == 0
train_accumulation_steps = args.batch_size // (B * ddp_world_size)
train_loader = DataLoader(os.path.join(args.data_dir, 'train.bin'), B, T, ddp_rank, ddp_world_size,
                          seed=args.data_seed)

model = GPT(GPTConfig(sequence_length=T, n_layer=args.n_layer, n_head=args.n_head, n_embd=args.n_embd,
                      gradient_checkpointing=args.gradient_checkpointing)).to(device)
optimizer = model.configure_optimizers(args.lr, args.weight_decay, (args.beta1, args.beta2), args.eps,
                                       'cuda' if cuda else 'cpu')
raw_model = model
model = DDP(model, device_ids=[ddp_local_rank] if cuda else None, gradient_as_bucket_view=True)


def get_lr(it):
    # linear warmup, constant, then 1 - sqrt(x) cooldown over the last cooldown_frac of max_steps
    min_lr = args.min_lr_ratio * args.lr
    if it < args.warmup_steps:
        return args.lr * (it + 1) / (args.warmup_steps + 1)
    if it > args.max_steps:
        return min_lr
    cooldown = int(round(args.cooldown_frac * args.max_steps))
    if it < args.max_steps - cooldown:
        return args.lr
    x = (it - (args.max_steps - cooldown)) / max(1, cooldown)
    return min_lr + (1.0 - math.sqrt(x)) * (args.lr - min_lr)


@torch.no_grad()
def val_loss(tokens):
    # first `tokens` tokens of the validation split in the (data_seed + 1) permutation, on rank 0
    raw_model.eval()
    loader = DataLoader(os.path.join(args.data_dir, 'val.bin'), B, T, 0, 1, seed=args.data_seed + 1)
    losses = torch.zeros(max(1, tokens // (B * T)))
    for k in range(len(losses)):
        x, y = loader.next_batch()
        with ctx:
            _, loss = raw_model(x.to(device), y.to(device))
        losses[k] = loss.item()
    raw_model.train()
    return losses.mean().item()


if master_process:
    print(f"parameters: {sum(p.numel() for p in raw_model.parameters()):,} | "
          f"batch {args.batch_size} x {T} tokens | {B} x {ddp_world_size} GPUs x {train_accumulation_steps}")
    wandb.init(project=args.project, entity=args.entity, name=args.run, config=vars(args))

x, y = train_loader.next_batch()
step = 0
while True:
    lr = get_lr(step)
    for group in optimizer.param_groups:
        group['lr'] = lr * group['lr_scale']
    if master_process and args.val_loss_every > 0 and step > 0 and step % args.val_loss_every == 0:
        wandb.log({"val_loss": val_loss(args.val_tokens)}, step=step)

    t0 = time.time()
    train_loss = torch.zeros((), device=device)
    for i in range(train_accumulation_steps):
        model.require_backward_grad_sync = (i == train_accumulation_steps - 1)
        with ctx:
            _, loss = model(x.to(device), y.to(device))
            loss = loss / train_accumulation_steps
        train_loss += loss.detach()
        x, y = train_loader.next_batch()
        loss.backward()
    grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
    optimizer.step()
    optimizer.zero_grad(set_to_none=True)

    if master_process:
        wandb.log({"train_loss": train_loss.item(), "lr": lr, "grad_norm": grad_norm.item(),
                   "tokens/sec": args.batch_size * T / (time.time() - t0)}, step=step)
    step += 1
    if step > args.max_steps:
        break

if master_process:
    final = val_loss(args.final_val_tokens)
    print(f"final val loss: {final:.6f}")
    wandb.log({"val_loss": final, "run/finish_val_loss": final}, step=step)
    wandb.finish()
dist.destroy_process_group()
