import inspect
from dataclasses import dataclass

import torch
import torch.nn as nn
from torch.nn import RMSNorm
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

BASE_WIDTH = 256  # muP base width
BASE_DEPTH = 12   # CompleteP base depth


def build_rope_cache(seq_len, n_elem, base=10000):
    theta = 1.0 / (base ** (torch.arange(0, n_elem, 2).float() / n_elem))
    seq_idx = torch.arange(seq_len) / 1
    idx_theta = torch.outer(seq_idx, theta).repeat(1, 2)
    return torch.cos(idx_theta), torch.sin(idx_theta)


def apply_rope(x, cos, sin):
    head_size = x.size(-1)
    x1 = x[..., :head_size // 2]
    x2 = x[..., head_size // 2:]
    rotated = torch.cat((-x2, x1), dim=-1)
    return ((x * cos) + (rotated * sin)).to(dtype=x.dtype)


class CausalSelfAttention(nn.Module):

    def __init__(self, config):
        super().__init__()
        head_dim = config.n_embd // config.n_head
        self.c_attn = nn.Linear(config.n_embd, 3 * config.n_embd, bias=False)
        self.q_norm = RMSNorm(head_dim, elementwise_affine=False)
        self.k_norm = RMSNorm(head_dim, elementwise_affine=False)
        self.c_proj = nn.Linear(config.n_embd, config.n_embd, bias=False)
        self.n_head = config.n_head
        self.n_embd = config.n_embd

    def forward(self, x, cos, sin):
        B, T, C = x.size()
        q, k, v = self.c_attn(x).split(self.n_embd, dim=2)
        k = k.view(B, T, self.n_head, C // self.n_head).transpose(1, 2)
        q = q.view(B, T, self.n_head, C // self.n_head).transpose(1, 2)
        v = v.view(B, T, self.n_head, C // self.n_head).transpose(1, 2)
        q, k = self.q_norm(q), self.k_norm(k)
        q, k = apply_rope(q, cos, sin), apply_rope(k, cos, sin)
        y = F.scaled_dot_product_attention(q, k, v, attn_mask=None, is_causal=True)
        y = y.transpose(1, 2).contiguous().view(B, T, C)
        return self.c_proj(y)


class MLP(nn.Module):

    def __init__(self, config):
        super().__init__()
        self.c_fc = nn.Linear(config.n_embd, 4 * config.n_embd, bias=False)
        self.gelu = nn.GELU()
        self.c_proj = nn.Linear(4 * config.n_embd, config.n_embd, bias=False)

    def forward(self, x):
        return self.c_proj(self.gelu(self.c_fc(x)))


class Block(nn.Module):

    def __init__(self, config):
        super().__init__()
        self.ln_1 = RMSNorm(config.n_embd)
        self.attn = CausalSelfAttention(config)
        self.ln_2 = RMSNorm(config.n_embd)
        # Peri-LN: RMSNorm on the output of each residual branch
        self.peri_attn = RMSNorm(config.n_embd)
        self.peri_mlp = RMSNorm(config.n_embd)
        # CompleteP (alpha = 1): residual branches scaled by BASE_DEPTH / n_layer
        self.depth_scale = BASE_DEPTH / config.n_layer
        self.mlp = MLP(config)

    def forward(self, x, cos, sin):
        x = x + self.depth_scale * self.peri_attn(self.attn(self.ln_1(x), cos, sin))
        x = x + self.depth_scale * self.peri_mlp(self.mlp(self.ln_2(x)))
        return x


@dataclass
class GPTConfig:
    sequence_length: int = 1024
    vocab_size: int = 50304
    n_layer: int = 12
    n_head: int = 12
    n_embd: int = 768
    gradient_checkpointing: bool = False


def param_role(name):
    if 'ln_' in name or 'peri_' in name:
        return 'norm'
    if 'wte' in name:
        return 'embedding'
    if 'lm_head' in name:
        return 'output'
    return 'hidden'


class GPT(nn.Module):

    def __init__(self, config):
        super().__init__()
        self.config = config
        # NOTE: construction order fixes the initial weights for a given seed
        blocks = nn.ModuleList([Block(config) for _ in range(config.n_layer)])
        self.transformer = nn.ModuleDict(dict(
            wte=nn.Embedding(config.vocab_size, config.n_embd),
            ln_e=RMSNorm(config.n_embd),
            h=blocks,
            ln_f=RMSNorm(config.n_embd),
        ))
        cos, sin = build_rope_cache(config.sequence_length, config.n_embd // config.n_head)
        self.register_buffer("cos", cos, persistent=False)
        self.register_buffer("sin", sin, persistent=False)
        self.lm_head = nn.Linear(config.n_embd, config.vocab_size, bias=False)
        # muP init: embedding N(0, 0.02), hidden matrices N(0, 1/fan_in), LM head zero
        with torch.no_grad():
            for name, p in self.named_parameters():
                role = param_role(name)
                if role == 'embedding':
                    nn.init.normal_(p, mean=0.0, std=0.02)
                elif role == 'output':
                    nn.init.zeros_(p)
                elif role == 'hidden':
                    nn.init.normal_(p, mean=0.0, std=(1.0 / p.shape[1]) ** 0.5)

    def forward(self, idx, targets=None):
        t = idx.size(1)
        x = self.transformer.ln_e(self.transformer.wte(idx))
        cos, sin = self.cos[:t], self.sin[:t]
        for block in self.transformer.h:
            if self.config.gradient_checkpointing and self.training:
                x = checkpoint(block, x, cos, sin, use_reentrant=False)
            else:
                x = block(x, cos, sin)
        logits = self.lm_head(self.transformer.ln_f(x))
        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1), ignore_index=-1)
        return logits, loss

    def configure_optimizers(self, lr, weight_decay, betas, eps, device_type):
        """AdamW with muP per-parameter learning rates and fully decoupled weight decay.

        lr:  lr_scale = 1 for embedding and norms, BASE_WIDTH / n_embd for all matrices
        eps: eps_scale = 1 for embedding, norms and LM head, (BASE_WIDTH / n_embd) *
             (BASE_DEPTH / n_layer) for hidden matrices (muP + CompleteP)
        wd:  `weight_decay` is the decoupled c = eta * lambda, so each step shrinks every parameter
             by sched(t) * c, where sched(t) = lr_t / lr (Loshchilov & Hutter, Alg. 2)
        """
        n, d = self.config.n_embd, BASE_DEPTH / self.config.n_layer
        groups = {}
        for name, p in self.named_parameters():
            role = param_role(name)
            lr_scale = 1.0 if role in ('embedding', 'norm') else BASE_WIDTH / n
            eps_scale = 1.0
            if role == 'hidden':
                eps_scale = BASE_WIDTH / n
                eps_scale *= d
            key = ((weight_decay / lr) / lr_scale, lr_scale, eps * eps_scale)
            groups.setdefault(key, []).append(p)
        param_groups = [{'params': ps, 'weight_decay': wd, 'lr_scale': s, 'eps': e}
                        for (wd, s, e), ps in groups.items()]
        fused = device_type == 'cuda' and 'fused' in inspect.signature(torch.optim.AdamW).parameters
        return torch.optim.AdamW(param_groups, lr=lr, betas=betas, **(dict(fused=True) if fused else {}))
