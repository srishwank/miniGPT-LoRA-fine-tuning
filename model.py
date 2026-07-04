"""
Miniature GPT-2 + LoRA Fine-tuning — Built from Scratch
=========================================================
Why build GPT-2 from scratch instead of loading from HuggingFace?
  1. You can explain every single parameter in an interview
  2. LoRA adapter injection is explicit — you see exactly which weight
     matrices get the low-rank decomposition
  3. No black-box: training loop, tokenizer, attention — all visible

Architecture: decoder-only transformer (GPT-2 style)
  Token embedding + positional embedding
  N × TransformerBlock:
    CausalSelfAttention (masked multi-head attention)
    MLP (feed-forward with GELU)
    LayerNorm (pre-norm style)
  Language model head (linear → vocab logits)

LoRA (Low-Rank Adaptation):
  Instead of updating W (d×k) during fine-tuning:
    W' = W + BA
    B ∈ R^(d×r), A ∈ R^(r×k), r ≪ min(d,k)
  Only B and A are trained — W stays frozen.
  Parameter reduction: (d×k) → r×(d+k)
  With r=4, d=128, k=128: 16384 → 1024 params (94% reduction)

Interview questions to prepare:
  Q: Why LoRA over full fine-tuning?
  A: Full fine-tuning updates all W (millions of params, needs GPU).
     LoRA freezes W, trains only BA — same expressive power for domain
     adaptation, 10-100x fewer trainable params, fits on CPU/small GPU.
  Q: Why low-rank decomposition specifically?
  A: Hypothesis from Hu et al. 2021: weight updates during fine-tuning
     have low intrinsic rank — the model doesn't need to move far from
     pretrained weights to adapt to a new domain.
  Q: How do you choose rank r?
  A: r=4 for narrow domain adaptation, r=8-16 for broader tasks.
     Higher r = more expressive but more params. We ablate on val loss.
  Q: What's the difference between LoRA and prefix tuning?
  A: Prefix tuning prepends learnable tokens to the input — modifies
     the sequence. LoRA modifies weight matrices directly — no sequence
     length overhead, compatible with any downstream use.
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from dataclasses import dataclass


# ─────────────────────────────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────────────────────────────
@dataclass
class GPTConfig:
    vocab_size:   int = 1000    # we build our own tokenizer
    block_size:   int = 128     # context length (max sequence length)
    n_layer:      int = 4       # number of transformer blocks
    n_head:       int = 4       # attention heads
    n_embd:       int = 128     # embedding dimension
    dropout:      float = 0.1
    # LoRA config
    lora_rank:    int = 4       # r in the paper — low-rank dimension
    lora_alpha:   float = 16.0  # scaling factor: delta_W = (alpha/r) * BA
    lora_dropout: float = 0.05


# ─────────────────────────────────────────────────────────────────────
# LORA LINEAR LAYER
# Wraps nn.Linear and adds low-rank adapter matrices B and A.
# During forward: output = x @ W.T + x @ A.T @ B.T * scale
# Only A and B have requires_grad=True — W is frozen.
# ─────────────────────────────────────────────────────────────────────
class LoRALinear(nn.Module):
    def __init__(self, base_linear: nn.Linear,
                 rank: int, alpha: float, dropout: float = 0.05):
        super().__init__()
        self.base   = base_linear
        self.rank   = rank
        self.scale  = alpha / rank   # scaling factor from paper

        in_f, out_f = base_linear.in_features, base_linear.out_features

        # Freeze base weights — they never get gradient updates
        for p in self.base.parameters():
            p.requires_grad = False

        # LoRA matrices — these are the ONLY trainable parameters
        # A initialized with Kaiming uniform (standard for linear layers)
        # B initialized to ZERO so delta_W = BA = 0 at start of training
        # This ensures fine-tuning starts from the pretrained model exactly
        self.lora_A = nn.Linear(in_f, rank, bias=False)
        self.lora_B = nn.Linear(rank, out_f, bias=False)
        nn.init.kaiming_uniform_(self.lora_A.weight, a=math.sqrt(5))
        nn.init.zeros_(self.lora_B.weight)

        self.lora_drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Base (frozen) path
        base_out = self.base(x)
        # LoRA path: x → dropout → A → B → scale
        lora_out = self.lora_B(self.lora_A(self.lora_drop(x))) * self.scale
        return base_out + lora_out

    def trainable_params(self) -> int:
        return sum(p.numel() for p in [self.lora_A.weight, self.lora_B.weight])

    def total_params(self) -> int:
        return sum(p.numel() for p in self.parameters())


# ─────────────────────────────────────────────────────────────────────
# CAUSAL SELF-ATTENTION
# Multi-head attention with causal mask (decoder-only).
# "Causal" = each token can only attend to itself and earlier tokens.
# ─────────────────────────────────────────────────────────────────────
class CausalSelfAttention(nn.Module):
    def __init__(self, config: GPTConfig, use_lora: bool = False):
        super().__init__()
        assert config.n_embd % config.n_head == 0
        self.n_head  = config.n_head
        self.n_embd  = config.n_embd
        self.head_dim = config.n_embd // config.n_head

        # Q, K, V projections — LoRA wraps these during fine-tuning
        self.c_attn = nn.Linear(config.n_embd, 3 * config.n_embd, bias=False)
        self.c_proj = nn.Linear(config.n_embd, config.n_embd, bias=False)
        self.attn_drop = nn.Dropout(config.dropout)
        self.proj_drop = nn.Dropout(config.dropout)

        # Causal mask — upper triangular -inf so future tokens are invisible
        self.register_buffer(
            'mask',
            torch.tril(torch.ones(config.block_size, config.block_size))
            .view(1, 1, config.block_size, config.block_size)
        )

        if use_lora:
            self.c_attn = LoRALinear(self.c_attn,
                                     config.lora_rank,
                                     config.lora_alpha,
                                     config.lora_dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, C = x.shape
        qkv = self.c_attn(x)
        q, k, v = qkv.split(self.n_embd, dim=2)

        # Reshape for multi-head attention
        def split_heads(t):
            return t.view(B, T, self.n_head, self.head_dim).transpose(1, 2)

        q, k, v = split_heads(q), split_heads(k), split_heads(v)

        # Scaled dot-product attention
        scale = 1.0 / math.sqrt(self.head_dim)
        att   = (q @ k.transpose(-2, -1)) * scale
        att   = att.masked_fill(self.mask[:, :, :T, :T] == 0, float('-inf'))
        att   = F.softmax(att, dim=-1)
        att   = self.attn_drop(att)

        out = att @ v
        out = out.transpose(1, 2).contiguous().view(B, T, C)
        return self.proj_drop(self.c_proj(out))


# ─────────────────────────────────────────────────────────────────────
# MLP FEED-FORWARD BLOCK
# Standard GPT-2 MLP: Linear → GELU → Linear
# 4x expansion: n_embd → 4*n_embd → n_embd
# GELU (Gaussian Error Linear Unit) chosen over ReLU — smoother,
# empirically better for transformers.
# ─────────────────────────────────────────────────────────────────────
class MLP(nn.Module):
    def __init__(self, config: GPTConfig, use_lora: bool = False):
        super().__init__()
        self.fc1  = nn.Linear(config.n_embd, 4 * config.n_embd, bias=False)
        self.fc2  = nn.Linear(4 * config.n_embd, config.n_embd, bias=False)
        self.drop = nn.Dropout(config.dropout)

        if use_lora:
            self.fc1 = LoRALinear(self.fc1, config.lora_rank,
                                  config.lora_alpha, config.lora_dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.drop(self.fc2(F.gelu(self.fc1(x))))


# ─────────────────────────────────────────────────────────────────────
# TRANSFORMER BLOCK
# Pre-norm style (LayerNorm before sublayer, not after).
# Pre-norm is more stable for deep models — GPT-3 and LLaMA use it.
# ─────────────────────────────────────────────────────────────────────
class TransformerBlock(nn.Module):
    def __init__(self, config: GPTConfig, use_lora: bool = False):
        super().__init__()
        self.ln1  = nn.LayerNorm(config.n_embd)
        self.attn = CausalSelfAttention(config, use_lora)
        self.ln2  = nn.LayerNorm(config.n_embd)
        self.mlp  = MLP(config, use_lora)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.ln1(x))   # residual connection
        x = x + self.mlp(self.ln2(x))    # residual connection
        return x


# ─────────────────────────────────────────────────────────────────────
# FULL GPT MODEL
# ─────────────────────────────────────────────────────────────────────
class MiniGPT(nn.Module):
    def __init__(self, config: GPTConfig, use_lora: bool = False):
        super().__init__()
        self.config   = config
        self.use_lora = use_lora

        self.transformer = nn.ModuleDict({
            'wte':  nn.Embedding(config.vocab_size, config.n_embd),  # token embed
            'wpe':  nn.Embedding(config.block_size, config.n_embd),  # position embed
            'drop': nn.Dropout(config.dropout),
            'h':    nn.ModuleList([
                TransformerBlock(config, use_lora)
                for _ in range(config.n_layer)
            ]),
            'ln_f': nn.LayerNorm(config.n_embd),
        })
        # LM head: projects n_embd → vocab_size (no bias, tied to embedding)
        self.lm_head = nn.Linear(config.n_embd, config.vocab_size, bias=False)
        # Weight tying: share embedding and lm_head weights
        # Reduces params + regularizes (forces model to use consistent representations)
        self.transformer['wte'].weight = self.lm_head.weight

        self._init_weights()

    def _init_weights(self):
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.normal_(module.weight, mean=0.0, std=0.02)
            elif isinstance(module, nn.Embedding):
                nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(self, idx: torch.Tensor,
                targets: torch.Tensor = None):
        B, T = idx.shape
        assert T <= self.config.block_size, \
            f"Sequence length {T} exceeds block_size {self.config.block_size}"

        pos = torch.arange(T, device=idx.device)
        tok_emb = self.transformer['wte'](idx)
        pos_emb = self.transformer['wpe'](pos)
        x = self.transformer['drop'](tok_emb + pos_emb)

        for block in self.transformer['h']:
            x = block(x)

        x = self.transformer['ln_f'](x)
        logits = self.lm_head(x)

        loss = None
        if targets is not None:
            # Cross-entropy over flattened sequence
            loss = F.cross_entropy(
                logits.view(-1, self.config.vocab_size),
                targets.view(-1),
                ignore_index=-1,
            )
        return logits, loss

    @torch.no_grad()
    def generate(self, idx: torch.Tensor, max_new_tokens: int,
                 temperature: float = 1.0, top_k: int = 40) -> torch.Tensor:
        """
        Autoregressive generation with top-k sampling.
        temperature: >1 = more random, <1 = more deterministic
        top_k: only sample from top-k most likely next tokens
        """
        for _ in range(max_new_tokens):
            idx_cond = idx[:, -self.config.block_size:]
            logits, _ = self(idx_cond)
            logits = logits[:, -1, :] / temperature

            # Top-k filtering: set all logits outside top-k to -inf
            if top_k is not None:
                v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                logits[logits < v[:, -1:]] = float('-inf')

            probs = F.softmax(logits, dim=-1)
            next_tok = torch.multinomial(probs, num_samples=1)
            idx = torch.cat([idx, next_tok], dim=1)
        return idx

    def param_stats(self) -> dict:
        total    = sum(p.numel() for p in self.parameters())
        trainable= sum(p.numel() for p in self.parameters() if p.requires_grad)
        frozen   = total - trainable
        return {
            'total_params':     total,
            'trainable_params': trainable,
            'frozen_params':    frozen,
            'trainable_pct':    round(100 * trainable / total, 2),
            'lora_enabled':     self.use_lora,
        }
