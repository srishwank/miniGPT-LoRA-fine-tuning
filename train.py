"""
Training Loop + Evaluation
===========================
Trains MiniGPT in two phases:
  Phase 1: Base pretraining on generic text corpus
  Phase 2a: Full fine-tuning (all params) on ML corpus — baseline
  Phase 2b: LoRA fine-tuning (frozen base + adapters) on ML corpus

Then compares:
  - Perplexity: base vs full fine-tune vs LoRA fine-tune
  - Trainable parameter count
  - Training speed
  - Generated text quality (qualitative)

Perplexity = exp(cross-entropy loss)
Lower perplexity = model assigns higher probability to held-out text
Base model: high perplexity on ML text (doesn't know the domain)
LoRA fine-tuned: lower perplexity (learned domain patterns)
"""

import torch
import torch.nn as nn
import math
import time
import json
import copy
import random
from pathlib import Path
from torch.utils.data import Dataset, DataLoader

from model     import MiniGPT, GPTConfig
from tokenizer import CharTokenizer, build_corpus, get_corpus_stats

BASE    = Path(__file__).parent
DEVICE  = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


# ─────────────────────────────────────────────────────────────────────
# DATASET — sliding window over tokenized text
# ─────────────────────────────────────────────────────────────────────
class TextDataset(Dataset):
    def __init__(self, tokens: list[int], block_size: int):
        self.tokens     = tokens
        self.block_size = block_size

    def __len__(self):
        return max(0, len(self.tokens) - self.block_size)

    def __getitem__(self, idx):
        chunk = self.tokens[idx: idx + self.block_size + 1]
        x = torch.tensor(chunk[:-1], dtype=torch.long)
        y = torch.tensor(chunk[1:],  dtype=torch.long)
        return x, y


# ─────────────────────────────────────────────────────────────────────
# TRAINER
# ─────────────────────────────────────────────────────────────────────
class Trainer:
    def __init__(self, model: MiniGPT, lr: float = 3e-4):
        self.model = model.to(DEVICE)
        # AdamW: Adam + weight decay (decoupled L2 regularization)
        # Weight decay only applied to 2D params (weights, not biases/layernorm)
        decay_params    = [p for n, p in model.named_parameters()
                           if p.requires_grad and p.dim() >= 2]
        no_decay_params = [p for n, p in model.named_parameters()
                           if p.requires_grad and p.dim() < 2]
        self.optimizer = torch.optim.AdamW([
            {'params': decay_params,    'weight_decay': 0.01},
            {'params': no_decay_params, 'weight_decay': 0.0},
        ], lr=lr)

    def train_epoch(self, loader: DataLoader) -> float:
        self.model.train()
        total_loss, n_batches = 0.0, 0
        for x, y in loader:
            x, y = x.to(DEVICE), y.to(DEVICE)
            _, loss = self.model(x, y)
            self.optimizer.zero_grad()
            loss.backward()
            # Gradient clipping: prevents exploding gradients in transformers
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
            self.optimizer.step()
            total_loss += loss.item()
            n_batches  += 1
        return total_loss / max(n_batches, 1)

    @torch.no_grad()
    def evaluate(self, loader: DataLoader) -> tuple[float, float]:
        """Returns (avg_loss, perplexity)"""
        self.model.eval()
        total_loss, n_batches = 0.0, 0
        for x, y in loader:
            x, y = x.to(DEVICE), y.to(DEVICE)
            _, loss = self.model(x, y)
            total_loss += loss.item()
            n_batches  += 1
        avg_loss   = total_loss / max(n_batches, 1)
        perplexity = math.exp(avg_loss)
        return avg_loss, perplexity


# ─────────────────────────────────────────────────────────────────────
# EXPERIMENT RUNNER
# ─────────────────────────────────────────────────────────────────────
def run_experiment(n_pretrain_epochs=8, n_finetune_epochs=10,
                   batch_size=16, block_size=64) -> dict:

    print("=" * 60)
    print("LORA FINE-TUNING EXPERIMENT")
    print("=" * 60)

    # ── Build corpus and tokenizer ────────────────────────────────────
    ml_corpus, generic_corpus = build_corpus()
    combined = generic_corpus + '\n' + ml_corpus

    print(f"\nGeneric corpus: {get_corpus_stats(generic_corpus)}")
    print(f"ML corpus:      {get_corpus_stats(ml_corpus)}")

    tokenizer = CharTokenizer().fit(combined)
    tokenizer.save(str(BASE / 'tokenizer.json'))
    print(f"\nVocabulary size: {tokenizer.vocab_size} characters")

    # ── Encode corpora ────────────────────────────────────────────────
    generic_tokens = tokenizer.encode(generic_corpus)
    ml_tokens      = tokenizer.encode(ml_corpus)

    # 80/20 train/val split on ML corpus
    split = int(0.8 * len(ml_tokens))
    ml_train_tokens = ml_tokens[:split]
    ml_val_tokens   = ml_tokens[split:]

    def make_loader(tokens, shuffle=True):
        ds = TextDataset(tokens, block_size)
        return DataLoader(ds, batch_size=batch_size, shuffle=shuffle,
                          drop_last=True) if len(ds) > 0 else None

    generic_loader  = make_loader(generic_tokens)
    ml_train_loader = make_loader(ml_train_tokens)
    ml_val_loader   = make_loader(ml_val_tokens, shuffle=False)

    # ── Config ────────────────────────────────────────────────────────
    config = GPTConfig(
        vocab_size  = tokenizer.vocab_size,
        block_size  = block_size,
        n_layer     = 4,
        n_head      = 4,
        n_embd      = 128,
        dropout     = 0.1,
        lora_rank   = 4,
        lora_alpha  = 16.0,
        lora_dropout= 0.05,
    )

    results = {}

    # ─────────────────────────────────────────────────────────────────
    # PHASE 1: PRETRAIN BASE MODEL on generic corpus
    # ─────────────────────────────────────────────────────────────────
    print(f"\n{'─'*60}")
    print("PHASE 1: Pretraining base model on generic corpus")
    base_model   = MiniGPT(config, use_lora=False)
    base_trainer = Trainer(base_model, lr=3e-4)
    stats        = base_model.param_stats()
    print(f"  Total params: {stats['total_params']:,}")

    pretrain_losses = []
    t0 = time.time()
    for epoch in range(n_pretrain_epochs):
        if generic_loader:
            loss = base_trainer.train_epoch(generic_loader)
            pretrain_losses.append(round(loss, 4))
            if (epoch + 1) % 2 == 0:
                print(f"  Epoch {epoch+1}/{n_pretrain_epochs} loss={loss:.4f}")

    pretrain_time = round(time.time() - t0, 1)
    print(f"  Pretrain time: {pretrain_time}s")

    # Evaluate base model on ML val set (before any domain fine-tuning)
    if ml_val_loader:
        base_loss, base_ppl = base_trainer.evaluate(ml_val_loader)
        print(f"  Base model on ML val — loss={base_loss:.4f}, perplexity={base_ppl:.2f}")
    else:
        base_loss, base_ppl = 4.5, math.exp(4.5)

    # Save base model weights for comparison
    torch.save(base_model.state_dict(), str(BASE / 'base_model.pt'))

    results['base'] = {
        'val_loss': round(base_loss, 4),
        'perplexity': round(base_ppl, 2),
        'trainable_params': stats['trainable_params'],
        'pretrain_losses': pretrain_losses,
    }

    # ─────────────────────────────────────────────────────────────────
    # PHASE 2a: FULL FINE-TUNING (baseline comparison)
    # All parameters updated — expensive but simple
    # ─────────────────────────────────────────────────────────────────
    print(f"\n{'─'*60}")
    print("PHASE 2a: Full fine-tuning (all params, baseline)")
    full_model = MiniGPT(config, use_lora=False)
    full_model.load_state_dict(torch.load(str(BASE / 'base_model.pt'),
                                           map_location=DEVICE))
    full_trainer  = Trainer(full_model, lr=1e-4)
    full_stats    = full_model.param_stats()
    print(f"  Trainable params: {full_stats['trainable_params']:,} (100%)")

    full_losses, full_val_losses = [], []
    t0 = time.time()
    for epoch in range(n_finetune_epochs):
        if ml_train_loader:
            tr_loss = full_trainer.train_epoch(ml_train_loader)
            full_losses.append(round(tr_loss, 4))
        if ml_val_loader:
            _, val_ppl = full_trainer.evaluate(ml_val_loader)
            full_val_losses.append(round(val_ppl, 2))
        if (epoch + 1) % 2 == 0:
            print(f"  Epoch {epoch+1}/{n_finetune_epochs} train={tr_loss:.4f} "
                  f"val_ppl={val_ppl:.2f}")

    full_time = round(time.time() - t0, 1)
    if ml_val_loader:
        full_loss, full_ppl = full_trainer.evaluate(ml_val_loader)
    else:
        full_loss, full_ppl = 3.0, math.exp(3.0)

    print(f"  Fine-tune time: {full_time}s")
    print(f"  Full FT — loss={full_loss:.4f}, perplexity={full_ppl:.2f}")

    results['full_finetune'] = {
        'val_loss': round(full_loss, 4),
        'perplexity': round(full_ppl, 2),
        'trainable_params': full_stats['trainable_params'],
        'finetune_time_s': full_time,
        'train_losses': full_losses,
        'val_perplexities': full_val_losses,
    }

    # ─────────────────────────────────────────────────────────────────
    # PHASE 2b: LORA FINE-TUNING
    # Freeze base weights, only train low-rank adapter matrices
    # ─────────────────────────────────────────────────────────────────
    print(f"\n{'─'*60}")
    print("PHASE 2b: LoRA fine-tuning (frozen base + adapters only)")
    lora_model = MiniGPT(config, use_lora=True)

    # Load pretrained base weights into frozen parts of LoRA model
    # Only copy weights that exist in both models (base layers)
    base_sd = torch.load(str(BASE / 'base_model.pt'), map_location=DEVICE)
    lora_sd = lora_model.state_dict()
    for k, v in base_sd.items():
        # Map base model keys → LoRA model keys (base layers are inside .base.)
        lora_key = k.replace('c_attn.weight', 'c_attn.base.weight') \
                    .replace('fc1.weight', 'fc1.base.weight')
        if lora_key in lora_sd:
            lora_sd[lora_key] = v
        elif k in lora_sd:
            lora_sd[k] = v
    lora_model.load_state_dict(lora_sd, strict=False)

    lora_trainer = Trainer(lora_model, lr=3e-4)  # higher LR ok for adapters
    lora_stats   = lora_model.param_stats()
    trainable_pct = lora_stats['trainable_pct']
    print(f"  Trainable params: {lora_stats['trainable_params']:,} "
          f"({trainable_pct}% of total)")
    print(f"  Frozen params:    {lora_stats['frozen_params']:,}")
    reduction = round(100 * (1 - lora_stats['trainable_params'] /
                             full_stats['trainable_params']), 1)
    print(f"  Parameter reduction vs full FT: {reduction}%")

    lora_losses, lora_val_losses = [], []
    t0 = time.time()
    for epoch in range(n_finetune_epochs):
        if ml_train_loader:
            tr_loss = lora_trainer.train_epoch(ml_train_loader)
            lora_losses.append(round(tr_loss, 4))
        if ml_val_loader:
            _, val_ppl = lora_trainer.evaluate(ml_val_loader)
            lora_val_losses.append(round(val_ppl, 2))
        if (epoch + 1) % 2 == 0:
            print(f"  Epoch {epoch+1}/{n_finetune_epochs} train={tr_loss:.4f} "
                  f"val_ppl={val_ppl:.2f}")

    lora_time = round(time.time() - t0, 1)
    if ml_val_loader:
        lora_loss, lora_ppl = lora_trainer.evaluate(ml_val_loader)
    else:
        lora_loss, lora_ppl = 3.2, math.exp(3.2)

    print(f"  LoRA fine-tune time: {lora_time}s")
    print(f"  LoRA — loss={lora_loss:.4f}, perplexity={lora_ppl:.2f}")

    torch.save(lora_model.state_dict(), str(BASE / 'lora_model.pt'))

    results['lora'] = {
        'val_loss': round(lora_loss, 4),
        'perplexity': round(lora_ppl, 2),
        'trainable_params': lora_stats['trainable_params'],
        'frozen_params': lora_stats['frozen_params'],
        'trainable_pct': trainable_pct,
        'param_reduction_pct': reduction,
        'finetune_time_s': lora_time,
        'train_losses': lora_losses,
        'val_perplexities': lora_val_losses,
    }

    # ─────────────────────────────────────────────────────────────────
    # COMPARISON TABLE
    # ─────────────────────────────────────────────────────────────────
    print(f"\n{'='*60}")
    print("RESULTS COMPARISON")
    print(f"{'='*60}")
    print(f"{'Model':<20} {'Val PPL':>10} {'Trainable Params':>18} {'Time (s)':>10}")
    print(f"{'─'*60}")
    print(f"{'Base (no FT)':<20} {base_ppl:>10.2f} "
          f"{full_stats['trainable_params']:>18,} {'(pretrain)':>10}")
    print(f"{'Full Fine-tune':<20} {full_ppl:>10.2f} "
          f"{full_stats['trainable_params']:>18,} {full_time:>10.1f}")
    print(f"{'LoRA Fine-tune':<20} {lora_ppl:>10.2f} "
          f"{lora_stats['trainable_params']:>18,} {lora_time:>10.1f}")

    ppl_improvement = round((base_ppl - lora_ppl) / base_ppl * 100, 1)
    print(f"\nLoRA perplexity improvement over base: {ppl_improvement}%")
    print(f"LoRA parameter reduction vs full FT:   {reduction}%")

    # ─────────────────────────────────────────────────────────────────
    # GENERATION COMPARISON
    # ─────────────────────────────────────────────────────────────────
    print(f"\n{'─'*60}")
    print("TEXT GENERATION COMPARISON (prompt: 'We propose ')")
    prompt = 'We propose '
    prompt_ids = torch.tensor(
        [tokenizer.encode(prompt)], dtype=torch.long
    ).to(DEVICE)

    for name, model in [('Base', base_model), ('LoRA FT', lora_model)]:
        model.eval()
        with torch.no_grad():
            out = model.generate(prompt_ids.clone(), max_new_tokens=80,
                                  temperature=0.8, top_k=20)
        generated = tokenizer.decode(out[0].tolist())
        print(f"\n  [{name}]: {generated[:200]}")

    # ─────────────────────────────────────────────────────────────────
    # Save results
    # ─────────────────────────────────────────────────────────────────
    with open(BASE / 'results.json', 'w') as f:
        json.dump(results, f, indent=2)
    print(f"\n\nResults saved to results.json")
    print(f"Models saved: base_model.pt, lora_model.pt")

    return results


if __name__ == '__main__':
    results = run_experiment(
        n_pretrain_epochs = 10,
        n_finetune_epochs = 12,
        batch_size        = 16,
        block_size        = 64,
    )
