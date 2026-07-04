# Interview Prep — MiniGPT + LoRA Fine-tuning from Scratch

## Objective
Built a decoder-only transformer (GPT-2 style architecture) entirely in PyTorch, then implemented LoRA (Low-Rank Adaptation) adapters from scratch to fine-tune it on a domain-specific corpus (ML research abstracts), without using HuggingFace's `transformers` model weights or the `peft` library. The goal was to deeply understand both how transformers work internally and how parameter-efficient fine-tuning actually achieves its parameter reduction — not just call an API that does it for me.

## Pipeline / Architecture
```
Domain corpus (ML abstracts) + Generic corpus
        │
        ▼
CharTokenizer (built from scratch — vocab = unique chars in corpus)
        │
        ▼
MiniGPT (4-layer decoder transformer)
  Token Embedding + Positional Embedding
  → TransformerBlock × n_layer
        CausalSelfAttention (masked multi-head attention)
        MLP (GELU feedforward, 4x expansion)
  → LayerNorm → LM Head (weight-tied to embedding)

Phase 1: Pretrain base model on generic text (AdamW, cross-entropy loss)
Phase 2a: Full fine-tune on ML corpus (baseline — all params trainable)
Phase 2b: LoRA fine-tune on ML corpus
  Freeze all base weights
  Inject LoRALinear into c_attn and fc1 layers
  Only train A (d×r) and B (r×k) matrices, r=4
        │
        ▼
Evaluation: perplexity comparison (base vs full FT vs LoRA)
Generation: top-k sampling, compare outputs qualitatively
```

## Difficulties Faced & How I Solved Them

**1. Understanding why LoRA needs B initialized to zero**
*Problem:* My first LoRA implementation initialized both A and B with standard Kaiming initialization. When I started fine-tuning, the loss spiked immediately instead of starting from the pretrained model's baseline performance — the LoRA adapter was injecting random noise into a perfectly good pretrained model from step zero.
*Solution:* Realized the LoRA paper specifically initializes B to all zeros. Since the adapter output is `B(A(x))`, if B=0, the entire adapter contributes zero regardless of what A computes. This means `delta_W = BA = 0` exactly at initialization, so fine-tuning starts from the exact pretrained model and only diverges as gradients update B (and through B's gradient, eventually A's updates also matter). Fixed by explicitly using `nn.init.zeros_()` on B's weights.

**2. Causal masking implementation bugs**
*Problem:* My first attention implementation produced models that "cheated" — the loss was suspiciously low during training but generation produced garbage, because the model was attending to future tokens it shouldn't see (information leakage from the target sequence).
*Solution:* The issue was an off-by-one error in how I sliced the causal mask buffer for sequences shorter than `block_size`. Fixed by carefully slicing `self.mask[:, :, :T, :T]` instead of using the full mask, ensuring the mask always matches the actual sequence length T being processed, and verified by checking that `masked_fill` correctly set future positions to `-inf` before the softmax.

**3. Mapping state dict keys between base model and LoRA model**
*Problem:* The base model has `c_attn.weight` directly, but the LoRA model wraps that same layer inside `c_attn.base.weight` (because `LoRALinear` contains the base linear layer as a sub-module). When I tried to load my pretrained base model's weights into the LoRA model structure using `load_state_dict()`, most of the keys failed to match and were silently skipped.
*Solution:* Wrote an explicit key-remapping step before loading: detect keys like `c_attn.weight` in the base checkpoint and rewrite them to `c_attn.base.weight` to match the LoRA model's parameter naming, then call `load_state_dict(remapped_dict, strict=False)`. The `strict=False` flag was necessary because the LoRA model also has `lora_A` and `lora_B` parameters that simply don't exist in the base checkpoint — those should be left at their random/zero initialization rather than causing a load failure.

**4. Training instability with a tiny model on a tiny dataset**
*Problem:* With only ~85 paper abstracts as training data and a fairly small transformer, the model would sometimes show wildly oscillating loss between epochs rather than smooth convergence.
*Solution:* Added gradient clipping (`torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)`) which is standard for transformer training but I'd initially omitted it. Also separated weight decay so it only applies to 2D parameters (actual weight matrices) and not to biases or LayerNorm parameters, which shouldn't be regularized the same way — this is what AdamW's parameter groups are for, and skipping this distinction was hurting convergence.

**5. CPU training speed**
*Problem:* No GPU available in my environment, and a naive full-size GPT-2 architecture would take far too long to train on CPU within my project timeline.
*Solution:* Deliberately scaled down the architecture (4 layers, 128 embedding dimension, instead of GPT-2's 12 layers and 768 dimensions) and used a character-level tokenizer instead of a subword tokenizer like BPE, which keeps the vocabulary small (under 100 tokens) and avoids needing to train or load a separate tokenizer model. This made the whole experiment runnable in minutes on CPU while still demonstrating every core concept correctly.

## Improvements Made During Development
- Started with a single shared model for base and LoRA experiments — switched to separate model instances after realizing I needed to preserve the original pretrained weights unchanged for fair comparison
- Initially computed perplexity incorrectly (forgot to exponentiate the average loss) — fixed and validated against known formula `perplexity = exp(cross_entropy_loss)`
- Added explicit parameter counting (`param_stats()`) after wanting concrete numbers to quote, not just a vague "fewer parameters" claim
- Tried LoRA rank values of 2, 4, and 8 — settled on r=4 as the best balance between parameter reduction and not underfitting the adapter's expressiveness

## What I'd Do With More Time
- Swap the character-level tokenizer for a proper BPE tokenizer (like GPT-2's) to handle a larger, more realistic vocabulary
- Apply LoRA to all linear layers (currently only `c_attn` and `fc1`) and ablate which layers benefit most from adaptation
- Train on a much larger domain corpus (full arXiv abstracts dataset) rather than 85 hand-curated abstracts
- Add QLoRA-style quantization (4-bit base weights) to demonstrate understanding of combining LoRA with quantization for even larger models on limited hardware

## Likely Follow-up Questions

**Q: Walk me through the LoRA math.**
A: Standard fine-tuning updates the full weight matrix W (d×k dimensions). LoRA instead freezes W and adds a low-rank decomposition: `W' = W + (alpha/r) × B × A`, where A is (r×k) and B is (d×r), with r much smaller than d or k. Only A and B are trained. With r=4 and d=k=128, that's 4×(128+128)=1024 trainable parameters instead of 128×128=16384 — a 94% reduction.

**Q: Why does low-rank work at all — isn't that throwing away expressiveness?**
A: The hypothesis from the original LoRA paper (Hu et al. 2021) is that weight updates during fine-tuning have low "intrinsic rank" — the model doesn't need to move far from its pretrained weights to adapt to a new domain, it just needs a small, structured nudge. The full-rank update space is mostly unused during fine-tuning.

**Q: Why is B initialized to zero but not A?**
A: If both were initialized randomly, the adapter would inject random noise into a working pretrained model at step zero, destabilizing training. Setting B=0 makes the product BA=0 exactly, so the adapter contributes nothing until gradients start updating B (and then A's gradients become meaningful too since they flow back through B).

**Q: What's the difference between LoRA and prefix tuning?**
A: Prefix tuning prepends learnable virtual tokens to the input sequence, increasing the effective context length the model processes. LoRA instead modifies weight matrices directly with no change to sequence length or inference-time overhead from extra tokens — at inference, the LoRA adapter can even be merged back into W with no extra computation cost.

**Q: Why pre-norm instead of post-norm LayerNorm placement?**
A: Post-norm (the original Transformer paper's choice) applies LayerNorm after the residual addition, which can cause gradient issues in very deep networks because gradients have to flow through the LayerNorm before reaching earlier layers. Pre-norm applies LayerNorm before each sublayer, keeping a cleaner residual gradient path — this is why GPT-3, LLaMA, and most modern large language models use pre-norm.

**Q: How did you validate that LoRA actually learned the domain?**
A: I measured perplexity (exp of cross-entropy loss) on a held-out validation split of ML abstracts before and after LoRA fine-tuning — base model perplexity was meaningfully higher since it had never seen ML-specific vocabulary, while the LoRA fine-tuned model's perplexity dropped, showing it assigns higher probability to the actual domain text. I also qualitatively compared generated text from both models given the same prompt.

**Q: Why use weight tying between the embedding and LM head?**
A: It reduces total parameters and acts as a regularizer — forcing the model to use a consistent representation space for both encoding input tokens and predicting output tokens. This is standard practice in GPT-2 and reduces the parameter count by an entire embedding matrix's worth.
