"""
LoRA Fine-tuned LLM — Flask REST API
======================================
Endpoints:
  POST /generate          generate text from base or lora model
  GET  /compare           side-by-side generation from both models
  GET  /models/stats      parameter counts, trainable%, reduction
  GET  /results           training experiment results (perplexity comparison)
  GET  /tokenizer/info    vocabulary info
  GET  /health
"""

from flask import Flask, jsonify, request, abort
import torch
import json
from pathlib import Path
from model     import MiniGPT, GPTConfig
from tokenizer import CharTokenizer, build_corpus, get_corpus_stats

app  = Flask(__name__)
BASE = Path(__file__).parent
DEV  = torch.device('cpu')

# ── Load tokenizer ────────────────────────────────────────────────────
tok_path = BASE / 'tokenizer.json'
if not tok_path.exists():
    print("[boot] Tokenizer not found — building from corpus...")
    ml_corpus, generic_corpus = build_corpus()
    tokenizer = CharTokenizer().fit(generic_corpus + '\n' + ml_corpus)
    tokenizer.save(str(tok_path))
else:
    tokenizer = CharTokenizer.load(str(tok_path))

print(f"[boot] Vocabulary: {tokenizer.vocab_size} characters")

# ── Build config ──────────────────────────────────────────────────────
config = GPTConfig(
    vocab_size   = tokenizer.vocab_size,
    block_size   = 64,
    n_layer      = 3,
    n_head       = 4,
    n_embd       = 64,
    lora_rank    = 4,
    lora_alpha   = 16.0,
    lora_dropout = 0.05,
)

# ── Load models ───────────────────────────────────────────────────────
base_model = MiniGPT(config, use_lora=False).to(DEV)
lora_model = MiniGPT(config, use_lora=True).to(DEV)

base_path = BASE / 'base_model.pt'
lora_path = BASE / 'lora_model.pt'

if base_path.exists():
    base_model.load_state_dict(
        torch.load(str(base_path), map_location=DEV), strict=False
    )
    print("[boot] Base model loaded from checkpoint")
else:
    print("[boot] No checkpoint found — base model is randomly initialized")
    print("       Run: python train.py  to train the models first")

if lora_path.exists():
    lora_model.load_state_dict(
        torch.load(str(lora_path), map_location=DEV), strict=False
    )
    print("[boot] LoRA model loaded from checkpoint")

base_model.eval()
lora_model.eval()

results_path = BASE / 'results.json'
results_data = json.loads(results_path.read_text()) if results_path.exists() else {}

print("[boot] API ready.\n")


# ── Helper ────────────────────────────────────────────────────────────
def generate_text(model, prompt: str, max_tokens: int = 100,
                  temperature: float = 0.8, top_k: int = 30) -> str:
    ids = tokenizer.encode(prompt)
    if not ids:
        return prompt
    idx = torch.tensor([ids], dtype=torch.long).to(DEV)
    with torch.no_grad():
        out = model.generate(idx, max_new_tokens=max_tokens,
                             temperature=temperature, top_k=top_k)
    return tokenizer.decode(out[0].tolist())


# ── Routes ────────────────────────────────────────────────────────────
@app.get('/health')
def health():
    bs = base_model.param_stats()
    ls = lora_model.param_stats()
    return jsonify({
        'status':           'ok',
        'vocab_size':       tokenizer.vocab_size,
        'base_model_ready': base_path.exists(),
        'lora_model_ready': lora_path.exists(),
        'base_params':      bs['total_params'],
        'lora_trainable':   ls['trainable_params'],
    })


@app.post('/generate')
def generate():
    """
    POST /generate
    {
      "prompt": "We propose a novel",
      "model": "lora",          // "base" or "lora"
      "max_tokens": 100,
      "temperature": 0.8,
      "top_k": 30
    }
    """
    body        = request.get_json(force=True) or {}
    prompt      = body.get('prompt', 'We propose ').strip()
    model_name  = body.get('model', 'lora')
    max_tokens  = min(200, int(body.get('max_tokens', 100)))
    temperature = float(body.get('temperature', 0.8))
    top_k       = int(body.get('top_k', 30))

    if not prompt:
        abort(400, "prompt required")
    if model_name not in ('base', 'lora'):
        abort(400, "model must be 'base' or 'lora'")

    model  = base_model if model_name == 'base' else lora_model
    output = generate_text(model, prompt, max_tokens, temperature, top_k)

    return jsonify({
        'model':       model_name,
        'prompt':      prompt,
        'generated':   output,
        'new_tokens':  len(tokenizer.encode(output)) - len(tokenizer.encode(prompt)),
        'temperature': temperature,
        'top_k':       top_k,
    })


@app.get('/compare')
def compare():
    """
    Side-by-side generation from base and LoRA model.
    ?prompt=We+propose&max_tokens=80&temperature=0.8
    """
    prompt      = request.args.get('prompt', 'We propose a novel approach')
    max_tokens  = min(150, int(request.args.get('max_tokens', 80)))
    temperature = float(request.args.get('temperature', 0.8))

    base_out = generate_text(base_model, prompt, max_tokens, temperature)
    lora_out = generate_text(lora_model, prompt, max_tokens, temperature)

    return jsonify({
        'prompt':         prompt,
        'base_output':    base_out,
        'lora_output':    lora_out,
        'interpretation': (
            'LoRA fine-tuned model should produce more ML-domain specific '
            'vocabulary (backpropagation, gradient, latent, softmax etc.) '
            'compared to the generic base model.'
        )
    })


@app.get('/models/stats')
def model_stats():
    bs = base_model.param_stats()
    ls = lora_model.param_stats()
    reduction = round(100 * (1 - ls['trainable_params'] / bs['total_params']), 1)
    return jsonify({
        'architecture': {
            'n_layer':    config.n_layer,
            'n_head':     config.n_head,
            'n_embd':     config.n_embd,
            'block_size': config.block_size,
            'vocab_size': config.vocab_size,
        },
        'lora_config': {
            'rank':    config.lora_rank,
            'alpha':   config.lora_alpha,
            'scaling': config.lora_alpha / config.lora_rank,
        },
        'base_model':  bs,
        'lora_model':  ls,
        'param_reduction_vs_full_ft': f"{reduction}%",
        'explanation': (
            f"LoRA freezes {ls['frozen_params']:,} base parameters and only trains "
            f"{ls['trainable_params']:,} adapter parameters (A and B matrices, "
            f"rank={config.lora_rank}). This is {reduction}% fewer trainable "
            f"parameters than full fine-tuning."
        )
    })


@app.get('/results')
def get_results():
    if not results_data:
        return jsonify({'message': 'No results yet. Run python train.py first.'}), 404
    return jsonify({
        'experiment': results_data,
        'summary': {
            'base_perplexity':       results_data.get('base', {}).get('perplexity'),
            'lora_perplexity':       results_data.get('lora', {}).get('perplexity'),
            'full_ft_perplexity':    results_data.get('full_finetune', {}).get('perplexity'),
            'lora_trainable_params': results_data.get('lora', {}).get('trainable_params'),
            'param_reduction':       results_data.get('lora', {}).get('param_reduction_pct'),
        }
    })


@app.get('/tokenizer/info')
def tokenizer_info():
    ml_corpus, _ = build_corpus()
    ml_stats     = get_corpus_stats(ml_corpus)
    return jsonify({
        'type':       'character-level',
        'vocab_size': tokenizer.vocab_size,
        'vocab':      list(tokenizer.stoi.keys()),
        'why_char_level': (
            'Character-level tokenizer built from scratch — '
            'zero external dependencies. Every unique character '
            'in the corpus becomes one token ID. Vocabulary is '
            f'{tokenizer.vocab_size} characters.'
        ),
        'corpus_stats': ml_stats,
    })


@app.errorhandler(400)
def bad_req(e):  return jsonify({'error': str(e)}), 400
@app.errorhandler(404)
def not_found(e): return jsonify({'error': str(e)}), 404


if __name__ == '__main__':
    app.run(debug=False, port=5005, threaded=True)
