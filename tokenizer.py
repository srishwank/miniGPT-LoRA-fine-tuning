"""
Tokenizer + Domain Corpus
==========================
We build a character-level tokenizer — no external library.
Why character-level?
  - Zero dependencies (no tiktoken, no sentencepiece)
  - Vocabulary is small (all unique chars in corpus) — perfect for a demo
  - Fully explainable: "every character is one token ID"
  - Trains fast on CPU with small model

Domain corpus: ML paper abstracts (real content from literature)
Why ML abstracts?
  - Short, dense, domain-specific vocabulary
  - Contains unique tokens the base model sees rarely:
    "backpropagation", "hyperparameter", "stochastic", "latent"
  - We can measure improvement: base model generates generic text,
    fine-tuned model generates ML-style text with these terms
  - Measurable with perplexity on held-out abstracts
"""

import json
import random
from pathlib import Path

BASE = Path(__file__).parent


# ─────────────────────────────────────────────────────────────────────
# CHARACTER-LEVEL TOKENIZER
# ─────────────────────────────────────────────────────────────────────
class CharTokenizer:
    def __init__(self):
        self.stoi: dict[str, int] = {}   # string → int
        self.itos: dict[int, str] = {}   # int → string
        self.vocab_size: int = 0

    def fit(self, text: str) -> 'CharTokenizer':
        chars = sorted(set(text))
        self.stoi = {c: i for i, c in enumerate(chars)}
        self.itos = {i: c for c, i in self.stoi.items()}
        self.vocab_size = len(chars)
        return self

    def encode(self, text: str) -> list[int]:
        return [self.stoi.get(c, 0) for c in text]

    def decode(self, ids: list[int]) -> str:
        return ''.join(self.itos.get(i, '') for i in ids)

    def save(self, path: str):
        with open(path, 'w') as f:
            json.dump({'stoi': self.stoi, 'itos': {str(k): v
                       for k, v in self.itos.items()}}, f)

    @classmethod
    def load(cls, path: str) -> 'CharTokenizer':
        t = cls()
        with open(path) as f:
            d = json.load(f)
        t.stoi = d['stoi']
        t.itos = {int(k): v for k, v in d['itos'].items()}
        t.vocab_size = len(t.stoi)
        return t


# ─────────────────────────────────────────────────────────────────────
# DOMAIN CORPUS — ML research abstracts
# Real content from landmark papers in ML/DL/NLP
# ─────────────────────────────────────────────────────────────────────
ML_CORPUS = """
We propose the Transformer, a model architecture based entirely on attention mechanisms,
dispensing with recurrence and convolutions entirely. Experiments on machine translation
tasks show these models to be superior in quality while being more parallelizable and
requiring significantly less time to train. The model achieves 28.4 BLEU on the WMT 2014
English-to-German translation task, improving over the existing best results by over 2 BLEU.

We introduce BERT, which stands for Bidirectional Encoder Representations from Transformers.
Unlike recent language representation models, BERT is designed to pre-train deep bidirectional
representations from unlabeled text by jointly conditioning on both left and right context.
Pre-trained BERT representations can be fine-tuned with just one additional output layer
to create state-of-the-art models for a wide range of tasks, such as question answering
and language inference, without substantial task-specific architecture modifications.

We present a simple and effective approach for learning low-rank decompositions of large
language model weight matrices. LoRA adapters freeze the pretrained weights and inject
trainable rank decomposition matrices into each layer of the Transformer architecture.
Compared to full fine-tuning, LoRA can reduce the number of trainable parameters by
10,000 times and the GPU memory requirement by 3 times. LoRA performs on-par or better
than fine-tuning in model quality on RoBERTa, DeBERTa, GPT-2, and GPT-3.

Denoising diffusion probabilistic models are a class of latent variable models inspired
by considerations from nonequilibrium thermodynamics. We present high quality image
synthesis results using diffusion probabilistic models, a class of latent variable models.
Our best results are obtained by training on a weighted variational bound designed according
to a novel connection between diffusion probabilistic models and denoising score matching
with Langevin dynamics. The model naturally admits a progressive lossy decompression scheme.

We propose a scalable and effective approach for training large language models using
reinforcement learning from human feedback. A language model is fine-tuned using proximal
policy optimization with a reward signal derived from a separate reward model trained on
human preference data. The resulting models are more helpful, harmless, and honest compared
to the base language model, demonstrating significant alignment with human values and
intentions across a wide range of evaluation benchmarks.

Graph Neural Networks have emerged as a powerful architecture for learning on graph-structured
data. We analyze the expressive power of graph neural networks via a theoretical framework
based on the Weisfeiler-Lehman graph isomorphism test. We show that graph neural networks
are at most as powerful as the WL test in distinguishing graph structures. We identify
graph structures that current graph neural networks fail to distinguish and develop a simple
architecture that is provably the most expressive among message passing graph neural networks.

We present a self-supervised learning approach for visual representations using contrastive
learning. SimCLR learns representations by maximizing agreement between differently augmented
views of the same data example via a contrastive loss in the latent space. A nonlinear
projection head improves the quality of representations learned by the contrastive loss.
Representation learning benefits from stronger data augmentation than supervised learning.
SimCLR achieves 76.5% top-1 accuracy on ImageNet with linear evaluation.

Large language models have shown impressive performance across a variety of natural language
processing tasks using few-shot prompting. We study the performance of GPT-3, a 175 billion
parameter autoregressive language model, on diverse NLP tasks including translation,
question-answering, cloze tasks, and various tasks requiring on-the-fly reasoning. GPT-3
can perform tasks with no gradient updates or fine-tuning, achieving strong performance
on many NLP datasets using in-context learning with only a few examples in the prompt.

We present efficient methods for adapting large pretrained language models to new domains
using parameter-efficient fine-tuning. Adapter modules are inserted between layers of the
pretrained network and only these adapter parameters are updated during training. This
approach achieves near full model fine-tuning performance while training less than 4 percent
of the parameters. The technique enables efficient transfer learning across many natural
language understanding and generation tasks.

Masked autoencoders are scalable self-supervised learners for computer vision. Our approach
masks random patches of the input image and reconstructs the missing pixels using an
asymmetric encoder-decoder architecture. We find that masking a high proportion of the
input image yields a nontrivial and meaningful self-supervisory task. The encoder operates
only on the visible subset of patches, dramatically reducing computational cost. A lightweight
decoder reconstructs the original image from the latent representation and mask tokens.

We study neural scaling laws for language model performance on the cross-entropy loss.
The loss scales as a power-law with model size, dataset size, and the amount of compute
used for training, with some trends spanning more than seven orders of magnitude. Other
architectural details such as network width or depth have minimal effects within a wide range.
Simple equations govern the dependence of overfitting on model and dataset size. These
relationships allow us to determine the optimal allocation of a fixed compute budget.

We propose knowledge distillation for model compression where a small student model is
trained to reproduce the behavior of a larger teacher model. The student learns from soft
probability distributions produced by the teacher, which contain much more information
than hard class labels. Temperature scaling in the softmax allows the teacher to reveal
its dark knowledge about inter-class similarities. This technique transfers knowledge
effectively across architecture families and enables deployment of efficient models.

Batch normalization accelerates deep network training by reducing internal covariate shift.
The method normalizes layer inputs as part of the model architecture using mini-batch
statistics, allowing higher learning rates and reducing dependence on careful initialization.
Batch normalization acts as a regularizer, in some cases eliminating the need for dropout.
Applied to a state-of-the-art image classification model, batch normalization achieves
the same accuracy with 14 times fewer training steps and surpasses the original model.

We introduce dropout, a technique for addressing overfitting in neural networks. Key units
are randomly dropped out during training with a given probability, preventing co-adaptation
of feature detectors. At test time, all units are present but scaled by the dropout probability.
This creates an efficient approximation of averaging exponentially many different neural
network architectures. Dropout significantly reduces overfitting and gives major improvements
over other regularization methods on vision, speech, text, and computational biology problems.

The Adam optimizer computes adaptive learning rates for each parameter from estimates of
first and second moments of the gradients. The algorithm is computationally efficient,
has little memory requirements, and is invariant to diagonal rescaling of gradients.
It is appropriate for problems with noisy or sparse gradients. Hyperparameters have
intuitive interpretations and require little tuning. Adam works well in practice and
compares favorably to other stochastic optimization methods on machine learning problems.

Residual networks use skip connections that bypass one or more layers to enable training
of very deep neural networks. We present a residual learning framework to ease the training
of deep networks. Instead of hoping each stacked layer directly fits a desired underlying
mapping, we let these layers fit a residual mapping. We show that extremely deep residual
networks are easy to optimize and gain accuracy from greatly increased depth. On ImageNet,
residual networks achieve 3.57 percent error using an ensemble of models.

We propose variational autoencoders for learning deep latent variable models. The encoder
maps inputs to a distribution over latent variables, and the decoder maps latent samples
to the input space. Training optimizes the evidence lower bound via the reparameterization
trick, enabling backpropagation through stochastic sampling operations. The learned latent
space supports both generation of novel examples and structured interpolation between
existing examples, revealing meaningful semantic structure in the data distribution.

Generative adversarial networks consist of a generator and discriminator trained in
competition. The generator creates synthetic data samples and the discriminator distinguishes
real samples from generated ones. Training proceeds by simultaneously optimizing the
minimax adversarial objective. The generator learns to produce realistic samples without
an explicit density model, while the discriminator learns an adaptive loss function.
GANs produce high quality samples in image synthesis and data augmentation applications.

We present XGBoost, a scalable tree boosting system. It is used widely by data scientists
to achieve state-of-the-art results on many machine learning challenges. We propose a novel
sparsity-aware algorithm for sparse data and weighted quantile sketch for approximate tree
learning. We provide insights on cache access patterns, data compression and sharding to
build a scalable tree boosting system. By combining these insights, we build XGBoost which
scales beyond billions of examples using far fewer resources than existing systems.

We introduce the concept of neural architecture search where the network architecture
itself is treated as a hyperparameter to be optimized. A controller recurrent network
generates architecture descriptions and is trained with reinforcement learning to maximize
the expected validation accuracy of the proposed architecture. This process discovers
architectures competitive with hand-designed models on image classification and language
modeling benchmarks, demonstrating that architecture design can be automated effectively.
""".strip()

GENERIC_CORPUS = """
The weather today is sunny and warm. I went to the store to buy some groceries.
The cat sat on the mat and looked out the window. She decided to take a walk in the park.
He opened the door and walked inside the building. They sat down at the table together.
The children played in the garden all afternoon long. We had dinner at the restaurant.
She read a book before going to sleep at night. The car drove down the road slowly.
He picked up the phone and called his friend. They watched a movie on the television.
The train arrived at the station on time today. She cooked a delicious meal for everyone.
He fixed the bicycle in the garage yesterday. The students studied for their examination.
She wrote a letter to her grandmother last week. They went swimming at the beach together.
The dog barked at the stranger near the gate. He painted the walls of the room white.
She planted flowers in the garden this spring. They built a sandcastle near the ocean.
The teacher explained the lesson to the class. He drove his car to work every morning.
She baked cookies for the birthday celebration. They hiked up the mountain on the weekend.
The library has many interesting books to read. He played guitar in the band last night.
""".strip()


def build_corpus() -> tuple[str, str]:
    """Returns (ml_corpus, generic_corpus)"""
    return ML_CORPUS, GENERIC_CORPUS


def get_corpus_stats(text: str) -> dict:
    words = text.split()
    chars = len(text)
    unique_words = len(set(words))
    return {
        'characters':   chars,
        'words':        len(words),
        'unique_words': unique_words,
        'vocab_richness': round(unique_words / len(words), 3),
    }
