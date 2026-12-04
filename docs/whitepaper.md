# Beyond the Transformer: Mamba, MoE and Hybrids Head to Head

A light white paper · December 1, 2026 · FinAI Labz · [PDF version](whitepaper.pdf)

> **Update, December 2, 2026.** The GPU-scale results now use PyTorch's default initialisation and three seeds per model. The first single-seed run used an initialisation with which a small Transformer failed a 32-token recall task that it solved with the default (one seed). After retraining, the hybrid is first and the Transformer last in all three seeds. The laptop results below still use the old initialisation and one seed.

## Executive summary

At GPU scale, a hybrid of Mamba, a few attention layers and MoE had 6.3% lower validation loss than a standard Transformer, first in all three seeds. In a smaller single-seed laptop run, MoE-Mamba had 17% lower loss. Mamba needed about 475× less memory to generate at 32K tokens on the laptop model, and 960× less at 65K on the larger one. The bullets below describe the laptop run.

We built six language-model architectures from scratch in plain PyTorch and trained them on identical data and steps, with similar active compute: a Transformer, Mamba-2, an MoE Transformer, MoE with sliding-window attention, MoE-Mamba, and a Jamba-style hybrid.

- **MoE helped both families.** Holding about 3× the weights at the same compute lowered loss for the Transformer (1.330 → 1.242 bits per byte) and for Mamba (1.139 → 1.101).
- **Mamba-style layers won on quality and memory.** The three Mamba-based models took the top three places. Their generation state stays fixed at 8.6 MB however long the context grows.
- **The cost is training speed.** Without fused GPU kernels, Mamba trained 2.6× slower than attention.
- **Hybrids are a promising compromise.** Published work reports that a few attention layers help exact recall; we have not measured that here. IBM, AI21 and NVIDIA ship hybrid designs.

For teams choosing an architecture, the gain is efficiency: cheaper long context and more capacity per FLOP. It is not, on its own, a smarter model.

## The problem: two costs every Transformer pays

The Transformer behind GPT, Claude and Llama solved parallel training and long-range lookup, but it carries two costs that grow with ambition.

**Cost 1: memory grows with context.** To generate each new token, attention re-reads the key and value vectors of every earlier token. Those vectors are kept in a KV cache whose size grows linearly with the context:

```math
\text{KV cache} = 2 \times \text{layers} \times d_{\text{model}} \times \text{tokens} \times \text{bytes per value}
```

In our small 8-layer model that is 16 KB per token per sequence, so 4 GB for a batch of 8 sequences at 32K tokens. Training compute also grows with the square of the sequence length.

**Cost 2: every weight runs for every token.** A dense feed-forward layer uses all its parameters on each token. Adding knowledge means adding parameters, and every parameter added is paid for on every token, in training and in serving.

The architectures below each attack one of these costs, or both.

## The approaches

Mamba attacks the first cost, Mixture of Experts the second, and hybrids combine them.

- **Mamba (state-space models).** Each layer updates a fixed-size state as tokens arrive, so memory stays constant and compute grows linearly with length. The price is compression: the model cannot look back at an exact earlier token.
- **Mixture of Experts.** A router sends each token to 2 of 8 expert networks, so the model holds far more parameters than it runs. Every expert still has to sit in memory.
- **Sliding-window attention.** Attention over only the last few hundred tokens caps the KV cache, at the cost of anything further back.
- **Hybrids.** Mostly Mamba (or linear-attention) layers, a few full-attention layers for exact recall, and MoE throughout. AI21's Jamba (2024) uses 1 attention layer in 8 with MoE every other layer. IBM's Granite 4.0 (2025) pairs about 9 Mamba-2 blocks per attention block, with MoE in its larger models. NVIDIA's Nemotron 3 Nano and Alibaba's Qwen3-Next follow the same pattern.

![Six architecture families placed on the Transformer's two costs: memory per token as context grows (x) and weights used per token (y). MoE-Mamba and hybrids sit in the target corner.](img/approaches-map.png)

Every move away from the bottom-right corner trades something: memory for recall, or compute for parameter storage.

## Method

All six models share one codebase, one training loop and one data stream, so the only variable is the architecture.

| Model | Sequence mixer | Feed-forward | Total / active params |
| --- | --- | --- | --- |
| Transformer | full causal attention, RoPE | dense MLP (4d) | 6.4M / 6.4M |
| Mamba | Mamba-2 (SSD scan) | dense MLP (4d) | 7.7M / 7.7M |
| MoE Transformer | full attention | MoE, top-2 of 8 | 19.0M / 6.4M |
| MoE + sliding window | attention over the last 128 tokens | MoE, top-2 of 8 | 19.0M / 6.4M |
| MoE-Mamba | Mamba-2 | MoE, top-2 of 8 | 20.3M / 7.8M |
| Hybrid (Jamba-style) | Mamba-2, attention in 2 of 8 layers | MoE, top-2 of 8 | 20.0M / 7.4M |

- **Compute matching.** Each MoE layer has 8 experts of hidden size 2d with top-2 routing, so its FLOPs equal one dense 4d MLP while holding 4× its parameters. Mamba layers carry about 20% more parameters than attention layers; we report this rather than hide it.
- **Routing.** Token-choice top-2 with a Switch-style load-balancing loss (weight 0.01) and a capacity factor of 1.25. Experts stayed balanced: the least-used expert in any layer took about 10% of tokens, against an even 12.5%.
- **Data.** TinyStories (GPT-4 version), modelled byte by byte with a 256-symbol vocabulary. Quality is reported in bits per byte on a held-out 5%.
- **Training.** 8 layers, d = 256, context 512, batch 16, 732 steps (6M bytes), AdamW (lr 2e-3, cosine schedule, weight decay 0.1). One seed per model.
- **Verification.** For every model, token-by-token decoding with its cache matches the full parallel forward pass to within 1e-4. *Correction (December 4, 2026): when this paper was first published, that held only for the dense models. The MoE layers dropped tokens that overflowed an expert's buffer in the parallel pass, also at test time, so MoE decoding could differ from it. Test time now keeps every token and all models match. Training is unchanged, but the MoE validation scores below were measured with dropping on and may be slightly off.* A first run with a bad embedding initialisation was discarded and rerun.

## Results: quality

The three Mamba-based models took the top three places, and adding MoE improved both families.

![Validation bits per byte by model: MoE-Mamba 1.101, Hybrid 1.110, Mamba 1.139, MoE + sliding window 1.237, MoE Transformer 1.242, Transformer 1.330.](img/quality.png)

*Source: [`results/*.json`](../results/) · laptop run on Apple M1 Max, 2026-12-01 · one seed per model.*

MoE-Mamba and the hybrid are within 0.01 bits per byte of each other, about run-to-run noise. Sliding-window attention cost nothing against full attention on these short stories.

## Results: memory and speed

Mamba's generation memory never grows, while full attention's grows in step with the context: about 475× apart at 32K tokens.

![Generation cache vs context length, log scale: full attention reaches 4.0 GB at 32K tokens, the hybrid 1.0 GB, sliding window stays at 16 MB, Mamba and MoE-Mamba stay at 8.6 MB.](img/memory.png)

*Source: [`results/decode.json`](../results/decode.json) · measured caches, batch of 8, fp32 · MoE does not change cache size.*

The hybrid keeps 2 attention layers out of 8, so its cache grows at a quarter of the Transformer's rate. Sliding-window attention stops growing at its 128-token window.

Training speed runs the other way. Plain PyTorch attention uses fused kernels; our Mamba scan does not.

| Model | Training speed (tokens/s) | vs Transformer |
| --- | --- | --- |
| Transformer | 37.9K | 1.0× |
| MoE Transformer | 20.2K | 0.53× |
| MoE + sliding window | 20.2K | 0.53× |
| Mamba | 14.5K | 0.38× |
| Hybrid | 12.3K | 0.32× |
| MoE-Mamba | 10.7K | 0.28× |

Production kernels (the official Mamba CUDA scan, grouped-GEMM MoE) should narrow this gap; we did not test them.

## What this means for teams choosing an architecture

Pick the architecture by the cost that hurts you most. A hybrid is a reasonable candidate for production work.

- **Long context or many concurrent users.** The KV cache is usually what limits serving, so SSM or hybrid layers pay off most here. A hybrid with attention in 1 of 4 layers cut cache memory 4× in our test, and production hybrids run 1 attention layer in 8 or 10.
- **More knowledge on a fixed compute budget.** MoE is the proven lever. Budget for the memory to hold every expert, and for routing that has to stay balanced.
- **Exact recall over long inputs** (retrieval, copying, code with long-range references). Keep some full attention. Pure SSMs compress the past and lose detail.
- **Short contexts on a tight training budget.** A plain Transformer with mature fused kernels is still the fastest to train and the easiest to deploy.
- **Sliding-window attention is a cheap middle ground.** It matched full-attention MoE on quality here and capped memory at the window. It helps most when nearby context carries most of the signal.

The gains are in cost and scale, not raw intelligence. Quality at the frontier still comes mainly from data, scale and post-training.

## Limitations

This is a controlled demonstration, not a scaling law; five things limit how far the numbers travel.

1. **Scale.** 6–8M active parameters and 6M bytes is about 30 seconds of a modern GPU's work. Rankings can change by orders of magnitude more compute.
2. **One seed (laptop run).** Gaps under about 0.01 bits per byte (MoE-Mamba vs Hybrid, MoE Transformer vs sliding window) are within likely run-to-run noise.
3. **Byte-level data favours SSMs.** Mamba is known to do well on raw bytes. With a subword tokenizer the Transformer's gap would probably narrow.
4. **No recall test.** Nothing here measures exact retrieval over long context, which is where attention is strongest and pure SSMs are weakest.
5. **Unoptimised kernels.** Speeds compare plain PyTorch implementations. Fused CUDA kernels change the training-speed picture for Mamba and MoE, and laptop decode timings at this size are dominated by overhead, so only the memory figures are reliable.

The GPU-scale run below addresses scale and seeds only in part: it is one dataset, one model size and one learning rate, with three seeds. MoE expert weights use their own initialisation in both runs, so dense and MoE layers are not initialised identically. Mamba-based models also have up to about 20% more active parameters than the attention models.

## Update: results at GPU scale

We reran all six models at about 6× the active parameters (12 layers, d = 512, 38–45M active), with 16× the data (100M bytes) and a 1,024-token training context, on one RTX 4070 Ti SUPER (16 GB).

| Model | Val bits per byte ↓ | Train tokens/s | Cache at 65K tokens (batch 4) | Decode ms/token at 65K |
| --- | --- | --- | --- | --- |
| Hybrid | **0.610 ± 0.001** | 32.8K | 3.0 GB | 27.8 |
| MoE-Mamba | 0.619 ± 0.001 | 27.7K | **12.8 MB** | 6.9 |
| Mamba | 0.627 ± 0.003 | 33.5K | **12.8 MB** | **3.6** |
| MoE Transformer | 0.637 ± 0.006 | 72.9K | 12.0 GB | 102.8 |
| MoE + sliding window | 0.637 ± 0.001 | 66.6K | 48 MB | 7.6 |
| Transformer | 0.651 ± 0.002 | **133.4K** | 12.0 GB | 101.6 |

*Source: [`results_gpu_init/`](../results_gpu_init/) · mean ± standard deviation over three seeds, default initialisation. Speed and memory come from the first run.*

- **The hybrid came first in all three seeds**, ahead of MoE-Mamba by 0.008–0.010, about ten times either model's seed-to-seed spread. The Transformer came last in all three.
- **The order hybrid, MoE-Mamba, Mamba held in every seed.** MoE Transformer and sliding window are tied.
- **Gaps were smaller in this run.** The best model beat the Transformer by 6%, against 17% on the laptop. Model size, data and context all changed, so we cannot say which caused it.
- **MoE models scored lower loss in both families in every seed** (Transformer 0.651 → 0.637, Mamba 0.627 → 0.619).
- **Long-context generation is where the gap is largest.** At 65K tokens, Mamba's cache is about 960× smaller than the Transformer's (12.8 MB vs 12 GB), and each token generates 28× faster (3.6 vs 102 ms), because attention re-reads the whole cache for every token.
- **The training-speed gap was 4×**, up from 2.6×. We did not test why.

- **What this does not show.** Training used a 1,024-token context and short stories, so these rankings are about quality at short range. At 65K tokens we measured memory and speed only, not whether each model still recalls the right detail. A long-context recall test is the next experiment.

## Reproduce it

Everything is open source under MIT in this repository. The full laptop benchmark takes about 40 minutes on an Apple M1 Max.

```bash
pip install torch numpy
mkdir -p data && curl -L -o data/tinystories_valid.txt \
  https://huggingface.co/datasets/roneneldan/TinyStories/resolve/main/TinyStoriesV2-GPT4-valid.txt
python check.py     # cached decoding must match the parallel forward pass
./run_all.sh        # trains all six models, then benchmarks decoding
```

An interactive explainer with diagrams is at [claude.ai/artifact/CMbXFiPuzUquQ4vo7Gaf52](https://claude.ai/artifact/CMbXFiPuzUquQ4vo7Gaf52).

## References

- Vaswani et al., [Attention Is All You Need](https://arxiv.org/abs/1706.03762) (2017)
- Shazeer et al., [Outrageously Large Neural Networks: The Sparsely-Gated Mixture-of-Experts Layer](https://arxiv.org/abs/1701.06538) (2017)
- Gu and Dao, [Mamba: Linear-Time Sequence Modeling with Selective State Spaces](https://arxiv.org/abs/2312.00752) (2023)
- Dao and Gu, [Transformers are SSMs](https://arxiv.org/abs/2405.21060) (Mamba-2, 2024)
- Pióro et al., [MoE-Mamba](https://arxiv.org/abs/2401.04081) (2024)
- Anthony et al., [BlackMamba](https://arxiv.org/abs/2402.01771) (2024)
- Lieber et al., [Jamba: A Hybrid Transformer-Mamba Language Model](https://arxiv.org/abs/2403.19887) (2024)
- Eldan and Li, [TinyStories](https://arxiv.org/abs/2305.07759) (2023)

Paper links and product details (Granite 4.0, Nemotron, Qwen3-Next) are cited from memory and were not re-checked for this draft.
