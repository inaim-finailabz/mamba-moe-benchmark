# All You Need Is Some Attention

**How much attention does a Mamba model need to recall exactly? Preliminary findings**

A light white paper · December 5, 2026 · AI Labz · [PDF version](some-attention.pdf)

> **Status.** Recall results on our synthetic test now use three seeds (mean ± standard deviation). Models are small (4 layers) and the facts synthetic. A first real-world check uses two open Qwen models. The title is the hypothesis we test: the evidence supports it, with the caveats below.

## Summary

Attention recalls exact details, but its cache grows with every token a model reads. Mamba keeps a small, fixed-size state. We ask how little attention a Mamba model needs to recall as well as a Transformer.

- **Our first Transformer baseline was broken.** Without a short convolution before attention, a 4-layer Transformer recalled 5 to 11% of 16 or more facts. With a 4-token convolution it recalled 100%. Any comparison that favoured Mamba on our earlier recall test was unfair.
- **Mamba alone recalls well.** Mamba-2 recalled 100% of up to 64 facts at 1K tokens and 99.5% of 128 facts at 2K, with a 0.27 MB state against 8.0 MB for the Transformer (2.1 MB in int8).
- **At 512 facts, one attention layer helps; the head type matters.** Over three seeds, Mamba-2 recalled 92.2% ± 5.6 of 512 facts. Adding one attention layer with a shared key-value head raised this to 98.8% ± 2.0 with 0.34 MB of int8 cache. The Transformer recalled 100% in every seed with 2.13 MB, about 6 times more. With normal heads, the same hybrid fell to 87.6% ± 0.5, and a second attention layer did not help.
- **Gated DeltaNet is a better base than Mamba.** DeltaNet with one shared-head attention layer recalled 99.8% ± 0.1 of 512 facts (98.6% ± 1.2 with 8-bit keys and values), with the smallest cache we measured: 0.20 MB.
- **Mamba-3 trained unreliably.** At 512 facts, Mamba-3 alone ranged from 9% to 95% across seeds, and its hybrid from 4% to 100%.
- **The pattern holds in a real model.** On codes hidden in real books, Qwen3.5-0.8B (3 DeltaNet layers to 1 attention layer) recalled 99% to 100% up to 32K tokens. Qwen3-0.6B, a Transformer, recalled 90% to 100%, with 9 times the cache.
- **Length is the open problem** for models trained short. Trained at 1K, our Transformer fell to 6 to 17% at 2K. Mamba held at 2K but fell to 16% with 8 facts at 4K.

## The problem

When a model generates text, attention re-reads a key and a value for every earlier token. That cache grows in step with the text, and each user needs their own. Mamba instead updates a fixed-size state, so its memory does not grow, but that state can hold only so much.

A hybrid uses mostly Mamba layers with a few attention layers. The design is not new: Jamba [1] mixes attention and Mamba layers, and recent studies compare hybrid layouts [2] and their recall [3]. The question here is narrower: **what is the least attention, and the least cache, that still gives correct recall?**

## Method

**Task.** We use multi-query associative recall, following the family of tests in [4]. Each sequence lists key-value pairs ("facts"), then filler, then the keys again in random order. The model must give each value. Keys and values are redrawn for every sequence, and the correct answers are hidden from the input.

**Models.** Four layers, width 128, about 0.8 to 1.1 million parameters (2.4 million for the mixture-of-experts models), written in plain PyTorch.

| Model | Layers | Cache behaviour |
|---|---|---|
| Transformer + conv | 4 attention layers, each with a 4-token causal convolution | grows with text |
| Mamba-2 | 4 Mamba-2 layers | fixed |
| Mamba-3 | 4 Mamba-3 layers (single-input, single-output variant [5]) | fixed |
| Light hybrid | 3 Mamba layers and 1 attention layer, no mixture of experts | fixed part plus a smaller growing part |
| Light hybrid, shared KV head | as above, with one key-value head shared by the 4 query heads (multi-query, the extreme case of [6]) | as above, with a 4 times smaller growing part |
| DeltaNet hybrid | 3 Gated DeltaNet layers [9] and 1 attention layer with a shared key-value head and a 4-token convolution | fixed part plus a small growing part |
| Hybrid, 2 attention layers | 2 Mamba and 2 attention layers, alternating, normal or shared heads | smaller fixed part; growing part twice that of the 1-layer hybrid with the same heads |

**Training.** AdamW. Text length and, where stated, the number of facts grow during training. 30,000 steps unless stated otherwise. Seeds 0, 1 and 2 for every model in Findings 2, 4 and 5. One RTX 4070 Ti SUPER (16 GB).

**Cache.** Reported per sequence. "int8" stores attention keys and values in 8 bits; Mamba state stays in 32-bit floats. A cache counts only what is carried between tokens, not model weights or working memory.

## Finding 1: fix the baseline first

Without a local mixing step, a 4-layer attention model has difficulty linking a key to the value that follows it. A short convolution in front of attention removed the problem at every count we tested.

![Transformer recall with and without a convolution before attention, for 8, 16, 32 and 64 facts](img/some-attention-baseline.png)

| Facts (1K tokens) | Transformer, no conv | Transformer + conv | Mamba-2 |
|---|---|---|---|
| 8 | 98.8% | 100% | 100% |
| 16 | 11.1% | 100% | 100% |
| 32 | 7.3% | 100% | 100% |
| 64 | 5.4% | 100% | 100% |

Adding mixture of experts did not change the outcome here: the MoE Transformer with the convolution also reached 100%. Because 100% is the ceiling, this test cannot show whether MoE helps.

## Finding 2: at higher load, a little attention pays

Here we use 2,048 tokens, 1,024 possible keys, and a number of facts that grows in training. At 512 facts, the 2,048 tokens hold nothing but facts. Recall is the mean ± standard deviation of three seeds.

| Attention layers of 4 | Heads | 256 facts | 512 facts | Cache | Cache, int8 KV |
|---|---|---|---|---|---|
| 0 (Mamba-2) | n/a | 97.2 ± 0.5% | 92.2 ± 5.6% | **0.27 MB** | n/a |
| **1** | **shared** | **98.2 ± 1.4%** | **98.8 ± 2.0%** | 0.71 MB | **0.34 MB** |
| 1 | normal | 97.4 ± 0.9% | 87.6 ± 0.5% | 2.21 MB | 0.74 MB |
| 2 | shared | 98.2 ± 1.3% | 95.9 ± 5.6% | 1.14 MB | 0.40 MB |
| 2 | normal | 97.5 ± 2.3% | 92.8 ± 5.6% | 4.14 MB | 1.20 MB |
| 4 (Transformer + conv) | shared | **100 ± 0%** | **100 ± 0%** | 2.01 MB | 0.54 MB |
| 4 (Transformer + conv) | normal | **100 ± 0%** | **100 ± 0%** | 8.01 MB | 2.13 MB |

Int8 changed recall by less than 0.1 points in every row where it applies.

![Recall against cache size at 512 facts, mean of three seeds](img/some-attention-cache.png)

At 256 facts every model was above 97%, and the gaps between Mamba-based models are within the spread across seeds. At 512 facts they open. Mamba-2 alone varied widely, from 88.9% to 98.7%. One shared-head attention layer lifted it to 98.8% on average, with two seeds at 100% and one at 96.5%, for 0.07 MB more cache than Mamba alone. The Transformer was the only design at 100% in every seed.

More attention did not mean better recall. With normal heads, the one-layer hybrid recalled 87.6%, below Mamba alone, although it has 4 times the attention cache of the shared-head hybrid. A second attention layer added cache and spread but not recall. So the gain does not come from attention capacity alone. One possible reason is that a single shared key-value head is easier to train in a model this small; we have not tested this.

## Finding 3: recall weakens beyond the training length

Models trained at 1K tokens, 30,000 steps, tested at longer lengths:

| Facts | Model | 1K | 2K | 4K |
|---|---|---|---|---|
| 8 | Mamba-2 | 100% | 99.9% | 16.2% |
| 8 | Transformer + conv | 100% | 10.1% | 1.6% |
| 16 | Mamba-2 | 100% | 100% | 72.3% |
| 16 | Transformer + conv | 100% | 12.4% | 1.3% |
| 32 | Mamba-2 | 100% | 99.99% | 99.0% |
| 32 | Transformer + conv | 100% | 6.2% | 1.1% |
| 64 | Mamba-2 | 100% | 99.98% | 99.8% |
| 64 | Transformer + conv | 100% | 17.1% | 1.7% |

Mamba extended further than the Transformer, but unevenly: it was weakest with the fewest facts. Trained directly at 4K, Mamba-2 reached 99.99% on 32 facts, so training length matters. The Transformer used standard rotary positions (RoPE [7]) and no length-extension method, so this is not a statement about well-engineered long-context Transformers.

## Finding 4: Mamba-3 is strong at low load but trains unreliably at high load

With 64 facts at random positions in 2,048 tokens (10,000 steps, one seed), Mamba-3 alone and its hybrid both recalled 100%, Mamba-3 with only 0.07 MB of state. A separate Mamba-3 run (state size 64, trained on 32 facts at 1K) recalled 99.0% at 1K, 98.8% at 2K and 89.7% at 4K.

At higher load, with the settings of Finding 2 (state size 64, 30,000 steps), results varied widely by seed:

| Facts | Model | Seed 0 | Seed 1 | Seed 2 |
|---|---|---|---|---|
| 256 | Mamba-3 alone | not run | not run | 99.3% |
| 256 | Mamba-3 hybrid, shared KV head | not run | 19.2% | not run |
| 512 | Mamba-3 alone | 9.2% | 69.3% | 94.7% |
| 512 | Mamba-3 hybrid, shared KV head | 3.8% | 99.4% | 100% |

We stopped the remaining runs. Some seeds reached Mamba-2's level or better, so Mamba-3 can hold the facts; the failures came from training. Its loss stayed flat for long stretches and then fell suddenly, if at all. A different learning rate or schedule may fix this; we have not tested one.

## Finding 5: Gated DeltaNet is the best base

Gated DeltaNet [9] keeps a fixed-size memory like Mamba, but before writing a new fact it erases what it held under the same key. We tested it as the base of the shared-head hybrid at 512 facts. Unlike the Mamba-2 hybrids, its attention layer has the 4-token convolution.

| Model (512 facts, 2,048 tokens) | Recall, 3 seeds | Recall, int8 KV | Cache, int8 KV |
|---|---|---|---|
| Transformer + conv, shared head | **100 ± 0%** | **100 ± 0%** | 0.54 MB |
| **DeltaNet + 1 attention layer, shared head, 30,000 steps** | 99.8 ± 0.1% | 98.6 ± 1.2% | **0.20 MB** |
| DeltaNet + 1 attention layer, shared head, 6,000 steps | 99.8 ± 0.2% | 98.8 ± 1.1% | **0.20 MB** |
| Mamba-2 + 1 attention layer, shared head | 98.8 ± 2.0% | 98.8 ± 2.0% | 0.34 MB |

The DeltaNet hybrid was the most consistent of the small-cache designs and the smallest cache. It reached its result after only 6,000 steps. Unlike the Mamba hybrids, it lost about one point when its keys and values were stored in 8 bits.

We also tried converting a trained Transformer into this hybrid by copying its attention weights into the DeltaNet layers, then training briefly, with and without distillation from the original. The converted hybrids recalled only 52% to 53% after 6,000 steps, far below the same hybrid trained from scratch. In our setting, conversion did not help.

## Finding 6: the same pattern in real models

To check the pattern beyond our small models, we compared two open models of similar size, without any training of our own: **Qwen3-0.6B-Base** (a Transformer, 28 attention layers) and **Qwen3.5-0.8B-Base** (18 Gated DeltaNet layers and 6 attention layers) [12]. We hid 5-digit "secret codes" for named people at even spacing through books from the PG-19 test set [10], then asked for every code at the end. A code counts only if every digit is the model's top prediction. Each cell averages 6 texts.

| Text length | Codes | Qwen3 (Transformer) | Qwen3.5 (DeltaNet hybrid) |
|---|---|---|---|
| 2K | 1 / 8 / 32 | 100 / 97.9 / 98.4% | 100 / 100 / 100% |
| 8K | 1 / 8 / 32 | 100 / 97.9 / 99.0% | 100 / 100 / 100% |
| 16K | 1 / 8 / 32 | 100 / 95.8 / 97.4% | 100 / 100 / 99.5% |
| 32K | 1 / 8 / 32 | 100 / 95.8 / 90.1% | 100 / 97.9 / 99.0% |
| 64K | 1 / 8 / 32 | beyond its 32K limit | 100 / 95.8 / 99.5% |

| Measure (bf16, one RTX 4070 Ti SUPER) | Qwen3-0.6B | Qwen3.5-0.8B |
|---|---|---|
| Cache at 2K / 32K tokens | 224 / 3,584 MB | **43 / 403 MB** |
| Generation at 32K tokens | 43 tokens/s | **79 tokens/s** |
| Reading at 32K tokens | 14,400 tokens/s | **24,900 tokens/s** |
| Peak GPU memory at 32K tokens | 5.4 GB | **3.9 GB** |
| Bits per byte on PG-19 (lower is better) | **1.023** | 1.037 |

The hybrid recalled as well or better at every length with 5 to 9 times less cache, and generated faster at long length. The Transformer predicted ordinary text about 1% better. The two models differ in size, training data and tokenizer, so this is a consistency check, not a controlled comparison. Without an optional convolution package, Qwen3.5 ran its short convolutions on a slower fallback, so its speeds are on the low side.

## Earlier benchmarks: quality and long-context cost

Our previous paper, [Beyond the Transformer](whitepaper.md), measured language-model quality on TinyStories [8] (12 layers, width 512, 100M bytes, 1,024-token context, three seeds) and generation cost at 65K tokens (batch 4, fp32). Speed and cache figures come from an earlier single run.

| Model | Validation bits per byte | Train tokens/s | Cache at 65K | Decode ms/token at 65K |
|---|---|---|---|---|
| Hybrid (with MoE) | **0.610 ± 0.001** | 32.8K | 3.0 GB | 27.8 |
| MoE-Mamba | 0.619 ± 0.001 | 27.7K | **12.8 MB** | 6.9 |
| Mamba-2 | 0.627 ± 0.003 | 33.5K | **12.8 MB** | **3.6** |
| MoE Transformer | 0.637 ± 0.006 | 72.9K | 12.0 GB | 102.8 |
| MoE + sliding window | 0.637 ± 0.001 | 66.6K | 48 MB | 7.6 |
| Transformer (no conv) | 0.651 ± 0.002 | **133.4K** | 12.0 GB | 101.6 |

The attention models in that table lack the convolution, so they may carry the weakness described in Finding 1; we have not tested this on language. The quality ranking needs rerunning with it before it can be compared with Finding 2. MoE lowered loss in both families there, and adds no cache, but it stores more weights.

## What we can and cannot claim

| Claim | Evidence today |
|---|---|
| A fair small Transformer needs local mixing on this test | Strong effect, one seed |
| Mamba-2 recalls up to 128 facts above 99% with a fixed small state, and becomes unreliable at 512 | 3 seeds at 256 and 512 facts, up to 2K tokens |
| A small amount of attention gives near-Transformer recall at a fraction of the cache | Supported: 98.8% ± 2.0 (Mamba-2) and 99.8% ± 0.1 (DeltaNet) at 512 facts, with a sixth to a third of the Transformer's int8 cache |
| More attention gives better recall | Not supported: normal heads and a second attention layer did not help |
| Only the Transformer was 100% in every seed | Yes, on this test |
| Gated DeltaNet is a better base than Mamba-2 or Mamba-3 | Supported on this test; Mamba-3 trained unreliably |
| The pattern holds in a real model | Consistent: one pair of open models, recall up to 64K tokens |

## Limitations

1. **Three seeds** for Findings 2, 4 and 5, one for Findings 1 and 3. Gaps of one or two points are within the spread.
2. **Synthetic facts.** Filler comes from its own vocabulary, so facts are easy to spot. Real language is harder and different.
3. **Small models.** Four layers and about one million parameters.
4. **Confounded design.** Transformers and the DeltaNet hybrid include the convolution; the Mamba hybrids do not. At 512 facts the text holds no filler, so this tests how much a model can hold, not how far back it can look. Mamba-2 and Mamba-3 runs use different settings. One-layer hybrids place attention only in the third of four layers; two-layer hybrids in the second and fourth.
5. **Cache is not total memory.** Weights, working memory and speed are outside Findings 1 to 4.

## What comes next

1. **More computation for less memory.** In Qwen3.5 at 32K tokens, 95% of the cache is in the 6 attention layers. Next we test ways to shrink it: 4-bit keys and values, a compressed key-value store unpacked on reading (latent attention, as in DeepSeek models and Kimi Linear [11]), and stronger DeltaNet layers (several updates per token) to allow fewer attention layers.
2. **Mamba-3 training:** a learning-rate and schedule search, to tell whether its failures are fixable.
3. **Long text:** trained at up to 64K tokens, tested to 256K, reporting recall, cache, reading time and answer speed.

## References

1. Lieber et al., [Jamba: A Hybrid Transformer-Mamba Language Model](https://arxiv.org/abs/2403.19887), 2024
2. [Hybrid Architectures for Language Models: Systematic Analysis and Design Insights](https://arxiv.org/abs/2510.04800), 2025
3. [Understanding and Enhancing Mamba-Transformer Hybrids for Memory Recall and Language Modeling](https://arxiv.org/abs/2510.26912), 2025
4. Arora et al., [Zoology: Measuring and Improving Recall in Efficient Language Models](https://arxiv.org/abs/2312.04927), 2023
5. Lahoti et al., [Mamba-3: Improved Sequence Modeling using State Space Principles](https://arxiv.org/abs/2603.15569), 2026
6. Ainslie et al., [GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints](https://arxiv.org/abs/2305.13245), 2023
7. Su et al., [RoFormer: Enhanced Transformer with Rotary Position Embedding](https://arxiv.org/abs/2104.09864), 2021
8. Eldan and Li, [TinyStories: How Small Can Language Models Be and Still Speak Coherent English?](https://arxiv.org/abs/2305.07759), 2023
9. Yang, Kautz and Hatamizadeh, [Gated Delta Networks: Improving Mamba2 with Delta Rule](https://arxiv.org/abs/2412.06464), ICLR 2025
10. Rae et al., [Compressive Transformers for Long-Range Sequence Modelling](https://arxiv.org/abs/1911.05507) (PG-19), 2020
11. Kimi Team, [Kimi Linear: An Expressive, Efficient Attention Architecture](https://arxiv.org/abs/2510.26692), 2025
12. Qwen Team, [Qwen3-0.6B-Base](https://huggingface.co/Qwen/Qwen3-0.6B-Base) and [Qwen3.5-0.8B-Base](https://huggingface.co/Qwen/Qwen3.5-0.8B-Base) model cards, Hugging Face, 2025 and 2026

Also: Vaswani et al., [Attention Is All You Need](https://arxiv.org/abs/1706.03762), 2017; Gu and Dao, [Mamba](https://arxiv.org/abs/2312.00752), 2023; Dao and Gu, [Transformers are SSMs (Mamba-2)](https://arxiv.org/abs/2405.21060), 2024.
