DRAFT, for review.

I trained 6 AI architectures head to head on one gaming GPU. A hybrid came first and the Transformer last, in all three seeds.

Every Transformer (GPT, Claude, Llama) pays two costs:
1. Memory grows with every token of context (the KV cache).
2. Every weight runs for every token.

Two ideas attack them:
→ Mamba (state-space model) squeezes the past into a fixed-size state. Memory stays flat.
→ Mixture of Experts routes each token to 2 of 8 experts. More knowledge, same compute.

I built all six from scratch in PyTorch and trained each on 100M bytes with identical data and steps and similar compute per token (38–45M active parameters), three seeds each:
Transformer · Mamba · MoE Transformer · MoE + sliding-window attention · MoE-Mamba · a Jamba-style hybrid

Results (validation bits per byte, lower is better):
• Hybrid (Mamba + 3 of 12 attention layers + MoE): 0.610 ± 0.001
• MoE-Mamba: 0.619 ± 0.001
• Mamba: 0.627 ± 0.003
• MoE Transformer: 0.637 ± 0.006
• MoE + sliding window: 0.637 ± 0.001
• Transformer: 0.651 ± 0.002

Generating at 65K tokens of context:
• Transformer: 12 GB of cache, 102 ms per token
• Hybrid: 3 GB, 28 ms
• Mamba: 12.8 MB (about 960× less), 3.6 ms, and it never grows

What I take from it:
1. MoE helped both families in every seed.
2. The hybrid beat MoE-Mamba by 0.008–0.010 in every seed, about ten times the seed-to-seed spread.
3. The price is training speed: my pure-PyTorch Mamba trained 4× slower than the Transformer. I haven't tested production kernels.
4. IBM Granite 4.0, AI21 Jamba and NVIDIA Nemotron ship hybrid designs.

Honest caveats: these are retrained results, after I found my first weight initialisation could hurt attention. One dataset, size and learning rate, byte-level TinyStories, a 1K-token training context. Long context was measured for memory and speed only, not for recall quality. That's a demonstration, not a scaling law.

Code and results (open source, MIT): https://github.com/inaim-finailabz/mamba-moe-benchmark
White paper: https://finailabz.com/research/mamba-moe-hybrids

#MachineLearning #LLM #Mamba #MixtureOfExperts #AIResearch
