I trained 6 AI architectures head to head on one gaming GPU. A hybrid won, and the Transformer came last.

Every Transformer (GPT, Claude, Llama) pays two costs:
1. Memory grows with every token of context (the KV cache).
2. Every weight runs for every token.

Two ideas attack them:
→ Mamba (state-space model) squeezes the past into a fixed-size state. Memory stays flat.
→ Mixture of Experts routes each token to 2 of 8 experts. More knowledge, same compute.

I built all six from scratch in PyTorch and trained each on 100M bytes with identical data, steps and compute per token (38–45M active parameters):
Transformer · Mamba · MoE Transformer · MoE + sliding-window attention · MoE-Mamba · a Jamba-style hybrid

Results (validation bits per byte, lower is better):
• Hybrid (Mamba + 3 of 12 attention layers + MoE): 0.613
• MoE-Mamba: 0.622
• MoE Transformer: 0.636
• Mamba: 0.637
• MoE + sliding window: 0.641
• Transformer: 0.655

Generating at 65K tokens of context:
• Transformer: 12 GB of cache, 102 ms per token
• Hybrid: 3 GB, 28 ms
• Mamba: 12.8 MB (about 960× less), 3.6 ms, and it never grows

What I take from it:
1. MoE helped both families at the same compute.
2. A few attention layers on top of Mamba gave the best quality. On a smaller laptop run, pure MoE-Mamba had won; with 16× more data, the hybrid overtook it.
3. The price is training speed: my pure-PyTorch Mamba trained 4× slower than the Transformer with fused attention kernels. Production kernels close most of that gap.
4. This is the design IBM Granite 4.0, AI21 Jamba and NVIDIA Nemotron ship. The future looks hybrid, not post-Transformer.

Honest caveats: one seed, byte-level TinyStories, a 1K-token training context. Long context was measured for memory and speed only, not for recall quality. That's a demonstration, not a scaling law.

Code and results (open source, MIT): https://github.com/inaim-finailabz/mamba-moe-benchmark
White paper: https://finailabz.com/research/mamba-moe-hybrids

#MachineLearning #LLM #Mamba #MixtureOfExperts #AIResearch
