I trained 6 AI architectures head to head. The Transformer came last.

Every Transformer (GPT, Claude, Llama) pays two costs:
1. Memory grows with every token of context (the KV cache).
2. Every weight runs for every token.

Two ideas attack them:
→ Mamba (state-space model) squeezes the past into a fixed-size state. Memory stays flat.
→ Mixture of Experts routes each token to 2 of 8 experts. More knowledge, same compute.

I built all six from scratch in PyTorch and trained them on identical data, steps and compute per token:
Transformer · Mamba · MoE Transformer · MoE + sliding-window attention · MoE-Mamba · a Jamba-style hybrid

Results (validation bits per byte, lower is better):
• MoE-Mamba: 1.101
• Hybrid (Mamba + 2 attention layers + MoE): 1.110
• Mamba: 1.139
• MoE + sliding window: 1.237
• MoE Transformer: 1.242
• Transformer: 1.330

Memory to generate at 32K tokens of context:
• Transformer: 4.0 GB
• Hybrid: 1.0 GB
• MoE-Mamba: 8.6 MB, about 475× less, and it never grows

What I take from it:
1. MoE helped both families at the same compute.
2. Mamba-style layers won on quality and memory at this scale.
3. The price is training speed: my pure-PyTorch Mamba trained 2.6× slower than the Transformer. Production kernels close most of that gap.
4. Pure Mamba is weaker at exact recall, which is why IBM Granite 4.0, AI21 Jamba and NVIDIA Nemotron all keep a few attention layers. The future looks hybrid, not post-Transformer.

Honest caveats: small models (6–8M active parameters), one seed, byte-level TinyStories. That's a demonstration, not a scaling law.

Code (all six models, ~400 lines of PyTorch): https://github.com/inaim-finailabz/mamba-moe-benchmark
Interactive write-up with diagrams: https://claude.ai/artifact/CMbXFiPuzUquQ4vo7Gaf52

#MachineLearning #LLM #Mamba #MixtureOfExperts #AIResearch
