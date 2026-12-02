# Transformer vs Mamba vs MoE: six architectures, one benchmark

**📄 White paper:** [Beyond the Transformer: Mamba, MoE and Hybrids Head to Head](docs/whitepaper.md) ([PDF](docs/whitepaper.pdf))

Six language-model architectures built from scratch in plain PyTorch (no custom CUDA kernels), trained on identical data with matched compute per token, then compared on quality, training speed and generation memory.

| Name | Sequence mixer | Feed-forward | Real-world relatives |
|---|---|---|---|
| `transformer` | full causal attention | dense MLP | GPT-2/3, Llama |
| `mamba` | Mamba-2 (SSD) | dense MLP | Mamba, Falcon Mamba |
| `moe_transformer` | full attention | MoE, top-2 of 8 | Mixtral, DeepSeek-V3 |
| `moe_swa` | sliding-window attention | MoE | Mixtral v0.1 |
| `moe_mamba` | Mamba-2 | MoE | MoE-Mamba, BlackMamba |
| `hybrid` | Mamba-2, attention in 1 of 4 layers | MoE | Jamba, Granite 4.0, Nemotron-H |

The MoE layers are compute-matched to the dense MLP: 8 experts with hidden size 2d and top-2 routing equal one 4d MLP in FLOPs, with 4× the FFN parameters.

## Results (Apple M1 Max, small scale)

Six models, 6M bytes of TinyStories each (byte-level), 732 steps, batch 16 × 512, AdamW. About 6–8M active parameters each.

| Model | Total / active params | Val bits per byte ↓ | Train tokens/s | Generation cache at 32K tokens |
|---|---|---|---|---|
| MoE-Mamba | 20.3M / 7.8M | **1.101** | 10.7K | **8.6 MB** |
| Hybrid | 20.0M / 7.4M | 1.110 | 12.3K | 1.0 GB |
| Mamba | 7.7M / 7.7M | 1.139 | 14.5K | 8.6 MB |
| MoE + sliding window | 19.0M / 6.4M | 1.237 | 20.2K | 16 MB |
| MoE Transformer | 19.0M / 6.4M | 1.242 | 20.2K | 4.0 GB |
| Transformer | 6.4M / 6.4M | 1.330 | **37.9K** | 4.0 GB |

Cache is for a batch of 8 sequences, fp32. Raw numbers, loss curves, expert load and text samples are in [`results/`](results/).

**Takeaways.** MoE lowered loss for both families at equal compute. Mamba-based models won on quality and memory at this scale. The cost is training throughput: the pure-PyTorch SSD scan is about 2.6× slower than attention with fused kernels.

**Caveats.** Small models, one seed, a tiny dataset. Byte-level modelling is known to favour SSMs, and nothing here tests exact recall over long context, which is where attention is strongest. Treat this as a demonstration, not a scaling result.

## Results (RTX 4070 Ti SUPER 16 GB, GPU scale)

Same six models at 12 layers, d = 512, training context 1,024, 100M bytes of TinyStories each (4,069 steps of 24 × 1,024), bf16. About 38–45M active parameters each. Quality is mean ± standard deviation over three seeds with PyTorch's default initialisation (`./run_gpu_init.sh`); speed and memory are from `./run_gpu.sh`.

| Model | Total / active params | Val bits per byte ↓ | Train tokens/s | Cache at 65K tokens | Decode ms/token at 65K |
|---|---|---|---|---|---|
| Hybrid | 119M / 43M | **0.610 ± 0.001** | 32.8K | 3.0 GB | 27.8 |
| MoE-Mamba | 121M / 45M | 0.619 ± 0.001 | 27.7K | **12.8 MB** | 6.9 |
| Mamba | 45M / 45M | 0.627 ± 0.003 | 33.5K | **12.8 MB** | **3.6** |
| MoE Transformer | 113M / 38M | 0.637 ± 0.006 | 72.9K | 12.0 GB | 102.8 |
| MoE + sliding window | 113M / 38M | 0.637 ± 0.001 | 66.6K | 48 MB | 7.6 |
| Transformer | 38M / 38M | 0.651 ± 0.002 | **133.4K** | 12.0 GB | 101.6 |

Decode is batch 4, fp32 cache. Raw numbers: [`results_gpu_init/`](results_gpu_init/) (quality), [`results_gpu/`](results_gpu/) (decode, and the superseded single-seed run).

**Reading these results.** The hybrid is first and the Transformer last in all three seeds (6.3% apart; 17% between best and worst on the laptop). MoE Transformer and sliding window are tied. One dataset, size and learning rate. At 65K tokens Mamba's cache is about 960× smaller than the Transformer's and each token generates 28× faster. Mamba trains 4× slower here; we did not test why.

> **Initialisation.** The first run used a custom init with which a small Transformer failed a 32-token recall task (15% vs 99% with the default, one seed). The laptop results above still use it. Exact recall at longer lengths is not yet measured: `recall.py` is work in progress.

## Run it

```bash
pip install torch numpy
mkdir -p data && curl -L -o data/tinystories_valid.txt \
  https://huggingface.co/datasets/roneneldan/TinyStories/resolve/main/TinyStoriesV2-GPT4-valid.txt
python check.py          # step-by-step decoding must match the parallel forward pass
./run_all.sh             # trains all six, then runs the decode benchmark -> results/
```

On a CUDA GPU, also download `TinyStoriesV2-GPT4-train.txt` into `data/` and run `./run_gpu.sh`.

## Files

- `models.py`: all six architectures, Mamba-2 SSD scan, sync-free capacity-based MoE, KV-cache, ring-buffer and SSM-state decoding
- `train.py`: fixed-token-budget training with gradient accumulation and bf16 on CUDA
- `bench_decode.py`: per-token decode latency and cache memory vs context length
- `explainer.html`: interactive write-up with diagrams
- `video/make_short.py`: renders a 60 s vertical explainer video from any results folder (Pillow + ffmpeg; Kokoro TTS via `KOKORO_URL`, falling back to macOS `say`)

## References

- Vaswani et al., *Attention Is All You Need* (2017)
- Shazeer et al., *Outrageously Large Neural Networks: The Sparsely-Gated Mixture-of-Experts Layer* (2017)
- Gu & Dao, *Mamba: Linear-Time Sequence Modeling with Selective State Spaces* (2023)
- Dao & Gu, *Transformers are SSMs* (Mamba-2, 2024)
- Pióro et al., *MoE-Mamba* (2024); Anthony et al., *BlackMamba* (2024)
- Lieber et al., *Jamba: A Hybrid Transformer-Mamba Language Model* (2024)

## License

MIT, see [LICENSE](LICENSE). The TinyStories dataset is not included; it has its own licence (CDLA-Sharing-1.0).
