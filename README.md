# mini-qwen

A from-scratch learning repository for the evolution of Qwen's language-model architecture.
Independent educational project; not affiliated with Qwen or Alibaba.

目标：从最小 decoder-only Transformer 出发，逐步实现 Qwen 主要架构变化。
只做小张量、随机权重、CPU 可运行的参考实现。不追求真实训练、原版权重兼容、生产推理或性能优化。

## Architecture roadmap

| Stage | Architecture focus | Exercises |
|---|---|---|
| 0 — Transformer | Causal MHA, embedding, FFN, LayerNorm, residual | attention, embedding, ffn, normalization, residual |
| 1 — Qwen1 | RoPE, pre-RMSNorm, SwiGLU, QKV bias | rope, normalization, ffn |
| 2 — Qwen1.5 / Qwen2 / 2.5 | GQA becomes standard in Qwen2; sparse MoE variants; optional weight tying | attention, kv_cache, moe, embedding |
| 3 — Qwen3 | QK-Norm, remove QKV bias; routed MoE without shared experts | normalization, attention, moe |
| 4 — Qwen3-Next | 3:1 GDN / gated full attention, sparse MoE, zero-centered RMSNorm, MTP | gdn, attention, normalization, moe, mtp |
| 5 — Qwen3.5 / 3.6 / 3.8 | Reuse hybrid text backbone; multimodal processing excluded; 3.8-Max scales the 3.5 foundation | qwen3_5.py, qwen3_next.py |
| 6 — Qwen4-Max | GDN + QSA, gated parallel residual streams, n-gram embeddings | qsa, residual, ngram |

Qwen4 exercises are **inspired prototypes**, not exact reproductions. The official announcement describes high-level designs but does not establish every implementation detail. Qwen3.7 is not given a separate implementation because this roadmap focuses on verified architectural changes rather than every release.

## Layout

- `modules/`: isolated building blocks
- `models/`: assembly of each generation
- `tests/`: correctness, tensor shapes, causal masking, and cache equivalence
- `benchmarks/`: optional small-scale comparisons
- `configs/`: tiny educational model configurations

## Study rules

- [ ] Build the baseline decoder and verify causal masking.
- [ ] Replace LayerNorm / FFN / positional encoding with Qwen1-style modules.
- [ ] Implement GQA and compare cached decoding with full-sequence decoding.
- [ ] Implement top-k MoE, then QK-Norm and bias-free QKV.
- [ ] Implement GDN sequential recurrence, then hybrid layers and MTP.
- [ ] Explore block-sparse attention, gated residual streams, and n-gram lookup.

Keep modules explicit and readable; use PyTorch tensor primitives instead of importing ready-made Transformer model classes.
For each exercise document input/output shapes and add a small deterministic test.
Suggested initial dimensions: batch=2, sequence=8, hidden=32, heads=4, KV heads=2, vocabulary=64.
All architecture files are currently TODO scaffolds.

## Local setup

```sh
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python -m pytest
```

Tests are to be written alongside exercises; no model correctness tests exist yet.

## Primary references

- [Qwen Technical Report](https://arxiv.org/abs/2309.16609)
- [Qwen2 announcement](https://qwenlm.github.io/blog/qwen2/)
- [Qwen2.5 announcement](https://qwenlm.github.io/blog/qwen2.5-llm/)
- [Qwen3 Technical Report](https://arxiv.org/abs/2505.09388)
- [Qwen3-Next](https://qwen.ai/blog?id=qwen3-next)
- [Qwen3.5 / 3.6 Transformers documentation](https://huggingface.co/docs/transformers/model_doc/qwen3_5)
- [Qwen3.8-Max](https://qwen.ai/blog?id=qwen3.8)
- [Qwen4-Max](https://qwen.ai/blog?id=qwen4-max)
