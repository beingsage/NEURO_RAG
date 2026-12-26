# LoCoMo Spiking Text-Encoder Cosine Probe

- Queries: 10 (10 answerable); seeds: [0]
- Data SHA-256: `79fa87e90f04081343b8c8debecb80a9a6842b76a7aa537dc9fdf651ea698ff4`
- Encoder: TextEncoder(seed=seed+17,use_pretrained=False), exact normalized spike-count vectors from the same deterministic pooled-character-ngram/token-phase encoder used by SpikingMultimodalMemoryBaseline; cosine ranking omits CA3/CA1 dynamics.

| Metric | Mean | 95% conversation-cluster interval |
|---|---:|---:|
| recall_at_1 | 0.0000 | [0.0000, 0.0000] |
| recall_at_5 | 0.3000 | [0.0000, 0.6000] |
| recall_at_10 | 0.6000 | [0.3000, 0.9000] |
| mrr | 0.1681 | [0.0901, 0.2613] |

## Paired comparisons to reference run

- `bm25`: 10 paired queries.
  - mrr_delta: mean -0.8319; 95% group interval [-0.9063, -0.7404]
  - recall_at_1_delta: mean -1.0000; 95% group interval [-1.0000, -1.0000]
- `dense_vector_rag`: 10 paired queries.
  - mrr_delta: mean -0.4886; 95% group interval [-0.7354, -0.2412]
  - recall_at_1_delta: mean -0.5000; 95% group interval [-0.8000, -0.2000]
- `semantic_vector_rag`: 10 paired queries.
  - mrr_delta: mean -0.1836; 95% group interval [-0.4240, 0.0194]
  - recall_at_1_delta: mean -0.2000; 95% group interval [-0.5000, 0.0000]
- `spiking_multimodal_memory`: 10 paired queries.
  - mrr_delta: mean 0.0349; 95% group interval [-0.0863, 0.1616]
  - recall_at_1_delta: mean 0.0000; 95% group interval [0.0000, 0.0000]

The encoder-only control retains the model's deterministic text spike-count representation but removes CA3/CA1 retrieval and learning.
