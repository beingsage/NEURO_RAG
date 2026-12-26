# LoCoMo Run Integrity and Lexical-Overlap Audit

- Run: `20261221T151120_401368Z`
- Queries: 10; candidates: 272; source groups: 10
- Candidate unit: conversation session, relevant when it contains an annotated evidence dia_id
- Dataset SHA-256: `79fa87e90f04081343b8c8debecb80a9a6842b76a7aa537dc9fdf651ea698ff4`
- Evaluator SHA-256: `42afb22901c2df9edebf8f74743ce830785bcdf1c73a377f38ecb936503164e9`

## Protocol checks

- PASS: `unique_query_ids`
- PASS: `unique_candidate_ids`
- PASS: `all_evidence_ids_resolve`
- PASS: `evidence_labels_match_source_qa_ids`
- PASS: `query_text_matches_source_question`
- PASS: `evidence_candidates_share_query_source_group`
- PASS: `candidate_rankings_stay_within_query_source_group`
- PASS: `query_records_contain_no_answer_fields`
- PASS: `all_methods_reported_for_saved_queries`

## Method summary

| Method | Queries | Top-1 hits | Top-1 accuracy |
|---|---:|---:|---:|
| `bm25` | 10 | 10 | 1.0 |
| `dense_vector_rag` | 10 | 5 | 0.5 |
| `semantic_vector_rag` | 10 | 2 | 0.2 |
| `spiking_multimodal_memory` | 10 | 0 | 0.0 |

## Per-conversation results

| Method | Seed | Conversation | Queries | Recall@1 | Recall@5 | MRR |
|---|---:|---|---:|---:|---:|---:|
| `bm25` | 0 | `conv-26` | 1 | 1.000 | 1.000 | 1.000 |
| `bm25` | 0 | `conv-30` | 1 | 1.000 | 1.000 | 1.000 |
| `bm25` | 0 | `conv-41` | 1 | 1.000 | 1.000 | 1.000 |
| `bm25` | 0 | `conv-42` | 1 | 1.000 | 1.000 | 1.000 |
| `bm25` | 0 | `conv-43` | 1 | 1.000 | 1.000 | 1.000 |
| `bm25` | 0 | `conv-44` | 1 | 1.000 | 1.000 | 1.000 |
| `bm25` | 0 | `conv-47` | 1 | 1.000 | 1.000 | 1.000 |
| `bm25` | 0 | `conv-48` | 1 | 1.000 | 1.000 | 1.000 |
| `bm25` | 0 | `conv-49` | 1 | 1.000 | 1.000 | 1.000 |
| `bm25` | 0 | `conv-50` | 1 | 1.000 | 1.000 | 1.000 |
| `dense_vector_rag` | 0 | `conv-26` | 1 | 0.000 | 1.000 | 0.333 |
| `dense_vector_rag` | 0 | `conv-30` | 1 | 0.000 | 1.000 | 0.200 |
| `dense_vector_rag` | 0 | `conv-41` | 1 | 0.000 | 1.000 | 0.333 |
| `dense_vector_rag` | 0 | `conv-42` | 1 | 1.000 | 1.000 | 1.000 |
| `dense_vector_rag` | 0 | `conv-43` | 1 | 1.000 | 1.000 | 1.000 |
| `dense_vector_rag` | 0 | `conv-44` | 1 | 0.000 | 1.000 | 0.500 |
| `dense_vector_rag` | 0 | `conv-47` | 1 | 1.000 | 1.000 | 1.000 |
| `dense_vector_rag` | 0 | `conv-48` | 1 | 1.000 | 1.000 | 1.000 |
| `dense_vector_rag` | 0 | `conv-49` | 1 | 0.000 | 1.000 | 0.200 |
| `dense_vector_rag` | 0 | `conv-50` | 1 | 1.000 | 1.000 | 1.000 |
| `semantic_vector_rag` | 0 | `conv-26` | 1 | 0.000 | 1.000 | 0.500 |
| `semantic_vector_rag` | 0 | `conv-30` | 1 | 0.000 | 0.000 | 0.077 |
| `semantic_vector_rag` | 0 | `conv-41` | 1 | 1.000 | 1.000 | 1.000 |
| `semantic_vector_rag` | 0 | `conv-42` | 1 | 0.000 | 0.000 | 0.143 |
| `semantic_vector_rag` | 0 | `conv-43` | 1 | 0.000 | 1.000 | 0.500 |
| `semantic_vector_rag` | 0 | `conv-44` | 1 | 0.000 | 0.000 | 0.048 |
| `semantic_vector_rag` | 0 | `conv-47` | 1 | 0.000 | 0.000 | 0.033 |
| `semantic_vector_rag` | 0 | `conv-48` | 1 | 0.000 | 0.000 | 0.125 |
| `semantic_vector_rag` | 0 | `conv-49` | 1 | 0.000 | 0.000 | 0.091 |
| `semantic_vector_rag` | 0 | `conv-50` | 1 | 1.000 | 1.000 | 1.000 |
| `spiking_multimodal_memory` | 0 | `conv-26` | 1 | 0.000 | 0.000 | 0.059 |
| `spiking_multimodal_memory` | 0 | `conv-30` | 1 | 0.000 | 0.000 | 0.067 |
| `spiking_multimodal_memory` | 0 | `conv-41` | 1 | 0.000 | 0.000 | 0.056 |
| `spiking_multimodal_memory` | 0 | `conv-42` | 1 | 0.000 | 0.000 | 0.062 |
| `spiking_multimodal_memory` | 0 | `conv-43` | 1 | 0.000 | 1.000 | 0.333 |
| `spiking_multimodal_memory` | 0 | `conv-44` | 1 | 0.000 | 1.000 | 0.250 |
| `spiking_multimodal_memory` | 0 | `conv-47` | 1 | 0.000 | 0.000 | 0.083 |
| `spiking_multimodal_memory` | 0 | `conv-48` | 1 | 0.000 | 1.000 | 0.250 |
| `spiking_multimodal_memory` | 0 | `conv-49` | 1 | 0.000 | 0.000 | 0.071 |
| `spiking_multimodal_memory` | 0 | `conv-50` | 1 | 0.000 | 0.000 | 0.100 |

Mean fraction of unique question terms present in BM25's labeled gold session: `0.849`.

A high overlap can explain lexical retrieval success, but does not by itself establish leakage. The query records contain question text and evidence IDs; gold dialogue text is the intended retrieval corpus. Candidate ranking is restricted to sessions from the query's own conversation.

## Per-query audit

| Query | Source | Category | Candidates | BM25 relevant rank | BM25 top-1 | Gold-session query-term coverage |
|---|---|---:|---:|---:|---:|---:|
| `conv-26:qa_0` | `conv-26` | `2` | 19 | 1 | True | 0.889
| `conv-30:qa_21` | `conv-30` | `2` | 19 | 1 | True | 0.625
| `conv-41:qa_137` | `conv-41` | `4` | 32 | 1 | True | 1.000
| `conv-42:qa_164` | `conv-42` | `4` | 29 | 1 | True | 1.000
| `conv-43:qa_125` | `conv-43` | `4` | 29 | 1 | True | 0.778
| `conv-44:qa_103` | `conv-44` | `4` | 28 | 1 | True | 0.818
| `conv-47:qa_166` | `conv-47` | `5` | 31 | 1 | True | 0.727
| `conv-48:qa_196` | `conv-48` | `5` | 30 | 1 | True | 0.857
| `conv-49:qa_178` | `conv-49` | `5` | 25 | 1 | True | 0.800
| `conv-50:qa_203` | `conv-50` | `5` | 30 | 1 | True | 1.000
