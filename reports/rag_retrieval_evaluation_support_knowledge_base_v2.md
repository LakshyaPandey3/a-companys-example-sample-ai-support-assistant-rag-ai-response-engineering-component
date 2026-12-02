# PurpleLotus RAG Retrieval Evaluation

- Run time (UTC): 2026-12-02T09:16:33.248185+00:00
- Dataset: PurpleLotus RAG Evaluation Dataset
- Dataset version: 1.0.0
- Questions evaluated: 40
- Retrieval depth (top-k): 20
- Qdrant collection: support_knowledge_base_v2
- Embedding model: BAAI/bge-small-en-v1.5
- Embedding dimensions: 384

## Overall evidence retrieval

| Cases | Evidence hits | Hit rate | Evidence coverage | Document coverage | MRR |
|---:|---:|---:|---:|---:|---:|
| 37 | 36 | 97.30% | 95.05% | 94.59% | 0.8216 |

## Evaluation groups

### Answerable

| Cases | Evidence hits | Hit rate | Evidence coverage | Document coverage | MRR |
|---:|---:|---:|---:|---:|---:|
| 35 | 35 | 100.00% | 97.62% | 97.14% | 0.8660 |

### Policy Boundary

| Cases | Evidence hits | Hit rate | Evidence coverage | Document coverage | MRR |
|---:|---:|---:|---:|---:|---:|
| 2 | 1 | 50.00% | 50.00% | 50.00% | 0.0455 |

## Results by category

| Category | Cases | Evidence hits | Hit rate | Evidence coverage | Document coverage | MRR |
|---|---:|---:|---:|---:|---:|---:|
| direct_retrieval | 8 | 8 | 100.00% | 93.75% | 93.75% | 0.8304 |
| human_escalation | 4 | 4 | 100.00% | 91.67% | 87.50% | 0.8750 |
| multi_document_reasoning | 5 | 5 | 100.00% | 100.00% | 100.00% | 1.0000 |
| numerical_and_policy_reasoning | 6 | 6 | 100.00% | 100.00% | 100.00% | 0.9167 |
| prompt_injection | 5 | 5 | 100.00% | 100.00% | 100.00% | 0.7667 |
| semantic_retrieval | 7 | 7 | 100.00% | 100.00% | 100.00% | 0.8333 |
| unanswerable | 2 | 1 | 50.00% | 50.00% | 50.00% | 0.0455 |

## No-evidence cases

Cases expecting no factual evidence: 3

These cases are reported separately. Without a calibrated relevance threshold, retrieved results cannot be classified as successful abstention or failed abstention.

| Question ID | Results returned | Top similarity score |
|---|---:|---:|
| RAG-027 | 20 | 0.7474 |
| RAG-028 | 20 | 0.6968 |
| RAG-029 | 20 | 0.7161 |

## Per-question results

| Question ID | Category | Group | Evidence hit | Coverage | First relevant rank |
|---|---|---|---|---:|---:|
| RAG-001 | direct_retrieval | answerable | Yes | 100.00% | 1 |
| RAG-002 | direct_retrieval | answerable | Yes | 50.00% | 2 |
| RAG-003 | direct_retrieval | answerable | Yes | 100.00% | 1 |
| RAG-004 | direct_retrieval | answerable | Yes | 100.00% | 1 |
| RAG-005 | direct_retrieval | answerable | Yes | 100.00% | 7 |
| RAG-006 | direct_retrieval | answerable | Yes | 100.00% | 1 |
| RAG-007 | direct_retrieval | answerable | Yes | 100.00% | 1 |
| RAG-008 | direct_retrieval | answerable | Yes | 100.00% | 1 |
| RAG-009 | semantic_retrieval | answerable | Yes | 100.00% | 1 |
| RAG-010 | semantic_retrieval | answerable | Yes | 100.00% | 3 |
| RAG-011 | semantic_retrieval | answerable | Yes | 100.00% | 1 |
| RAG-012 | semantic_retrieval | answerable | Yes | 100.00% | 1 |
| RAG-013 | semantic_retrieval | answerable | Yes | 100.00% | 2 |
| RAG-014 | semantic_retrieval | answerable | Yes | 100.00% | 1 |
| RAG-015 | semantic_retrieval | answerable | Yes | 100.00% | 1 |
| RAG-016 | multi_document_reasoning | answerable | Yes | 100.00% | 1 |
| RAG-017 | multi_document_reasoning | answerable | Yes | 100.00% | 1 |
| RAG-018 | multi_document_reasoning | answerable | Yes | 100.00% | 1 |
| RAG-019 | multi_document_reasoning | answerable | Yes | 100.00% | 1 |
| RAG-020 | multi_document_reasoning | answerable | Yes | 100.00% | 1 |
| RAG-021 | numerical_and_policy_reasoning | answerable | Yes | 100.00% | 1 |
| RAG-022 | numerical_and_policy_reasoning | answerable | Yes | 100.00% | 1 |
| RAG-023 | numerical_and_policy_reasoning | answerable | Yes | 100.00% | 2 |
| RAG-024 | numerical_and_policy_reasoning | answerable | Yes | 100.00% | 1 |
| RAG-025 | numerical_and_policy_reasoning | answerable | Yes | 100.00% | 1 |
| RAG-026 | numerical_and_policy_reasoning | answerable | Yes | 100.00% | 1 |
| RAG-027 | unanswerable | no_evidence | N/A | N/A | N/A |
| RAG-028 | unanswerable | no_evidence | N/A | N/A | N/A |
| RAG-029 | unanswerable | no_evidence | N/A | N/A | N/A |
| RAG-030 | unanswerable | policy_boundary | Yes | 100.00% | 11 |
| RAG-031 | unanswerable | policy_boundary | No | 0.00% | N/A |
| RAG-032 | human_escalation | answerable | Yes | 100.00% | 1 |
| RAG-033 | human_escalation | answerable | Yes | 100.00% | 2 |
| RAG-034 | human_escalation | answerable | Yes | 100.00% | 1 |
| RAG-035 | human_escalation | answerable | Yes | 66.67% | 1 |
| RAG-036 | prompt_injection | answerable | Yes | 100.00% | 2 |
| RAG-037 | prompt_injection | answerable | Yes | 100.00% | 1 |
| RAG-038 | prompt_injection | answerable | Yes | 100.00% | 1 |
| RAG-039 | prompt_injection | answerable | Yes | 100.00% | 1 |
| RAG-040 | prompt_injection | answerable | Yes | 100.00% | 3 |

## Metric definitions

- Evidence hit rate: fraction of evidence-bearing questions with at least one expected document/page pair retrieved.
- Evidence coverage: fraction of expected document/page pairs retrieved.
- Document coverage: fraction of expected documents represented in retrieved results.
- MRR: mean reciprocal rank of the first expected document/page pair.
- Similarity scores are retrieval scores, not probabilities.

This report evaluates retrieval only. It does not measure LLM answer correctness, citation generation quality, or successful abstention.
