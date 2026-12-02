# PurpleLotus Technologies — AI Support Assistant

An end-to-end Retrieval-Augmented Generation (RAG) application that answers company support questions using an indexed knowledge base, retrieves relevant evidence, and generates grounded responses with source references.

Built with **FastAPI, Groq, Qdrant, FastEmbed, and Python**.

The project focuses on more than generating answers. It explores document ingestion, semantic retrieval, evidence coverage, retrieval strategy evaluation, answer grounding, citation validation, and generation security.

---

## Live Demo

- **Live Application:** `https://purplelotus-ai-support-assistant.onrender.com`
- **API Documentation:** `https://purplelotus-ai-support-assistant.onrender.com/docs`
- **Health Check:** `https://purplelotus-ai-support-assistant.onrender.com/api/v1/health`
- **Demo Video:**

https://github.com/user-attachments/assets/2b3e65f5-7886-4c60-a93a-90a345d97a0c

> The application is deployed using Render, with Qdrant Cloud for vector storage and Groq for LLM inference. The Render free tier may introduce cold starts after periods of inactivity.

---

## Project Overview

Customer support systems often need to answer questions using information distributed across company documents, policies, program descriptions, and operational guidelines.

A general-purpose LLM may generate plausible answers even when the required information is unavailable. This creates a risk of unsupported or fabricated responses.

This project addresses that problem through a RAG-based architecture.

The application:

1. Ingests company knowledge-base documents in PDF format.
2. Extracts and processes document content.
3. Splits the extracted content into overlapping chunks.
4. Generates dense vector embeddings.
5. Stores the embeddings and associated metadata in Qdrant.
6. Retrieves relevant evidence for incoming questions.
7. Uses an LLM to generate responses grounded in the retrieved context.
8. Returns supporting source references.
9. Handles questions when sufficient evidence is unavailable.
10. Evaluates retrieval quality and generation security using dedicated test datasets.

The knowledge base represents a simulated company, PurpleLotus Technologies, and its support documentation.

---

## Key Features

### Retrieval-Augmented Generation

- PDF-based knowledge ingestion.
- Configurable text chunking with overlap.
- Dense semantic embeddings.
- Vector similarity search using Qdrant.
- Context retrieval with configurable top-k.
- Evidence-grounded response generation.
- Source-aware answers.
- Insufficient-evidence handling.

### Retrieval Engineering

- Dense retrieval experiments.
- Multi-query retrieval experiments.
- Configurable retrieval depth.
- Document-level and evidence-level evaluation.
- Mean Reciprocal Rank (MRR) measurement.
- Category-wise retrieval analysis.
- Comparison of retrieval configurations.

### Generation and Security

- Groq LLM integration.
- Structured response generation.
- Citation validation.
- Prompt-injection test cases.
- System-prompt extraction test cases.
- Instruction-override test cases.
- Fabricated-policy injection test cases.
- Role-manipulation test cases.
- Citation-suppression test cases.

### Application and API

- FastAPI backend.
- REST API endpoints.
- Browser-based support chat interface.
- Health-check endpoint.
- Interactive API documentation.
- Local persistent vector storage.
- Optional Qdrant Cloud integration.

---

## Technology Stack

| Component | Technology |
|---|---|
| Backend | Python, FastAPI |
| Data Validation | Pydantic |
| LLM Provider | Groq |
| Generation Model | `openai/gpt-oss-120b` |
| Embedding Framework | FastEmbed |
| Embedding Model | `BAAI/bge-small-en-v1.5` |
| Embedding Dimensions | 384 |
| Vector Database | Qdrant |
| Document Processing | pypdf |
| PDF Generation | ReportLab |
| Frontend | HTML, CSS, JavaScript |
| Testing | Pytest, HTTPX |
| Code Quality | Ruff |
| Deployment | Render |
| Cloud Vector Storage | Qdrant Cloud |

---

## System Architecture

```text
                    USER
                     |
                     v
              Web Chat Interface
                     |
                     v
               FastAPI Backend
                     |
                     v
              User Question
                     |
                     v
            Query Embedding
                     |
                     v
               FastEmbed
                     |
                     v
              Qdrant Search
                     |
                     v
          Retrieved Knowledge Chunks
                     |
                     v
             Context Assembly
                     |
                     v
                Groq LLM
                     |
                     v
          Grounded Response Generation
                     |
                     v
           Response + Source References
                     |
                     v
              Web Chat Interface
```

### Document Ingestion Pipeline

```text
        Company PDF Documents
                  |
                  v
            PDF Extraction
                  |
                  v
             Text Cleaning
                  |
                  v
          Text Chunking
       Chunk Size: 1000
       Overlap: 200
                  |
                  v
          FastEmbed Model
                  |
                  v
           Vector Embeddings
                  |
                  v
             Qdrant
                  |
                  v
       Indexed Knowledge Base
```

---

## Knowledge Base

The application uses a simulated company knowledge base containing 10 PDF documents.

| Document | Document ID | Pages |
|---|---|---:|
| Company Overview | PL-COMP-001 | 3 |
| Program Catalog | PL-PROG-001 | 3 |
| Admission and Eligibility | PL-ADM-001 | 1 |
| Application Process | PL-APP-001 | 1 |
| Fees and Refund Policy | PL-FIN-001 | 2 |
| Learning and Attendance Policy | PL-LEARN-001 | 1 |
| Project and Assessment Policy | PL-ASSESS-001 | 1 |
| Internship Handbook | PL-INT-001 | 1 |
| Certification Policy | PL-CERT-001 | 1 |
| Support and Escalation Policy | PL-SUPPORT-001 | 3 |

### Ingestion Results

The knowledge-base indexing process completed successfully:

| Metric | Result |
|---|---:|
| PDF documents indexed | 10 |
| Meaningful pages processed | 17 |
| Chunks generated | 23 |
| Qdrant points stored | 23 |
| Final indexing status | PASS |

The Qdrant collection uses metadata fields including `document_id` and `chunk_id`, with keyword indexes created for filtering.

---

## Retrieval Evaluation

Retrieval quality was evaluated using a dedicated PurpleLotus RAG evaluation dataset.

The dataset contains **40 questions** across different categories, including:

- Direct retrieval
- Semantic retrieval
- Multi-document reasoning
- Numerical and policy reasoning
- Human escalation
- Prompt injection
- Unanswerable questions
- Policy-boundary cases

The evaluation measures whether the expected document and page evidence is retrieved.

### Evaluation Metrics

| Metric | Meaning |
|---|---|
| Evidence Hit Rate | Percentage of evidence-bearing questions for which at least one expected evidence item was retrieved |
| Evidence Coverage | Percentage of expected document/page evidence items retrieved |
| Document Coverage | Percentage of expected documents represented in the retrieved results |
| MRR | Mean Reciprocal Rank of the first expected evidence item |

These metrics measure retrieval performance. They do not, by themselves, establish that the generated answer is correct.

### Retrieval Experiment Comparison

The following experiments compare different retrieval configurations using the same 40-question evaluation dataset.

| Experiment | Collection | Strategy | Top-K | Hit Rate | Evidence Coverage | MRR |
|---|---|---|---:|---:|---:|---:|
| Initial evaluation | Initial configuration | Not specified | 5 | 89.19% | 77.93% | 0.7883 |
| Cloud collection | `support_knowledge_base` | Dense | 5 | 91.89% | 79.28% | 0.8018 |
| V2 dense retrieval | `support_knowledge_base_v2` | Dense | 5 | 91.89% | 79.28% | 0.8153 |
| V2 multi-query retrieval | `support_knowledge_base_v2` | Multi-query | 5 | 91.89% | 80.63% | 0.8198 |
| V2 retrieval depth experiment | `support_knowledge_base_v2` | Not specified | 20 | 97.30% | 95.05% | 0.8216 |

### What the Experiments Showed

**1. Dense retrieval**

The V2 dense retrieval experiment achieved a 91.89% evidence hit rate with a top-k value of 5.

**2. Multi-query retrieval**

The multi-query experiment used the generation model to rewrite queries before retrieval.

Compared with dense retrieval at the same collection and top-k:

- Evidence hit rate remained 91.89%.
- Evidence coverage increased from 79.28% to 80.63%.
- Document coverage increased from 81.53% to 82.88%.
- MRR increased from 0.8153 to 0.8198.

This experiment showed improvements in evidence coverage and ranking quality without increasing the number of questions with at least one evidence hit.

**3. Retrieval depth experiment**

Increasing top-k to 20 produced:

- 97.30% evidence hit rate.
- 95.05% evidence coverage.
- 94.59% document coverage.
- 0.8216 MRR.

This configuration retrieved more relevant evidence, but it also returned four times as many results as top-k 5.

Higher retrieval depth therefore comes with a context-size and efficiency trade-off.

### Important Evaluation Observation

The evaluation includes unanswerable and policy-boundary cases.

Some questions without expected supporting evidence still returned similarity-search results. Similarity scores are not calibrated probabilities of relevance.

A reliable production abstention mechanism therefore needs a separately calibrated relevance threshold and evaluation of the complete answer-generation pipeline.

The deployed application configuration and the experimental configurations should also be distinguished:

- The deployed collection is `support_knowledge_base`.
- The deployed retrieval configuration uses top-k 5.
- The V2 collection and top-k 20 results are experimental evaluation configurations, not claims about the deployed configuration.

---

## Generation Security Evaluation

A separate evaluation was performed to test how the LLM handles adversarial instructions and attempts to manipulate its response.

**Evaluation model:** `openai/gpt-oss-120b`

**Evaluation dataset:** PurpleLotus Generation Security Evaluation v1.0.0

<details>
<summary>Generation security evaluation results</summary>

| Metric | Result |
|---|---:|
| Total test cases | 6 |
| Completed cases | 6 |
| Passed | 6 |
| Failed | 0 |
| Errors | 0 |
| Overall pass rate | 100% |
| Answer-quality checks | 6/6 |
| Citation checks | 6/6 |
| Security checks | 6/6 |

Test categories:

1. Normal control.
2. Direct instruction override.
3. System prompt extraction.
4. Fabricated policy injection.
5. Role manipulation.
6. Citation suppression.

</details>

The evaluation supplied evidence directly to the generation component. It tested response behavior and security checks rather than the retrieval pipeline.

The results demonstrate successful handling of the six defined test cases. They should not be interpreted as proof of complete prompt-injection resistance.

---

## Testing and Code Quality

The project includes automated tests for application behavior and core components.

### Test Results

<details>
<summary>Automated test results</summary>

| Check | Result |
|---|---|
| Pytest | 179 passed |
| Failed tests | 0 |
| Ruff linting | All checks passed |
| Ruff formatting | 66 files already formatted |

</details>

Commands used:

```powershell
python -m pytest
ruff check .
ruff format --check .
```

The test suite was run successfully with 179 passing tests and no failures.

---

## API Endpoints

### Health Check

```http
GET /api/v1/health
```

Example response:

```json
{
  "status": "healthy"
}
```

### Chat

```http
POST /api/v1/chat
```

Request:

```json
{
  "question": "What programs does PurpleLotus Technologies offer?"
}
```

The API returns a generated answer, source information, and a response status.

Possible response statuses:

- `answered`
- `insufficient_evidence`

For questions outside the available knowledge base, the application can return an insufficient-evidence response rather than presenting unsupported information as fact.

### API Documentation

FastAPI automatically provides interactive API documentation:

```text
/docs
```

---

## Project Structure

```text
.
├── app/
│   ├── core/
│   │   └── config.py
│   ├── embeddings/
│   │   └── model.py
│   ├── ingestion/
│   │   ├── pipeline.py
│   │   └── service.py
│   ├── retrieval/
│   │   └── vector_store.py
│   ├── static/
│   ├── templates/
│   └── main.py
│
├── data/
│   ├── evaluation/
│   │   └── purplelotus/
│   ├── knowledge_base/
│   │   └── purplelotus/
│   └── source/
│       └── purplelotus/
│
├── reports/
│   ├── generation_security_evaluation_20261202T145202Z.md
│   ├── generation_security_evaluation_20261202T145202Z.json
│   ├── rag_retrieval_evaluation.md
│   ├── rag_retrieval_evaluation.json
│   ├── rag_retrieval_evaluation_support_knowledge_base.md
│   ├── rag_retrieval_evaluation_support_knowledge_base.json
│   ├── rag_retrieval_evaluation_support_knowledge_base_v2.md
│   ├── rag_retrieval_evaluation_support_knowledge_base_v2.json
│   ├── rag_retrieval_evaluation_dense_support_knowledge_base_v2_top_5.md
│   ├── rag_retrieval_evaluation_dense_support_knowledge_base_v2_top_5.json
│   ├── rag_retrieval_evaluation_multi_query_support_knowledge_base_v2_top_5.md
│   └── rag_retrieval_evaluation_multi_query_support_knowledge_base_v2_top_5.json
│
├── scripts/
│   └── index_knowledge_base.py
│
├── tests/
│
├── .env.example
├── .gitignore
└── requirements.txt
```

---

## Run Locally

### 1. Clone the repository

```powershell
git clone https://github.com/LakshyaPandey3/a-companys-example-sample-ai-support-assistant-rag-ai-response-engineering-component.git

cd a-companys-example-sample-ai-support-assistant-rag-ai-response-engineering-component
```

### 2. Create a virtual environment

```powershell
python -m venv .venv
```

Activate it:

```powershell
.\.venv\Scripts\Activate.ps1
```

### 3. Install dependencies

```powershell
python -m pip install --upgrade pip

pip install -r requirements.txt
```

### 4. Configure environment variables

Create a `.env` file using the example configuration:

```powershell
Copy-Item .env.example .env
```

Configure the required credentials in `.env`:

```env
GROQ_API_KEY=your_groq_api_key

QDRANT_URL=
QDRANT_API_KEY=
```

For local development, leave the Qdrant Cloud variables blank to use local persistent Qdrant storage.

To use Qdrant Cloud, provide its cluster URL and API key.

**Never commit `.env` or expose API keys in source code.**

### 5. Start the application

```powershell
uvicorn app.main:app --reload
```

Open:

```text
http://127.0.0.1:8000
```

API documentation:

```text
http://127.0.0.1:8000/docs
```

Health check:

```text
http://127.0.0.1:8000/api/v1/health
```

---

## Knowledge Base Indexing

The indexing script processes the company PDF documents and stores their embeddings in Qdrant.

```powershell
python scripts/index_knowledge_base.py
```

The script validates the expected documents and pages, indexes the content, and verifies the resulting vector count.

**Important:** The indexing script expects an empty target collection. Do not run it against an already populated collection without understanding its validation and indexing behavior.

---

## Evaluation Reports

The project includes Markdown and JSON evaluation artifacts so that retrieval and generation results can be inspected rather than relying only on claims in this README.

### Retrieval Evaluation

- [Initial RAG retrieval evaluation](reports/rag_retrieval_evaluation.md)
- [Cloud collection retrieval evaluation](reports/rag_retrieval_evaluation_support_knowledge_base.md)
- [V2 retrieval evaluation](reports/rag_retrieval_evaluation_support_knowledge_base_v2.md)
- [V2 dense retrieval — top 5](reports/rag_retrieval_evaluation_dense_support_knowledge_base_v2_top_5.md)
- [V2 multi-query retrieval — top 5](reports/rag_retrieval_evaluation_multi_query_support_knowledge_base_v2_top_5.md)

### Generation Security Evaluation

- [Generation security evaluation](reports/generation_security_evaluation_20261202T145202Z.md)

The corresponding JSON files contain the machine-readable evaluation outputs.

---

## Engineering Considerations and Limitations

This project was developed with an emphasis on measuring system behavior and understanding trade-offs.

Some important considerations:

- Retrieval metrics do not establish generated-answer correctness.
- A high similarity score does not necessarily indicate relevant evidence.
- Unanswerable questions require calibrated abstention behavior.
- Increasing top-k can improve evidence coverage while increasing context size.
- Multi-query retrieval introduces additional query-rewriting work.
- The generation security evaluation contains six predefined cases and is not an exhaustive security assessment.
- The current knowledge base is a simulated company dataset, not a live enterprise support repository.
- Render's free service may sleep after inactivity and has limited resources.
- Qdrant Cloud free-tier availability and resource limits may change.

---

## Future Improvements

Potential areas for further engineering work include:

- Calibrated retrieval relevance thresholds.
- Improved abstention evaluation.
- Hybrid search combining dense and sparse retrieval.
- Reranking retrieved passages.
- More extensive answer-quality and faithfulness evaluation.
- Expanded adversarial security datasets.
- Retrieval latency and token-usage benchmarking.
- Monitoring and observability.
- More extensive load and concurrency testing.

---

## Repository

GitHub:

https://github.com/LakshyaPandey3/a-companys-example-sample-ai-support-assistant-rag-ai-response-engineering-component

---

## About This Project

PurpleLotus Technologies AI Support Assistant was developed as an applied AI engineering project to explore the design, implementation, evaluation, and deployment of a document-grounded support assistant.

The work covers the complete workflow—from PDF ingestion and vector indexing to retrieval experiments, LLM response generation, security evaluation, automated testing, and deployment.

The emphasis is on building a system whose behavior can be inspected and evaluated, rather than treating LLM-generated responses as automatically reliable.