# HDLR-RAG

## Hierarchical Dual-Path Evidence Retrieval and Lexically Enhanced Learning to Rank for Agricultural Question Answering

本仓库给出论文方法 **HDLR-RAG** 的研究实现，面向农业文献中的细粒度证据定位与可追溯问答。方法将六层知识组织、层级双路径证据检索、知识图谱关联上下文重排、生成前证据稽核与定向补检、以及可追溯回答生成组织在同一检索增强问答流程中，并提供本地 Web 验证界面。

代码实现中，`R13` 对应层级双路径候选检索配置，`QCR-3` 对应三信号学习排序器，`F3` 对应复合词法特征，`CE` 对应交叉编码器语义相关性分数。

## Abstract

Agricultural literature often expresses experimental findings across different granularities: concise evidence units carry fine-grained facts, whereas text chunks and section paths preserve the surrounding experimental conditions. Single-granularity retrieval therefore struggles to balance candidate coverage and contextual integrity under a limited candidate budget. HDLR-RAG addresses this problem with two complementary components. First, a hierarchical dual-path retrieval module discovers candidates through direct evidence retrieval and section-guided retrieval, fuses them by evidence-unit identifiers, and aggregates them to text chunks. Second, a lexically enhanced learning-to-rank module constructs knowledge-graph-linked contexts for candidate chunks and combines the initial retrieval prior, cross-encoder semantic relevance, and composite lexical features in an XGBoost ranking model. Pre-generation evidence auditing, optional targeted supplementary retrieval, and traceable answer generation are retained as downstream procedures. Experiments are reported on the SCRQA-1000 dataset and on QASPER-1000, HotpotQA, and 2WikiMultiHopQA.

## 1. Method

### 1.1 Hierarchical knowledge organization

The knowledge base is organized into six linked levels:

```text
Document -> Section -> Chunk -> Keypoint -> Evidence -> Fact
```

- **Document** records bibliographic metadata and source identity.
- **Section** retains the document structure and section path.
- **Chunk** preserves the original local context.
- **Keypoint** connects a chunk to its central statements and evidence units.
- **Evidence** stores fine-grained statements that can independently support an answer.
- **Fact** stores normalized entities, relations, and agricultural conditions linked back to evidence and chunks.

Stable identifiers and source mappings allow every retrieved candidate to be traced back to its original document, section, chunk, evidence unit, and page metadata.

### 1.2 Hierarchical dual-path evidence retrieval (R13)

Given a question, R13 retrieves candidate evidence through two complementary routes:

1. **Direct evidence retrieval**: approximate nearest-neighbor search on the evidence-unit vector index to capture concise and self-contained facts.
2. **Section-guided retrieval**: approximate nearest-neighbor search on the chunk vector index, followed by section anchoring and evidence recovery through the section, keypoint, and evidence hierarchy.

Candidates from both routes are deduplicated by evidence UID. When multiple candidate evidence units map to the same chunk, the highest-scoring evidence unit represents the chunk and provides its initial retrieval score. The fixed web configuration uses:

```text
KG_VECTOR_ROUTES=direct,section
KG_VECTOR_VARIANTS=full
KG_VECTOR_CONSENSUS=0
KG_VECTOR_SLOT_RERANK=0
KG_VECTOR_CONDITION_MODE=off
KG_FUSION_MODE=simple_rrf
```

R13 forms the initial Top-10 chunk candidate pool and is the retrieval prior for the subsequent reranking stage.

### 1.3 KG-linked contextual reranking (QCR-3)

QCR-3 performs learning-to-rank on the fixed R13 candidate pool. For each candidate chunk, a KG-linked context is constructed from:

- the document title and section path;
- the original chunk content;
- structured facts linked to the chunk, including subject, predicate, object, supporting evidence text, and qualifiers.

The reranker uses three normalized features:

| Feature | Description |
| --- | --- |
| `r13_minmax` | Min-max normalized R13 initial retrieval score |
| `ce_minmax` | Min-max normalized cross-encoder semantic relevance over the KG-linked context |
| `f3_context` | Composite lexical score computed over the KG-linked context |

The composite lexical score `F3` consists of BM25, IDF-weighted term coverage, and phrase coverage. The three features are fed into an XGBoost ranking model (`rank:ndcg`) with five seed models whose predictions are averaged. The frozen training script reproduces a document-grouped five-fold out-of-fold protocol and verifies the expected validation metrics before exporting the production ensemble.

If the QCR-3 model directory or the cross-encoder model is unavailable, the web entry falls back to the R13 fusion ordering.

### 1.4 Pre-generation evidence audit and targeted supplementary retrieval

The retrieval pipeline separates ranking from evidence-use auditing. Candidate evidence is classified into `keep`, `soft_keep`, and `drop`, after which evidence sufficiency is assessed. The general pipeline supports one targeted supplementary retrieval when the audit identifies an evidence gap; the returned candidates are merged and re-audited before answer generation. In the fixed web entry, secondary retrieval is disabled by default so that the online interface evaluates the same frozen Top-10 candidate pool used in the main retrieval experiments.

### 1.5 Traceable answer generation

Answer generation receives the audited evidence, chunk content, structured facts, and source positions. The generated response is expected to cite valid candidate evidence and to state the applicable scope when regional, temporal, or treatment conditions are not fully covered. Evidence source identifiers remain available for traceability to the original document and page.

## 2. Data and Evaluation Protocol

### 2.1 SCRQA-1000

SCRQA contains 1,000 questions constructed from 30 southern corn rust documents, with 342 retrievable text chunks. Each question retains target evidence identifiers and their source mappings. Candidate text chunks containing at least one target evidence unit are treated as relevant, while other evidence units in the same chunk are not automatically treated as target evidence.

Retrieval and ranking are evaluated at the text-chunk level. The main ranking evaluation uses the fixed R13 Top-10 candidate pool and reports pooled predictions from document-grouped five-fold out-of-fold models.

### 2.2 Cross-domain evaluation

Cross-domain retrieval experiments use 1,000 questions from each of the following datasets:

| Dataset | Focus |
| --- | --- |
| QASPER-1000 | Evidence localization and question answering over long scientific documents |
| HotpotQA | Multi-hop reasoning across documents |
| 2WikiMultiHopQA | Integrating evidence through cross-document relation chains |

The maximum candidate budget is set to 10 text chunks for all compared methods.

### 2.3 Metrics

Retrieval and ranking performance is reported with:

```text
Hit@1, Hit@3, Hit@5, Hit@10,
MRR@10, Recall@5, Recall@10,
nDCG@5, nDCG@10
```

### 2.4 Reported results on SCRQA-1000

The following results correspond to the final HDLR-RAG configuration (`R13 + CE + F3`, implementation identifier `QCR-3`) under the frozen document-grouped five-fold out-of-fold protocol:

| Method | Hit@1 | Hit@5 | Hit@10 | MRR@10 | Recall@10 | nDCG@10 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| HDLR-RAG (QCR-3) | 85.10 | 91.80 | 92.20 | 88.12 | 89.08 | 86.40 |

These values are the results reported in the accompanying manuscript and are also checked against the frozen validation targets in `scripts/21_train_qcr3_production.py`.

## 3. Repository Structure

```text
webapp/                          FastAPI service and browser interface
online/agentic_retrieval/        Query planning, R13 retrieval, QCR-3 reranking,
                                 evidence auditing, and answer synthesis
  views/step_03_vector_view.py   Direct + section-guided vector retrieval
  qcr3.py                        KG-linked context, F3 features, and XGBoost reranker
  step_07_auditor.py             Keep / soft_keep / drop evidence auditing
  step_09_pipeline.py            Retrieval and answer-generation pipeline
kg_clean/                        Configuration, embedding, LLM client, and parsing utilities
scripts/                         Offline knowledge construction, index import,
                                 incremental update, and QCR-3 training
configs/                         Sanitized runtime configuration templates
docs/                            Retrieval, publication, incremental import, and graph notes
tests/                           Unit and interface tests
```

## 4. Reproduction

### 4.1 Environment

- Python 3.10 or later (Python 3.12 verified)
- FastAPI, Uvicorn, NumPy, SciPy, scikit-learn, XGBoost
- PyTorch and Transformers for BGE-M3 and the cross-encoder
- Milvus or Milvus Lite
- Neo4j (only for historical graph-based retrieval views and offline graph import; R13 online retrieval does not depend on Neo4j)

Install dependencies:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

### 4.2 Configuration

Copy the template and provide local paths and service endpoints:

```bash
cp configs/runtime.env.example .env
```

The main configuration groups are:

| Variable | Purpose |
| --- | --- |
| `WEB_KB_DATASET_DIR` | Read-only knowledge-base directory containing `01_documents.json`, `03_structure.json`, `04_chunks.jsonl`, `05_keypoints.jsonl`, `06_evidence.jsonl`, and `11_facts.jsonl` |
| `WEB_KB_IMPORT_DIR`, `WEB_KB_RELEASE_ROOT` | Incremental import registry, drafts, and release directories |
| `KG_MILVUS_URI`, `KG_MILVUS_COLLECTION` | Vector store path and collection name |
| `KG_BGE_MODEL_PATH`, `WEB_BGE_HEALTH_URL` | BGE model path and embedding-service health endpoint |
| `KG_QCR3_ENABLED`, `KG_QCR3_MODEL_DIR` | QCR-3 switch and model directory |
| `KG_QCR3_CE_MODEL_PATH` | Cross-encoder model directory |
| `KG_API_URL`, `KG_API_KEY`, `KG_MODEL` | OpenAI-compatible answer-generation endpoint |
| `WEATHER_MODE` | `live` or `replay` weather context |
| `WEB_SESSION_SECRET` | Session-signing secret for the local web interface |

Real credentials must remain in the local `.env` file or deployment environment and must not be committed.

### 4.3 Offline knowledge construction and indexing

The offline pipeline is organized as follows:

1. `scripts/01_register_documents.py` – document registration and identifier assignment.
2. `scripts/02_judge_title_levels.py` to `scripts/11_build_facts.py` – structure parsing, chunking, keypoint/evidence extraction, HAC normalization, and fact construction.
3. `scripts/12_build_vector_inputs.py` to `scripts/14_import_vector_items_to_milvus.py` – vector-input construction and Milvus import.
4. `scripts/16_build_evidence_page_map.py` to `scripts/18_sync_page_metadata_milvus.py` – page metadata backfill and synchronization.
5. `scripts/19_incremental_import_worker.py` and `scripts/20_incremental_normalize.py` – incremental import and normalization workflow.
6. `scripts/21_train_qcr3_production.py` – QCR-3 training and production ensemble export.

The repository excludes raw PDFs, SCRQA data, vector/graph databases, and model weights. Those artifacts must be prepared locally with the scripts above or provided by the deployment environment.

### 4.4 Training QCR-3

QCR-3 training uses a frozen manifest, the knowledge-base directory, and cached CE scores:

```bash
python scripts/21_train_qcr3_production.py \
  --manifest /path/to/rerank_manifest.jsonl \
  --dataset-dir /path/to/knowledge_base \
  --ce-scores /path/to/ce_scores.jsonl \
  --output-dir runtime/models/qcr3_v1_2_m3
```

Use `--skip-oof` only when the frozen out-of-fold verification is not required.

### 4.5 Running the web interface

After the vector store, embedding service, optional QCR-3 model, and LLM endpoint are configured:

```bash
bash run_webapp.sh
```

or:

```bash
python -m uvicorn webapp.server:app --host 0.0.0.0 --port 8090 --workers 1
```

The local interface is available at `http://127.0.0.1:8090/`, and the readiness endpoint is `/api/health`.

### 4.6 Tests

```bash
python -m py_compile webapp/server.py \
  online/agentic_retrieval/step_09_pipeline.py \
  online/agentic_retrieval/views/step_03_vector_view.py
node --check webapp/static/app.js
python -m unittest discover -s tests -v
```

## 5. Data and Artifact Availability

This repository provides source code, configuration templates, and documentation. It does not include:

- raw agricultural papers, PDFs, SCRQA question-answer data, or gold evidence annotations;
- knowledge-base JSONL snapshots, Milvus/Neo4j databases, or index files;
- BGE-M3, cross-encoder, or QCR-3 model weights;
- runtime logs, caches, import artifacts, or experimental outputs;
- API keys, database credentials, weather-service credentials, or session secrets.

## 6. Citation

If this repository or the HDLR-RAG method is used in academic work, please cite the corresponding manuscript:

> HDLR-RAG: An Agricultural Knowledge Question Answering Method Integrating Hierarchical Dual Path Evidence Retrieval and Lexical Enhancement Learning Sorting.
