# Changelog

High-level summary of notable changes. See [`docs/`](docs/) for current
design and behavior.

## 2026-12

- Fail-closed document governance: owner tenant, roles and classification
  are recorded on first ingestion and changed only through an audited script.
- Stronger ingestion coordination for concurrent uploads, graph projection
  and scheduled scans.
- Agent write actions on support cases require explicit per-request
  authorization; otherwise the agent proposes the action instead.

## 2026-11

- Freshness lifecycle: document version scope, dataset-scoped retrieval,
  ingestion deletion guards and an opt-in scheduled directory scan.
- Agent prompt, tool and evaluation contracts.
- Correctness fixes across GraphRAG routing, distributed-state worker
  capacity and ontology helpers.

## 2026-10

- Context Engineering: token-budget-aware context assembly with
  deduplication, compression, prioritization and ordering.
- Knowledge Graph and GraphRAG backed by Neo4j, plus an ontology and
  semantic layer (RDF/RDFS/OWL/SHACL/SPARQL).
- Security: hosted-reranker and judge egress gating, ingestion tenant
  ownership checks, graph relationship access control.
- Evaluation reproducibility and metric-correctness improvements.
- Deterministic retrieval ordering, thread-safe token accounting and SSE
  disconnect handling.
- Updated architecture diagrams and documentation.

## 2026-09

- Deterministic CI evaluation gates.
- Reliability fixes for ingestion integrity, API limits, agent/MCP
  behavior and observability.

## Earlier

- Config-driven RAG core: pluggable loaders, chunkers, embedders,
  pgvector store with dense and hybrid search, rerankers and Ollama
  generation.
- Multimodal and layout-aware ingestion with a local vision provider.
- JWT authentication, tenant/role authorization, freshness and trust
  filtering, field-level redaction and rate limiting.
- Agentic RAG, MCP server and client integration, observability, web UI,
  user feedback loop, containerized deployment and MkDocs site.
