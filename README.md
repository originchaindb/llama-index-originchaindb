# llama-index-originchaindb

[![CI](https://github.com/originchaindb/llama-index-originchaindb/actions/workflows/ci.yml/badge.svg)](https://github.com/originchaindb/llama-index-originchaindb/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/downloads/)

Official [LlamaIndex](https://docs.llamaindex.ai/) integration for **[OriginChainDB](https://originchaindb.com)** — unify HNSW vector kNN, Elasticsearch-compatible BM25 hybrid retrieval (Reciprocal Rank Fusion), and openCypher `PropertyGraphIndex` storage in **one database connection** (`OC_URL` + `OC_TOKEN`).

---

## Highlights

- **`OriginChainDBVectorStore` (`BasePydanticVectorStore`)**:
  - `VectorStoreQueryMode.DEFAULT`: HNSW vector kNN over `POST {OC_URL}/vector/{collection}/topk`
  - `VectorStoreQueryMode.TEXT_SEARCH`: BM25 Query DSL over `POST {OC_URL}/es/{index}/_search`
  - `VectorStoreQueryMode.HYBRID`: single-instance HNSW + BM25 Reciprocal Rank Fusion (RRF) with `alpha` weighting and zero external search clusters
  - Full LlamaIndex `MetadataFilters` translation (`EQ`, `NE`, `GT`, `GTE`, `LT`, `LTE`, `IN`, `NIN`, `CONTAINS`, `ANY`, `ALL`, `IS_EMPTY`, nested `AND`/`OR`/`NOT`) into OriginChainDB's typed filter AST and Elasticsearch Query DSL
- **`OriginChainDBPropertyGraphStore` (`PropertyGraphStore`)**:
  - Complete openCypher property graph backend (`upsert_nodes`, `upsert_relations`, `get`, `get_triplets`, `get_rel_map`, `structured_query`, `delete`) over `POST {OC_URL}/cypher`
  - Native HNSW `vector_query` support (`supports_vector_queries = True` & `supports_structured_queries = True`) so `PropertyGraphIndex` stores both graph topology and node embeddings in the same OriginChainDB instance
- **Full Sync + Async Parity**: `add`/`aadd`, `query`/`aquery`, `delete`/`adelete`, `delete_nodes`/`adelete_nodes`, `clear`/`aclear`, `upsert_nodes`/`aupsert_nodes`, `get_triplets`/`aget_triplets`, `get_rel_map`/`aget_rel_map`, `structured_query`/`astructured_query`, `vector_query`/`avector_query`.

---

## Installation

```bash
pip install llama-index-originchaindb
```

Set your OriginChainDB credentials from **Connect**:

```bash
export OC_URL="https://<your-database-address-from-connect>"
export OC_TOKEN="<your-database-access-token>"
```

---

## Usage Examples

### 1. Vector Store (`VectorStoreIndex`)

```python
from llama_index.core import Document, StorageContext, VectorStoreIndex
from llama_index.core.vector_stores import (
    FilterCondition,
    FilterOperator,
    MetadataFilter,
    MetadataFilters,
)
from llama_index_originchaindb import OriginChainDBClient, OriginChainDBVectorStore

client = OriginChainDBClient.from_env()
vector_store = OriginChainDBVectorStore(
    client=client,
    collection_name="engineering_manuals",
)

storage_context = StorageContext.from_defaults(vector_store=vector_store)
index = VectorStoreIndex.from_documents(
    [
        Document(
            text="Service Bulletin SB-409: inspect FKM O-ring on V-402 valve assembly.",
            metadata={"department": "reliability", "severity": 3},
        ),
        Document(
            text="Actuator lubrication interval is every 2,000 operating hours.",
            metadata={"department": "maintenance", "severity": 1},
        ),
    ],
    storage_context=storage_context,
)

filters = MetadataFilters(
    filters=[
        MetadataFilter(key="department", value="reliability", operator=FilterOperator.EQ),
        MetadataFilter(key="severity", value=2, operator=FilterOperator.GTE),
    ],
    condition=FilterCondition.AND,
)

retriever = index.as_retriever(similarity_top_k=3, filters=filters)
nodes = retriever.retrieve("valve O-ring inspection")
```

---

### 2. Single-Database Hybrid Search (`VectorStoreQueryMode.HYBRID`)

Because `OriginChainDBVectorStore` automatically indexes text and metadata into OriginChainDB's BM25 surface (`enable_hybrid=True` by default), switching to hybrid RRF retrieval requires one flag — no external Elasticsearch cluster or sync worker needed:

```python
from llama_index.core.vector_stores import VectorStoreQuery, VectorStoreQueryMode

# Query with VectorStoreIndex:
hybrid_retriever = index.as_retriever(
    vector_store_query_mode=VectorStoreQueryMode.HYBRID,
    similarity_top_k=5,
    alpha=0.5,  # 0.0 = pure BM25, 1.0 = pure HNSW vector, 0.5 = balanced RRF
)
hybrid_nodes = hybrid_retriever.retrieve("SB-409 FKM seal")

# Or call vector_store.query(...) directly:
result = vector_store.query(
    VectorStoreQuery(
        query_str="SB-409",
        query_embedding=[0.12, 0.84, ...],
        mode=VectorStoreQueryMode.HYBRID,
        similarity_top_k=5,
        alpha=0.5,
    )
)
```

---

### 3. Knowledge Graph & GraphRAG (`OriginChainDBPropertyGraphStore` / `PropertyGraphIndex`)

```python
from llama_index.core import Document, PropertyGraphIndex
from llama_index.core.graph_stores.types import EntityNode, Relation
from llama_index_originchaindb import OriginChainDBClient, OriginChainDBPropertyGraphStore

client = OriginChainDBClient.from_env()
graph_store = OriginChainDBPropertyGraphStore(
    client=client,
    vector_collection="engineering_kg_nodes",
)

# Direct entity & relationship upsert
bulletin = EntityNode(
    name="SB-409",
    label="Bulletin",
    properties={"department": "reliability"},
    embedding=[0.9, 0.2, 0.1, 0.4],
)
seal_kit = EntityNode(
    name="SK-402-FKM",
    label="Part",
    properties={"material": "FKM"},
    embedding=[0.85, 0.25, 0.12, 0.38],
)
graph_store.upsert_nodes([bulletin, seal_kit])
graph_store.upsert_relations(
    [
        Relation(
            label="REQUIRES_PART",
            source_id=bulletin.id,
            target_id=seal_kit.id,
            properties={"qty": 1},
        )
    ]
)

# Multi-hop traversal & structured Cypher queries
triplets = graph_store.get_rel_map([bulletin], depth=2, limit=10)
rows = graph_store.structured_query(
    "MATCH (b:Bulletin {name: $name})-[:REQUIRES_PART]->(p:Part) RETURN p.name AS part",
    param_map={"name": "SB-409"},
)

# Plug directly into LlamaIndex PropertyGraphIndex
pg_index = PropertyGraphIndex.from_existing(
    property_graph_store=graph_store,
)
```

---

## Development & Testing

All unit tests run deterministically offline via `httpx.MockTransport`:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
ruff check llama_index_originchaindb tests
pytest -v
python -m build
```

## Architecture Guides & Interactive Simulators

- **Hybrid BM25 + Vector + Graph RAG Guide:** [Architecting hybrid RAG: combining BM25, HNSW vectors, SQL filters and Cypher graphs](https://blogs.originchaindb.com/hybrid-bm25-vector-sql-and-graph-rag-architecture/)
- **Graph + Relational OLTP Guide:** [Unifying graph traversals and relational OLTP: running Bolt, OpenCypher and SQL together](https://blogs.originchaindb.com/unifying-graph-databases-and-relational-oltp-for-ai/)
- **Interactive Recall & Sync-Drift Simulator:** [Four stitched databases vs. one unified multimodal engine](https://blogs.originchaindb.com/four-databases-vs-unified-multimodal-simulator/)
- **Zero-Signup Browser Playground:** [Try Hybrid RRF & OpenCypher live](https://originchaindb.com/playground/?preset=hybrid-rrf&src=github-llamaindex)

## License

MIT — see [LICENSE](LICENSE).
