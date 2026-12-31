"""Comprehensive offline test suite for llama-index-originchaindb using httpx.MockTransport."""

from __future__ import annotations

import json
from typing import Any

import httpx
import pytest
from llama_index.core.graph_stores.types import ChunkNode, EntityNode, Relation
from llama_index.core.schema import NodeRelationship, RelatedNodeInfo, TextNode
from llama_index.core.vector_stores.types import (
    FilterCondition,
    FilterOperator,
    MetadataFilter,
    MetadataFilters,
    VectorStoreQuery,
    VectorStoreQueryMode,
)

from llama_index_originchaindb import (
    OriginChainDBClient,
    OriginChainDBError,
    OriginChainDBPropertyGraphStore,
    OriginChainDBVectorStore,
    translate_metadata_filters,
    translate_metadata_filters_to_es,
)

TEST_URL = "https://db.originchaindb.test/v1/tenants/demo"
TEST_TOKEN = "oc_pat_llamaindex_test_token"


class FakeOriginChainDBBackend:
    """In-memory mock of OriginChainDB v1 doors (/vector/*, /es/*, /cypher, /schemas)."""

    def __init__(self) -> None:
        self.vectors: dict[str, dict[str, dict[str, Any]]] = {}
        self.es_docs: dict[str, dict[str, dict[str, Any]]] = {}
        self.kg_nodes: dict[str, dict[str, Any]] = {}
        self.kg_edges: list[dict[str, Any]] = []
        self.requests: list[tuple[str, str, Any]] = []

    def handle(self, request: httpx.Request) -> httpx.Response:
        raw_bytes = request.read()
        ctype = request.headers.get("content-type", "")
        if "application/x-ndjson" in ctype or not raw_bytes:
            body: Any = raw_bytes.decode("utf-8") if raw_bytes else None
        else:
            body = json.loads(raw_bytes.decode("utf-8"))

        path = request.url.path
        self.requests.append((request.method, path, body))

        if request.headers.get("authorization") != f"Bearer {TEST_TOKEN}":
            return httpx.Response(401, json={"code": "unauthorized", "message": "Bad token"})

        prefix = "/v1/tenants/demo/"
        assert path.startswith(prefix), f"Unexpected path {path}"
        door = path[len(prefix) :]

        # Vector endpoints
        if door.startswith("vector/"):
            parts = door.split("/")
            collection = parts[1]
            op = parts[2]
            vstore = self.vectors.setdefault(collection, {})

            if op == "ids" and request.method == "GET":
                return httpx.Response(200, json=sorted(vstore.keys()))

            if op == "put_bulk" and request.method == "POST":
                for item in body["vectors"]:
                    vstore[item["id"]] = {
                        "id": item["id"],
                        "embedding": item["embedding"],
                        "metadata": dict(item.get("metadata") or {}),
                    }
                return httpx.Response(
                    200,
                    json={"inserted": len(body["vectors"]), "elapsed_ms": 1},
                )

            if op == "delete-bulk" and request.method == "POST":
                deleted = 0
                missing = 0
                for vid in body["ids"]:
                    if vid in vstore:
                        del vstore[vid]
                        deleted += 1
                    else:
                        missing += 1
                return httpx.Response(
                    200,
                    json={"deleted_count": deleted, "missing_count": missing},
                )

            if op == "topk" and request.method == "POST":
                assert not ("filter" in body and "filter_expr" in body)
                qvec = body["query"]
                eq_filter = body.get("filter")
                filter_expr = body.get("filter_expr")
                hits: list[dict[str, Any]] = []
                for vid, rec in vstore.items():
                    meta = rec["metadata"]
                    if eq_filter and not all(meta.get(k) == v for k, v in eq_filter.items()):
                        continue
                    if filter_expr and not _eval_typed_expr(meta, filter_expr):
                        continue
                    score = sum(a * b for a, b in zip(qvec, rec["embedding"], strict=True))
                    hits.append({"id": vid, "score": round(score, 6), "metadata": dict(meta)})
                hits.sort(key=lambda h: (-h["score"], h["id"]))
                return httpx.Response(200, json=hits[: body["k"]])

        # Elasticsearch-compatible BM25 endpoints (/es/{index}/*)
        if door.startswith("es/"):
            parts = door.split("/")
            index = parts[1]
            if len(parts) == 2 and request.method == "DELETE":
                self.es_docs.pop(index, None)
                return httpx.Response(200, json={"acknowledged": True})

            action = parts[2]
            estore = self.es_docs.setdefault(index, {})

            if action == "_bulk" and request.method == "POST":
                lines = [ln for ln in str(body).splitlines() if ln.strip()]
                idx = 0
                items = []
                while idx < len(lines):
                    cmd = json.loads(lines[idx])
                    if "index" in cmd:
                        did = cmd["index"]["_id"]
                        estore[did] = json.loads(lines[idx + 1])
                        items.append({"index": {"_id": did, "status": 201}})
                        idx += 2
                    elif "delete" in cmd:
                        did = cmd["delete"]["_id"]
                        estore.pop(did, None)
                        items.append({"delete": {"_id": did, "status": 200}})
                        idx += 1
                    else:
                        idx += 1
                return httpx.Response(200, json={"errors": False, "items": items})

            if action == "_search" and request.method == "POST":
                q = body.get("query", {})
                size = int(body.get("size", 10))
                hits = []
                for did, src in estore.items():
                    ok, score = _eval_es_query(src, q)
                    if ok:
                        hits.append({"_id": did, "_score": score, "_source": dict(src)})
                hits.sort(key=lambda h: (-h["_score"], h["_id"]))
                return httpx.Response(
                    200,
                    json={"hits": {"total": {"value": len(hits)}, "hits": hits[:size]}},
                )

        # Cypher endpoint (/cypher)
        if door == "cypher" and request.method == "POST":
            return httpx.Response(200, json=self._exec_mock_cypher(body))

        return httpx.Response(404, json={"code": "not_found", "message": door})

    def _exec_mock_cypher(self, payload: dict[str, Any]) -> dict[str, Any]:
        cypher = payload["cypher"]
        params = payload.get("params") or {}

        # Upsert node
        if cypher.startswith("MERGE (n:__KGNode__:"):
            nid = params["id"]
            props = json.loads(params["props_json"])
            self.kg_nodes[nid] = {
                "id": nid,
                "name": params["name"],
                "label": params["label"],
                "text": params["text"],
                "node_kind": params["node_kind"],
                "props_json": params["props_json"],
                "props": props,
            }
            return {"kind": "merge", "rows_inserted": 1}

        # Upsert relation
        if cypher.startswith("MERGE (s:__KGNode__ {id: $source_id})"):
            src_id = params["source_id"]
            dst_id = params["target_id"]
            self.kg_nodes.setdefault(
                src_id,
                {
                    "id": src_id,
                    "name": src_id,
                    "label": "entity",
                    "text": "",
                    "node_kind": "entity",
                    "props_json": "{}",
                    "props": {},
                },
            )
            self.kg_nodes.setdefault(
                dst_id,
                {
                    "id": dst_id,
                    "name": dst_id,
                    "label": "entity",
                    "text": "",
                    "node_kind": "entity",
                    "props_json": "{}",
                    "props": {},
                },
            )
            rel_label = params["rel_label"]
            self.kg_edges = [
                e
                for e in self.kg_edges
                if not (
                    e["src_id"] == src_id
                    and e["dst_id"] == dst_id
                    and e["rel_label"] == rel_label
                )
            ]
            self.kg_edges.append(
                {
                    "src_id": src_id,
                    "dst_id": dst_id,
                    "rel_label": rel_label,
                    "rel_props": params["props_json"],
                    "props": json.loads(params["props_json"]),
                }
            )
            return {"kind": "merge", "rows_inserted": 1}

        # Schema introspection
        if "RETURN DISTINCT n.label AS label" in cypher:
            labels = sorted({n["label"] for n in self.kg_nodes.values()})
            return {"kind": "select", "rows": [{"label": lbl} for lbl in labels]}

        if "RETURN DISTINCT s.label AS source" in cypher:
            seen = []
            for edge in self.kg_edges:
                s = self.kg_nodes.get(edge["src_id"], {}).get("label", "entity")
                t = self.kg_nodes.get(edge["dst_id"], {}).get("label", "entity")
                row = {"source": s, "relation": edge["rel_label"], "target": t}
                if row not in seen:
                    seen.append(row)
            return {"kind": "select", "rows": seen}

        # Delete relations
        if cypher.startswith("MATCH ()-[r]->()"):
            rnames = set(params.get("relation_names", []))
            before = len(self.kg_edges)
            self.kg_edges = [e for e in self.kg_edges if e["rel_label"] not in rnames]
            return {"kind": "delete", "rows_deleted": before - len(self.kg_edges)}

        # Detach delete nodes
        if "DETACH DELETE n" in cypher:
            to_delete: set[str] = set()
            for nid, node in self.kg_nodes.items():
                if "ids" in params and nid not in params["ids"]:
                    continue
                if "entity_names" in params and node["name"] not in params["entity_names"]:
                    continue
                prop_ok = True
                for pk, pv in params.items():
                    if pk.startswith("prop_"):
                        if pv not in node["props"].values():
                            prop_ok = False
                if prop_ok:
                    to_delete.add(nid)
            for nid in to_delete:
                self.kg_nodes.pop(nid, None)
            self.kg_edges = [
                e
                for e in self.kg_edges
                if e["src_id"] not in to_delete and e["dst_id"] not in to_delete
            ]
            return {"kind": "delete", "rows_deleted": len(to_delete)}

        # Get triplets
        if "MATCH (s:__KGNode__)-[r]->(t:__KGNode__)" in cypher:
            rows = []
            for edge in self.kg_edges:
                s = self.kg_nodes.get(edge["src_id"])
                t = self.kg_nodes.get(edge["dst_id"])
                if not s or not t:
                    continue
                if "entity_names" in params:
                    enames = set(params["entity_names"])
                    if s["name"] not in enames and t["name"] not in enames:
                        continue
                if "relation_names" in params:
                    rnames = set(params["relation_names"])
                    if edge["rel_label"] not in rnames:
                        continue
                if "ids" in params:
                    id_set = set(params["ids"])
                    if s["id"] not in id_set and t["id"] not in id_set:
                        continue
                if any(k.startswith("prop_") for k in params):
                    pvals = [v for k, v in params.items() if k.startswith("prop_")]
                    combined_vals = (
                        list(s["props"].values())
                        + list(t["props"].values())
                        + list(edge["props"].values())
                    )
                    if not all(pv in combined_vals for pv in pvals):
                        continue
                rows.append(
                    {
                        "src_id": s["id"],
                        "src_name": s["name"],
                        "src_label": s["label"],
                        "src_text": s["text"],
                        "src_kind": s["node_kind"],
                        "src_props": s["props_json"],
                        "rel_label": edge["rel_label"],
                        "rel_props": edge["rel_props"],
                        "dst_id": t["id"],
                        "dst_name": t["name"],
                        "dst_label": t["label"],
                        "dst_text": t["text"],
                        "dst_kind": t["node_kind"],
                        "dst_props": t["props_json"],
                    }
                )
            return {"kind": "select", "rows": rows}

        # Get nodes
        if cypher.startswith("MATCH (n:__KGNode__)"):
            rows = []
            for nid, node in self.kg_nodes.items():
                if "ids" in params and nid not in params["ids"]:
                    continue
                prop_ok = True
                for k, v in params.items():
                    if k.startswith("prop_") and v not in node["props"].values():
                        prop_ok = False
                if not prop_ok:
                    continue
                rows.append(
                    {
                        "id": node["id"],
                        "name": node["name"],
                        "label": node["label"],
                        "text": node["text"],
                        "node_kind": node["node_kind"],
                        "props_json": node["props_json"],
                    }
                )
            return {"kind": "select", "rows": rows}

        # Custom structured_query
        return {
            "kind": "select",
            "rows": [{"custom": True, "echo_params": params}],
        }


def _eval_typed_expr(meta: dict[str, Any], expr: dict[str, Any]) -> bool:
    if "$and" in expr:
        return all(_eval_typed_expr(meta, c) for c in expr["$and"])
    if "$or" in expr:
        return any(_eval_typed_expr(meta, c) for c in expr["$or"])
    if "$not" in expr:
        return not _eval_typed_expr(meta, expr["$not"])
    for field, cond in expr.items():
        actual = meta.get(field)
        if not isinstance(cond, dict):
            continue
        for op, operand in cond.items():
            if op == "$eq":
                if isinstance(actual, list):
                    if operand not in actual:
                        return False
                elif actual != operand:
                    return False
            elif op == "$ne" and (actual is None or actual == operand):
                return False
            elif op == "$gt" and (actual is None or actual <= operand):
                return False
            elif op == "$gte" and (actual is None or actual < operand):
                return False
            elif op == "$lt" and (actual is None or actual >= operand):
                return False
            elif op == "$lte" and (actual is None or actual > operand):
                return False
            elif op == "$in":
                if isinstance(actual, list):
                    if not any(item in operand for item in actual):
                        return False
                elif actual not in operand:
                    return False
            elif op == "$nin" and (actual is None or actual in operand):
                return False
            elif op == "$exists":
                present = field in meta and meta[field] is not None
                if present != bool(operand):
                    return False
    return True


def _eval_es_query(source: dict[str, Any], query: dict[str, Any]) -> tuple[bool, float]:
    if "match_all" in query:
        return True, 1.0
    if "term" in query:
        for k, v in query["term"].items():
            actual = source.get(k)
            if isinstance(actual, list):
                return (v in actual, 1.0)
            return (actual == v, 1.0)
    if "terms" in query:
        for k, vals in query["terms"].items():
            actual = source.get(k)
            if isinstance(actual, list):
                return (any(a in vals for a in actual), 1.0)
            return (actual in vals, 1.0)
    if "range" in query:
        for k, bounds in query["range"].items():
            val = source.get(k)
            if val is None:
                return False, 0.0
            if "gt" in bounds and not (val > bounds["gt"]):
                return False, 0.0
            if "gte" in bounds and not (val >= bounds["gte"]):
                return False, 0.0
            if "lt" in bounds and not (val < bounds["lt"]):
                return False, 0.0
            if "lte" in bounds and not (val <= bounds["lte"]):
                return False, 0.0
        return True, 1.0
    if "exists" in query:
        fld = query["exists"]["field"]
        return (fld in source and source[fld] is not None, 1.0)
    if "match" in query:
        for k, spec in query["match"].items():
            qstr = spec["query"] if isinstance(spec, dict) else str(spec)
            tokens = qstr.lower().split()
            hay = str(source.get(k, "")).lower()
            matched = sum(1 for t in tokens if t in hay)
            return (matched > 0, float(matched) * 2.0)
    if "bool" in query:
        b = query["bool"]
        score = 1.0
        for m in b.get("must", []):
            ok, sc = _eval_es_query(source, m)
            if not ok:
                return False, 0.0
            score += sc
        for f in b.get("filter", []):
            ok, _ = _eval_es_query(source, f)
            if not ok:
                return False, 0.0
        for mn in b.get("must_not", []):
            ok, _ = _eval_es_query(source, mn)
            if ok:
                return False, 0.0
        if "should" in b:
            matched_should = [
                _eval_es_query(source, s) for s in b["should"]
            ]
            if not any(ok for ok, _ in matched_should):
                return False, 0.0
        return True, score
    return True, 1.0


@pytest.fixture()
def backend() -> FakeOriginChainDBBackend:
    return FakeOriginChainDBBackend()


@pytest.fixture()
def client(backend: FakeOriginChainDBBackend) -> OriginChainDBClient:
    transport = httpx.MockTransport(backend.handle)
    return OriginChainDBClient(
        url=TEST_URL,
        token=TEST_TOKEN,
        transport=transport,
        async_transport=transport,
    )


def _sample_nodes() -> list[TextNode]:
    n1 = TextNode(
        id_="node-sb-409",
        text="Service Bulletin SB-409: inspect FKM O-ring on V-402 valve.",
        metadata={"department": "reliability", "severity": 3, "tags": ["valve", "fkm"]},
        embedding=[0.9, 0.2, 0.1, 0.0],
        relationships={NodeRelationship.SOURCE: RelatedNodeInfo(node_id="doc-alpha")},
    )
    n2 = TextNode(
        id_="node-valve-gen",
        text="General valve assembly overview and torque chart.",
        metadata={"department": "reliability", "severity": 2, "tags": ["valve"]},
        embedding=[0.95, 0.15, 0.05, 0.0],
        relationships={NodeRelationship.SOURCE: RelatedNodeInfo(node_id="doc-beta")},
    )
    n3 = TextNode(
        id_="node-pump-101",
        text="Centrifugal pump bearing lubrication schedule.",
        metadata={"department": "maintenance", "severity": 1, "tags": ["pump"]},
        embedding=[0.1, 0.1, 0.9, 0.2],
        relationships={NodeRelationship.SOURCE: RelatedNodeInfo(node_id="doc-gamma")},
    )
    return [n1, n2, n3]


def test_metadata_filters_translation_eq_and_typed_ast() -> None:
    # Simple AND of EQ scalars -> fast-path legacy_eq_map (`filter`)
    simple = MetadataFilters(
        filters=[
            MetadataFilter(key="department", value="reliability", operator=FilterOperator.EQ),
            MetadataFilter(key="tier", value=1, operator=FilterOperator.EQ),
        ]
    )
    eq_map, expr = translate_metadata_filters(simple)
    assert eq_map == {"department": "reliability", "tier": 1}
    assert expr is None

    # Complex nested OR / GTE / IN / NOT -> typed_v1 (`filter_expr`)
    nested = MetadataFilters(
        filters=[
            MetadataFilter(key="severity", value=2, operator=FilterOperator.GTE),
            MetadataFilters(
                filters=[
                    MetadataFilter(
                        key="department",
                        value=["reliability", "safety"],
                        operator=FilterOperator.IN,
                    ),
                    MetadataFilter(key="archived", value=None, operator=FilterOperator.IS_EMPTY),
                ],
                condition=FilterCondition.OR,
            ),
        ],
        condition=FilterCondition.AND,
    )
    eq_map2, expr2 = translate_metadata_filters(nested)
    assert eq_map2 is None
    assert expr2 == {
        "$and": [
            {"severity": {"$gte": 2}},
            {
                "$or": [
                    {"department": {"$in": ["reliability", "safety"]}},
                    {"archived": {"$exists": False}},
                ]
            },
        ]
    }

    es_dsl = translate_metadata_filters_to_es(nested)
    assert es_dsl is not None
    assert "bool" in es_dsl


def test_vector_store_add_and_default_knn_query(client: OriginChainDBClient) -> None:
    store = OriginChainDBVectorStore(client=client, collection_name="manuals")
    assert store.stores_text is True
    assert store.client is client

    ids = store.add(_sample_nodes())
    assert ids == ["node-sb-409", "node-valve-gen", "node-pump-101"]

    res = store.query(
        VectorStoreQuery(
            query_embedding=[0.96, 0.1, 0.0, 0.0],
            similarity_top_k=2,
            mode=VectorStoreQueryMode.DEFAULT,
        )
    )
    assert res.ids == ["node-valve-gen", "node-sb-409"]
    assert res.nodes is not None
    assert "General valve assembly" in res.nodes[0].get_content()


def test_vector_store_hybrid_rrf_promotes_exact_code_match(
    client: OriginChainDBClient,
) -> None:
    store = OriginChainDBVectorStore(client=client, collection_name="hybrid_manuals")
    store.add(_sample_nodes())

    # Pure vector puts node-valve-gen slightly ahead on [0.96, 0.1, 0.0, 0.0],
    # whereas HYBRID RRF fuses BM25 hit on "SB-409" so node-sb-409 wins #1!
    hybrid_res = store.query(
        VectorStoreQuery(
            query_str="SB-409",
            query_embedding=[0.96, 0.1, 0.0, 0.0],
            similarity_top_k=2,
            mode=VectorStoreQueryMode.HYBRID,
            alpha=0.5,
        )
    )
    assert hybrid_res.ids is not None
    assert hybrid_res.ids[0] == "node-sb-409"
    assert hybrid_res.similarities is not None
    assert hybrid_res.similarities[0] > hybrid_res.similarities[1]


def test_vector_store_text_search_and_metadata_filters(
    client: OriginChainDBClient,
) -> None:
    store = OriginChainDBVectorStore(client=client, collection_name="text_manuals")
    store.add(_sample_nodes())

    # BM25 TEXT_SEARCH mode
    bm25_res = store.query(
        VectorStoreQuery(
            query_str="SB-409 FKM",
            similarity_top_k=2,
            mode=VectorStoreQueryMode.TEXT_SEARCH,
        )
    )
    assert bm25_res.ids == ["node-sb-409"]

    # Filtered vector query with GTE + CONTAINS
    filters = MetadataFilters(
        filters=[
            MetadataFilter(key="severity", value=3, operator=FilterOperator.GTE),
            MetadataFilter(key="tags", value="fkm", operator=FilterOperator.CONTAINS),
        ]
    )
    filtered_res = store.query(
        VectorStoreQuery(
            query_embedding=[0.95, 0.15, 0.05, 0.0],
            similarity_top_k=5,
            filters=filters,
        )
    )
    assert filtered_res.ids == ["node-sb-409"]


def test_vector_store_delete_by_ref_doc_delete_nodes_and_clear(
    client: OriginChainDBClient,
    backend: FakeOriginChainDBBackend,
) -> None:
    store = OriginChainDBVectorStore(client=client, collection_name="cleanup_manuals")
    store.add(_sample_nodes())

    # Delete by ref_doc_id ("doc-alpha" owns "node-sb-409")
    store.delete("doc-alpha")
    assert "node-sb-409" not in backend.vectors["cleanup_manuals"]

    # Delete nodes by MetadataFilters
    store.delete_nodes(
        filters=MetadataFilters(
            filters=[MetadataFilter(key="department", value="maintenance")]
        )
    )
    assert "node-pump-101" not in backend.vectors["cleanup_manuals"]
    assert list(backend.vectors["cleanup_manuals"].keys()) == ["node-valve-gen"]

    # Clear remaining
    store.clear()
    assert backend.vectors["cleanup_manuals"] == {}


@pytest.mark.asyncio()
async def test_vector_store_async_add_hybrid_query_delete_and_clear(
    client: OriginChainDBClient,
    backend: FakeOriginChainDBBackend,
) -> None:
    store = OriginChainDBVectorStore(client=client, collection_name="async_manuals")
    added = await store.aadd(_sample_nodes())
    assert len(added) == 3

    res = await store.aquery(
        VectorStoreQuery(
            query_str="SB-409 valve",
            query_embedding=[0.9, 0.2, 0.1, 0.0],
            similarity_top_k=2,
            mode=VectorStoreQueryMode.HYBRID,
        )
    )
    assert res.ids is not None
    assert res.ids[0] == "node-sb-409"

    await store.adelete("doc-gamma")
    assert "node-pump-101" not in backend.vectors["async_manuals"]

    await store.adelete_nodes(node_ids=["node-valve-gen"])
    assert list(backend.vectors["async_manuals"].keys()) == ["node-sb-409"]

    await store.aclear()
    assert backend.vectors["async_manuals"] == {}


def test_property_graph_store_upsert_get_and_triplets(
    client: OriginChainDBClient,
) -> None:
    gstore = OriginChainDBPropertyGraphStore(client=client)
    assert gstore.supports_structured_queries is True
    assert gstore.supports_vector_queries is True

    bulletin = EntityNode(
        name="SB-409",
        label="Bulletin",
        properties={"department": "reliability"},
        embedding=[0.9, 0.2, 0.1, 0.0],
    )
    valve = EntityNode(
        name="V-402",
        label="Asset",
        properties={"department": "reliability"},
        embedding=[0.8, 0.3, 0.1, 0.0],
    )
    seal = EntityNode(
        name="SK-402-FKM",
        label="Part",
        properties={"material": "FKM"},
        embedding=[0.85, 0.25, 0.1, 0.0],
    )
    chunk = ChunkNode(
        id_="chunk-1",
        text="Inspect FKM O-ring on V-402 per SB-409.",
        properties={"source": "manual.pdf"},
    )

    gstore.upsert_nodes([bulletin, valve, seal, chunk])
    gstore.upsert_relations(
        [
            Relation(
                label="APPLIES_TO",
                source_id=bulletin.id,
                target_id=valve.id,
                properties={"priority": "high"},
            ),
            Relation(
                label="USES_PART",
                source_id=valve.id,
                target_id=seal.id,
                properties={"qty": 1},
            ),
            Relation(
                label="MENTIONS",
                source_id=chunk.id,
                target_id=bulletin.id,
            ),
        ]
    )

    fetched = gstore.get(ids=[bulletin.id, chunk.id])
    assert len(fetched) == 2
    assert any(isinstance(n, ChunkNode) and "SB-409" in n.text for n in fetched)

    by_prop = gstore.get(properties={"material": "FKM"})
    assert len(by_prop) == 1
    assert by_prop[0].id == "SK-402-FKM"

    triplets = gstore.get_triplets(entity_names=["SB-409"], relation_names=["APPLIES_TO"])
    assert len(triplets) == 1
    subj, rel, obj = triplets[0]
    assert subj.id == "SB-409"
    assert rel.label == "APPLIES_TO"
    assert obj.id == "V-402"


def test_property_graph_store_rel_map_depth_and_ignore_rels(
    client: OriginChainDBClient,
) -> None:
    gstore = OriginChainDBPropertyGraphStore(client=client)
    n_a = EntityNode(name="SB-409", label="Bulletin")
    n_b = EntityNode(name="V-402", label="Asset")
    n_c = EntityNode(name="SK-402-FKM", label="Part")
    gstore.upsert_nodes([n_a, n_b, n_c])
    gstore.upsert_relations(
        [
            Relation(label="APPLIES_TO", source_id=n_a.id, target_id=n_b.id),
            Relation(label="USES_PART", source_id=n_b.id, target_id=n_c.id),
            Relation(label="NOISY_EDGE", source_id=n_a.id, target_id=n_c.id),
        ]
    )

    rel_map = gstore.get_rel_map([n_a], depth=2, limit=10, ignore_rels=["NOISY_EDGE"])
    rel_labels = [rel.label for _, rel, _ in rel_map]
    assert "APPLIES_TO" in rel_labels
    assert "USES_PART" in rel_labels
    assert "NOISY_EDGE" not in rel_labels


def test_property_graph_store_vector_query_structured_query_and_schema(
    client: OriginChainDBClient,
) -> None:
    gstore = OriginChainDBPropertyGraphStore(client=client)
    n_a = EntityNode(
        name="SB-409",
        label="Bulletin",
        properties={"severity": 3},
        embedding=[0.95, 0.2, 0.0, 0.0],
    )
    n_b = EntityNode(
        name="Pump-101",
        label="Asset",
        properties={"severity": 1},
        embedding=[0.05, 0.1, 0.9, 0.0],
    )
    gstore.upsert_nodes([n_a, n_b])
    gstore.upsert_relations([Relation(label="COVERS", source_id=n_a.id, target_id=n_b.id)])

    nodes, scores = gstore.vector_query(
        VectorStoreQuery(
            query_embedding=[0.9, 0.2, 0.0, 0.0],
            similarity_top_k=1,
        )
    )
    assert len(nodes) == 1
    assert nodes[0].id == "SB-409"
    assert scores[0] > 0.8

    rows = gstore.structured_query("RETURN $val AS x", param_map={"val": 42})
    assert rows[0]["echo_params"] == {"val": 42}

    schema_str = gstore.get_schema_str(refresh=True)
    assert "Bulletin" in schema_str
    assert "(:Bulletin)-[:COVERS]->(:Asset)" in schema_str


def test_property_graph_store_delete(
    client: OriginChainDBClient,
    backend: FakeOriginChainDBBackend,
) -> None:
    gstore = OriginChainDBPropertyGraphStore(client=client, vector_collection="kg_vecs")
    n_a = EntityNode(name="SB-409", label="Bulletin", embedding=[0.9, 0.1, 0.0, 0.0])
    n_b = EntityNode(name="V-402", label="Asset", embedding=[0.8, 0.2, 0.0, 0.0])
    gstore.upsert_nodes([n_a, n_b])
    gstore.upsert_relations([Relation(label="APPLIES_TO", source_id=n_a.id, target_id=n_b.id)])

    gstore.delete(relation_names=["APPLIES_TO"])
    assert gstore.get_triplets() == []

    gstore.delete(ids=["SB-409"])
    assert [n.id for n in gstore.get()] == ["V-402"]
    assert "SB-409" not in backend.vectors["kg_vecs"]


@pytest.mark.asyncio()
async def test_property_graph_store_async_methods(
    client: OriginChainDBClient,
) -> None:
    gstore = OriginChainDBPropertyGraphStore(client=client, vector_collection="async_kg_vecs")
    n_a = EntityNode(name="NodeA", label="System", embedding=[1.0, 0.0, 0.0, 0.0])
    n_b = EntityNode(name="NodeB", label="Component", embedding=[0.0, 1.0, 0.0, 0.0])
    await gstore.aupsert_nodes([n_a, n_b])
    await gstore.aupsert_relations(
        [Relation(label="HAS_COMPONENT", source_id=n_a.id, target_id=n_b.id)]
    )

    rel_map = await gstore.aget_rel_map([n_a], depth=1)
    assert len(rel_map) == 1

    vnodes, vscores = await gstore.avector_query(
        VectorStoreQuery(query_embedding=[1.0, 0.0, 0.0, 0.0], similarity_top_k=1)
    )
    assert vnodes[0].id == "NodeA"
    assert vscores[0] == pytest.approx(1.0)

    schema_text = await gstore.aget_schema_str(refresh=True)
    assert "HAS_COMPONENT" in schema_text

    await gstore.adelete(ids=["NodeB"])
    remaining = await gstore.aget()
    assert [n.id for n in remaining] == ["NodeA"]


def test_client_validation_and_error_reporting(backend: FakeOriginChainDBBackend) -> None:
    with pytest.raises(OriginChainDBError, match="https://"):
        OriginChainDBClient(url="http://remote.host.example/v1/tenants/demo", token=TEST_TOKEN)

    bad = OriginChainDBClient(
        url=TEST_URL,
        token="invalid",
        transport=httpx.MockTransport(backend.handle),
    )
    with pytest.raises(OriginChainDBError) as exc_info:
        bad.list_schemas()
    assert exc_info.value.status_code == 401


def test_client_from_env(
    monkeypatch: pytest.MonkeyPatch,
    backend: FakeOriginChainDBBackend,
) -> None:
    monkeypatch.setenv("OC_URL", TEST_URL)
    monkeypatch.setenv("OC_TOKEN", TEST_TOKEN)
    env_client = OriginChainDBClient.from_env(transport=httpx.MockTransport(backend.handle))
    assert env_client.url == TEST_URL
    assert env_client.token == TEST_TOKEN


def test_vector_store_alpha_extremes(client: OriginChainDBClient) -> None:
    store = OriginChainDBVectorStore(client=client, collection_name="alpha_manuals")
    store.add(_sample_nodes())

    # alpha=0.0 uses pure BM25 ranking
    bm25_only = store.query(
        VectorStoreQuery(
            query_str="SB-409",
            query_embedding=[0.0, 0.0, 1.0, 0.0],
            similarity_top_k=1,
            mode=VectorStoreQueryMode.HYBRID,
            alpha=0.0,
        )
    )
    assert bm25_only.ids == ["node-sb-409"]

    # alpha=1.0 uses pure HNSW vector ranking
    vec_only = store.query(
        VectorStoreQuery(
            query_str="SB-409",
            query_embedding=[0.0, 0.0, 1.0, 0.0],
            similarity_top_k=1,
            mode=VectorStoreQueryMode.HYBRID,
            alpha=1.0,
        )
    )
    assert vec_only.ids == ["node-pump-101"]


def test_metadata_filters_not_and_all_operators() -> None:
    not_filters = MetadataFilters(
        filters=[
            MetadataFilter(key="department", value="maintenance", operator=FilterOperator.EQ),
        ],
        condition=FilterCondition.NOT,
    )
    eq_map, expr = translate_metadata_filters(not_filters)
    assert eq_map is None
    assert expr == {"$not": {"department": {"$eq": "maintenance"}}}

    all_filters = MetadataFilters(
        filters=[
            MetadataFilter(key="tags", value=["valve", "fkm"], operator=FilterOperator.ALL),
        ]
    )
    _, all_expr = translate_metadata_filters(all_filters)
    assert all_expr == {"$and": [{"tags": {"$eq": "valve"}}, {"tags": {"$eq": "fkm"}}]}

