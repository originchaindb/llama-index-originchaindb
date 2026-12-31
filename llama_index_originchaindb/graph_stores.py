"""LlamaIndex PropertyGraphStore backed by OriginChainDB openCypher + HNSW vectors."""

from __future__ import annotations

import json
import re
from collections.abc import Mapping, Sequence
from typing import Any

from llama_index.core.graph_stores.types import (
    ChunkNode,
    EntityNode,
    LabelledNode,
    PropertyGraphStore,
    Relation,
    Triplet,
)
from llama_index.core.vector_stores.types import VectorStoreQuery

from llama_index_originchaindb.client import OriginChainDBClient, OriginChainDBError, VectorMetric
from llama_index_originchaindb.filters import translate_metadata_filters

_IDENT_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")


def _sanitize_ident(raw: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9_]", "_", raw.strip())
    if not cleaned:
        raise OriginChainDBError("Cypher identifier must not be empty.")
    if cleaned[0].isdigit():
        cleaned = f"_{cleaned}"
    if not _IDENT_RE.match(cleaned):
        raise OriginChainDBError(f"Invalid Cypher identifier: {raw!r}")
    return cleaned


def _row_to_labelled_node(data: Mapping[str, Any]) -> LabelledNode:
    node_id = str(data.get("id") or "")
    label = str(data.get("label") or "entity")
    fallback_kind = "chunk" if "text" in data and data.get("text") else "entity"
    kind = str(data.get("node_kind") or fallback_kind)
    raw_props = data.get("props_json")
    props: dict[str, Any] = {}
    if isinstance(raw_props, str) and raw_props:
        try:
            loaded = json.loads(raw_props)
            if isinstance(loaded, dict):
                props = loaded
        except Exception:
            props = {}
    elif isinstance(data.get("properties"), Mapping):
        props = dict(data["properties"])

    if kind == "chunk":
        return ChunkNode(
            id_=node_id,
            text=str(data.get("text") or ""),
            label=label,
            properties=props,
        )
    name = str(data.get("name") or node_id)
    return EntityNode(
        name=name,
        label=label,
        properties=props,
    )


def _triplet_from_row(row: Mapping[str, Any]) -> Triplet:
    subj = _row_to_labelled_node(
        {
            "id": row.get("src_id"),
            "name": row.get("src_name"),
            "label": row.get("src_label"),
            "text": row.get("src_text"),
            "node_kind": row.get("src_kind"),
            "props_json": row.get("src_props"),
        }
    )
    obj = _row_to_labelled_node(
        {
            "id": row.get("dst_id"),
            "name": row.get("dst_name"),
            "label": row.get("dst_label"),
            "text": row.get("dst_text"),
            "node_kind": row.get("dst_kind"),
            "props_json": row.get("dst_props"),
        }
    )
    rel_props: dict[str, Any] = {}
    raw_rprops = row.get("rel_props")
    if isinstance(raw_rprops, str) and raw_rprops:
        try:
            parsed = json.loads(raw_rprops)
            if isinstance(parsed, dict):
                rel_props = parsed
        except Exception:
            rel_props = {}
    elif isinstance(raw_rprops, Mapping):
        rel_props = dict(raw_rprops)

    rel = Relation(
        label=str(row.get("rel_label") or "RELATED_TO"),
        source_id=subj.id,
        target_id=obj.id,
        properties=rel_props,
    )
    return (subj, rel, obj)


class OriginChainDBPropertyGraphStore(PropertyGraphStore):
    """LlamaIndex ``PropertyGraphStore`` backed by OriginChainDB openCypher and HNSW.

    Combines parameterized openCypher storage and multi-hop traversal
    (``POST {OC_URL}/cypher``) with native HNSW vector search over graph node
    embeddings (``POST {OC_URL}/vector/{vector_collection}/topk``) in one ACID
    OriginChainDB connection.
    """

    supports_structured_queries: bool = True
    supports_vector_queries: bool = True

    def __init__(
        self,
        *,
        client: OriginChainDBClient | None = None,
        url: str | None = None,
        token: str | None = None,
        vector_collection: str = "llamaindex_kg_nodes",
        vector_metric: VectorMetric = "cosine",
        default_schema: str | None = None,
    ) -> None:
        self._client = client or OriginChainDBClient(url=url, token=token)
        self.vector_collection = vector_collection
        self.vector_metric: VectorMetric = vector_metric
        self.default_schema = default_schema
        self._cached_schema: dict[str, Any] | None = None

    @property
    def client(self) -> OriginChainDBClient:
        return self._client

    @staticmethod
    def _compile_node_upsert(
        node: LabelledNode,
    ) -> tuple[str, dict[str, Any], dict[str, Any] | None]:
        safe_label = _sanitize_ident(node.label or "entity")
        is_chunk = isinstance(node, ChunkNode)
        node_kind = "chunk" if is_chunk else "entity"
        name = node.name if isinstance(node, EntityNode) else node.id
        text = node.text if isinstance(node, ChunkNode) else ""
        props_dict = dict(node.properties or {})
        props_json = json.dumps(props_dict, ensure_ascii=False, sort_keys=True)

        params: dict[str, Any] = {
            "id": str(node.id),
            "name": str(name),
            "label": str(node.label),
            "text": str(text),
            "node_kind": node_kind,
            "props_json": props_json,
        }
        set_parts = [
            "n.name = $name",
            "n.label = $label",
            "n.text = $text",
            "n.node_kind = $node_kind",
            "n.props_json = $props_json",
        ]
        for idx, (pk, pv) in enumerate(sorted(props_dict.items())):
            if (
                _IDENT_RE.match(str(pk))
                and pk not in {"id", "name", "label", "text", "node_kind", "props_json"}
                and isinstance(pv, (str, int, float, bool))
            ):
                pname = f"p_{idx}"
                params[pname] = pv
                set_parts.append(f"n.{pk} = ${pname}")

        cypher = (
            f"MERGE (n:__KGNode__:{safe_label} {{id: $id}}) "
            f"SET {', '.join(set_parts)}"
        )

        vec_item: dict[str, Any] | None = None
        if node.embedding is not None:
            vec_meta = {
                **props_dict,
                "__id": str(node.id),
                "__name": str(name),
                "__label": str(node.label),
                "__text": str(text),
                "__node_kind": node_kind,
                "__props_json": props_json,
            }
            vec_item = {
                "id": str(node.id),
                "embedding": list(node.embedding),
                "metadata": vec_meta,
            }
        return cypher, params, vec_item

    @staticmethod
    def _compile_relation_upsert(rel: Relation) -> tuple[str, dict[str, Any]]:
        safe_rel = _sanitize_ident(rel.label or "RELATED_TO")
        props_dict = dict(rel.properties or {})
        props_json = json.dumps(props_dict, ensure_ascii=False, sort_keys=True)
        params: dict[str, Any] = {
            "source_id": str(rel.source_id),
            "target_id": str(rel.target_id),
            "rel_label": str(rel.label),
            "props_json": props_json,
        }
        set_parts = ["r.rel_label = $rel_label", "r.props_json = $props_json"]
        for idx, (pk, pv) in enumerate(sorted(props_dict.items())):
            if (
                _IDENT_RE.match(str(pk))
                and pk not in {"rel_label", "props_json"}
                and isinstance(pv, (str, int, float, bool))
            ):
                pname = f"rp_{idx}"
                params[pname] = pv
                set_parts.append(f"r.{pk} = ${pname}")

        cypher = (
            "MERGE (s:__KGNode__ {id: $source_id}) "
            "MERGE (t:__KGNode__ {id: $target_id}) "
            f"MERGE (s)-[r:{safe_rel}]->(t) "
            f"SET {', '.join(set_parts)}"
        )
        return cypher, params

    def upsert_nodes(self, nodes: Sequence[LabelledNode]) -> None:
        vec_items: list[dict[str, Any]] = []
        for node in nodes:
            cypher, params, vec_item = self._compile_node_upsert(node)
            self._client.cypher(cypher, params, default_schema=self.default_schema)
            if vec_item is not None:
                vec_items.append(vec_item)
        if vec_items:
            self._client.vector_put_bulk(
                self.vector_collection,
                vec_items,
                metric=self.vector_metric,
            )

    async def aupsert_nodes(self, nodes: Sequence[LabelledNode]) -> None:
        vec_items: list[dict[str, Any]] = []
        for node in nodes:
            cypher, params, vec_item = self._compile_node_upsert(node)
            await self._client.acypher(cypher, params, default_schema=self.default_schema)
            if vec_item is not None:
                vec_items.append(vec_item)
        if vec_items:
            await self._client.avector_put_bulk(
                self.vector_collection,
                vec_items,
                metric=self.vector_metric,
            )

    def upsert_relations(self, relations: list[Relation]) -> None:
        for rel in relations:
            cypher, params = self._compile_relation_upsert(rel)
            self._client.cypher(cypher, params, default_schema=self.default_schema)

    async def aupsert_relations(self, relations: list[Relation]) -> None:
        for rel in relations:
            cypher, params = self._compile_relation_upsert(rel)
            await self._client.acypher(cypher, params, default_schema=self.default_schema)

    @staticmethod
    def _build_get_query(
        properties: dict[str, Any] | None = None,
        ids: list[str] | None = None,
    ) -> tuple[str, dict[str, Any]]:
        where_parts: list[str] = []
        params: dict[str, Any] = {}
        if ids is not None:
            params["ids"] = [str(i) for i in ids]
            where_parts.append("n.id IN $ids")
        if properties:
            for idx, (pk, pv) in enumerate(sorted(properties.items())):
                safe_key = _sanitize_ident(str(pk))
                pname = f"prop_{idx}"
                params[pname] = pv
                where_parts.append(f"n.{safe_key} = ${pname}")

        where_sql = f" WHERE {' AND '.join(where_parts)}" if where_parts else ""
        cypher = (
            f"MATCH (n:__KGNode__){where_sql} "
            "RETURN n.id AS id, n.name AS name, n.label AS label, "
            "n.text AS text, n.node_kind AS node_kind, n.props_json AS props_json"
        )
        return cypher, params

    def get(
        self,
        properties: dict[str, Any] | None = None,
        ids: list[str] | None = None,
    ) -> list[LabelledNode]:
        if ids is not None and len(ids) == 0:
            return []
        cypher, params = self._build_get_query(properties, ids)
        rows = self.structured_query(cypher, params)
        return [_row_to_labelled_node(r) for r in rows if isinstance(r, Mapping)]

    async def aget(
        self,
        properties: dict[str, Any] | None = None,
        ids: list[str] | None = None,
    ) -> list[LabelledNode]:
        if ids is not None and len(ids) == 0:
            return []
        cypher, params = self._build_get_query(properties, ids)
        rows = await self.astructured_query(cypher, params)
        return [_row_to_labelled_node(r) for r in rows if isinstance(r, Mapping)]

    @staticmethod
    def _build_triplets_query(
        entity_names: list[str] | None = None,
        relation_names: list[str] | None = None,
        properties: dict[str, Any] | None = None,
        ids: list[str] | None = None,
    ) -> tuple[str, dict[str, Any]]:
        where_parts: list[str] = []
        params: dict[str, Any] = {}
        if entity_names:
            params["entity_names"] = [str(e) for e in entity_names]
            where_parts.append("(s.name IN $entity_names OR t.name IN $entity_names)")
        if relation_names:
            params["relation_names"] = [str(r) for r in relation_names]
            where_parts.append("(type(r) IN $relation_names OR r.rel_label IN $relation_names)")
        if ids:
            params["ids"] = [str(i) for i in ids]
            where_parts.append("(s.id IN $ids OR t.id IN $ids)")
        if properties:
            for idx, (pk, pv) in enumerate(sorted(properties.items())):
                safe_key = _sanitize_ident(str(pk))
                pname = f"prop_{idx}"
                params[pname] = pv
                where_parts.append(
                    f"(s.{safe_key} = ${pname} OR t.{safe_key} = ${pname} "
                    f"OR r.{safe_key} = ${pname})"
                )

        where_clause = f" WHERE {' AND '.join(where_parts)}" if where_parts else ""
        cypher = (
            f"MATCH (s:__KGNode__)-[r]->(t:__KGNode__){where_clause} "
            "RETURN "
            "s.id AS src_id, s.name AS src_name, s.label AS src_label, "
            "s.text AS src_text, s.node_kind AS src_kind, s.props_json AS src_props, "
            "COALESCE(r.rel_label, type(r)) AS rel_label, r.props_json AS rel_props, "
            "t.id AS dst_id, t.name AS dst_name, t.label AS dst_label, "
            "t.text AS dst_text, t.node_kind AS dst_kind, t.props_json AS dst_props"
        )
        return cypher, params

    def get_triplets(
        self,
        entity_names: list[str] | None = None,
        relation_names: list[str] | None = None,
        properties: dict[str, Any] | None = None,
        ids: list[str] | None = None,
    ) -> list[Triplet]:
        if (
            entity_names is None
            and relation_names is None
            and not properties
            and ids is None
        ):
            cypher, params = self._build_triplets_query()
        else:
            if (
                (entity_names is not None and len(entity_names) == 0)
                and not relation_names
                and not properties
                and not ids
            ):
                return []
            cypher, params = self._build_triplets_query(
                entity_names=entity_names,
                relation_names=relation_names,
                properties=properties,
                ids=ids,
            )
        rows = self.structured_query(cypher, params)
        return [_triplet_from_row(r) for r in rows if isinstance(r, Mapping)]

    async def aget_triplets(
        self,
        entity_names: list[str] | None = None,
        relation_names: list[str] | None = None,
        properties: dict[str, Any] | None = None,
        ids: list[str] | None = None,
    ) -> list[Triplet]:
        cypher, params = self._build_triplets_query(
            entity_names=entity_names,
            relation_names=relation_names,
            properties=properties,
            ids=ids,
        )
        rows = await self.astructured_query(cypher, params)
        return [_triplet_from_row(r) for r in rows if isinstance(r, Mapping)]

    def get_rel_map(
        self,
        graph_nodes: list[LabelledNode],
        depth: int = 2,
        limit: int = 30,
        ignore_rels: list[str] | None = None,
    ) -> list[Triplet]:
        if not graph_nodes or depth < 1 or limit < 1:
            return []
        ignored = set(ignore_rels or [])
        frontier_ids = [str(n.id) for n in graph_nodes]
        visited_seeds: set[str] = set()
        seen_edges: set[tuple[str, str, str]] = set()
        collected: list[Triplet] = []

        for _hop in range(depth):
            pending = [nid for nid in frontier_ids if nid not in visited_seeds]
            if not pending or len(collected) >= limit:
                break
            visited_seeds.update(pending)
            hop_triplets = self.get_triplets(ids=pending)
            next_frontier: list[str] = []
            for subj, rel, obj in hop_triplets:
                if rel.label in ignored:
                    continue
                edge_key = (subj.id, rel.label, obj.id)
                if edge_key not in seen_edges:
                    seen_edges.add(edge_key)
                    collected.append((subj, rel, obj))
                    if len(collected) >= limit:
                        break
                next_frontier.extend([subj.id, obj.id])
            frontier_ids = next_frontier
        return collected[:limit]

    async def aget_rel_map(
        self,
        graph_nodes: list[LabelledNode],
        depth: int = 2,
        limit: int = 30,
        ignore_rels: list[str] | None = None,
    ) -> list[Triplet]:
        if not graph_nodes or depth < 1 or limit < 1:
            return []
        ignored = set(ignore_rels or [])
        frontier_ids = [str(n.id) for n in graph_nodes]
        visited_seeds: set[str] = set()
        seen_edges: set[tuple[str, str, str]] = set()
        collected: list[Triplet] = []

        for _hop in range(depth):
            pending = [nid for nid in frontier_ids if nid not in visited_seeds]
            if not pending or len(collected) >= limit:
                break
            visited_seeds.update(pending)
            hop_triplets = await self.aget_triplets(ids=pending)
            next_frontier: list[str] = []
            for subj, rel, obj in hop_triplets:
                if rel.label in ignored:
                    continue
                edge_key = (subj.id, rel.label, obj.id)
                if edge_key not in seen_edges:
                    seen_edges.add(edge_key)
                    collected.append((subj, rel, obj))
                    if len(collected) >= limit:
                        break
                next_frontier.extend([subj.id, obj.id])
            frontier_ids = next_frontier
        return collected[:limit]

    def _compile_delete(
        self,
        entity_names: list[str] | None = None,
        relation_names: list[str] | None = None,
        properties: dict[str, Any] | None = None,
        ids: list[str] | None = None,
    ) -> list[tuple[str, dict[str, Any]]]:
        stmts: list[tuple[str, dict[str, Any]]] = []
        if relation_names:
            stmts.append(
                (
                    "MATCH ()-[r]->() "
                    "WHERE type(r) IN $relation_names OR r.rel_label IN $relation_names "
                    "DELETE r",
                    {"relation_names": [str(r) for r in relation_names]},
                )
            )
        node_where: list[str] = []
        node_params: dict[str, Any] = {}
        if entity_names:
            node_params["entity_names"] = [str(e) for e in entity_names]
            node_where.append("n.name IN $entity_names")
        if ids:
            node_params["ids"] = [str(i) for i in ids]
            node_where.append("n.id IN $ids")
        if properties:
            for idx, (pk, pv) in enumerate(sorted(properties.items())):
                safe_key = _sanitize_ident(str(pk))
                pname = f"prop_{idx}"
                node_params[pname] = pv
                node_where.append(f"n.{safe_key} = ${pname}")
        if node_where:
            stmts.append(
                (
                    f"MATCH (n:__KGNode__) WHERE {' AND '.join(node_where)} DETACH DELETE n",
                    node_params,
                )
            )
        return stmts

    def delete(
        self,
        entity_names: list[str] | None = None,
        relation_names: list[str] | None = None,
        properties: dict[str, Any] | None = None,
        ids: list[str] | None = None,
    ) -> None:
        matched_ids: list[str] = list(ids or [])
        if (entity_names or properties) and not matched_ids:
            matched_nodes = self.get(properties=properties) if properties else []
            if entity_names:
                name_set = set(entity_names)
                matched_ids.extend(
                    n.id for n in self.get() if isinstance(n, EntityNode) and n.name in name_set
                )
            matched_ids.extend(n.id for n in matched_nodes)

        for cypher, params in self._compile_delete(
            entity_names=entity_names,
            relation_names=relation_names,
            properties=properties,
            ids=ids,
        ):
            self._client.cypher(cypher, params, default_schema=self.default_schema)

        if matched_ids:
            self._client.vector_delete_bulk(
                self.vector_collection,
                list(dict.fromkeys(matched_ids)),
            )

    async def adelete(
        self,
        entity_names: list[str] | None = None,
        relation_names: list[str] | None = None,
        properties: dict[str, Any] | None = None,
        ids: list[str] | None = None,
    ) -> None:
        matched_ids: list[str] = list(ids or [])
        for cypher, params in self._compile_delete(
            entity_names=entity_names,
            relation_names=relation_names,
            properties=properties,
            ids=ids,
        ):
            await self._client.acypher(cypher, params, default_schema=self.default_schema)
        if matched_ids:
            await self._client.avector_delete_bulk(
                self.vector_collection,
                list(dict.fromkeys(matched_ids)),
            )

    def structured_query(
        self,
        query: str,
        param_map: dict[str, Any] | None = None,
    ) -> list[dict[str, Any]]:
        resp = self._client.cypher(
            query,
            param_map,
            default_schema=self.default_schema,
        )
        if isinstance(resp, Mapping) and isinstance(resp.get("rows"), list):
            return [dict(r) if isinstance(r, Mapping) else {"value": r} for r in resp["rows"]]
        return [dict(resp)] if isinstance(resp, Mapping) else []

    async def astructured_query(
        self,
        query: str,
        param_map: dict[str, Any] | None = None,
    ) -> list[dict[str, Any]]:
        resp = await self._client.acypher(
            query,
            param_map or None,
            default_schema=self.default_schema,
        )
        if isinstance(resp, Mapping) and isinstance(resp.get("rows"), list):
            return [dict(r) if isinstance(r, Mapping) else {"value": r} for r in resp["rows"]]
        return [dict(resp)] if isinstance(resp, Mapping) else []

    def _hydrate_vector_hits(
        self,
        hits: list[dict[str, Any]],
        fetched_nodes: list[LabelledNode],
    ) -> tuple[list[LabelledNode], list[float]]:
        by_id = {n.id: n for n in fetched_nodes}
        out_nodes: list[LabelledNode] = []
        out_scores: list[float] = []
        for hit in hits:
            nid = str(hit.get("id") or hit.get("vec_id") or "")
            score = float(hit.get("score", 0.0))
            if nid in by_id:
                out_nodes.append(by_id[nid])
                out_scores.append(score)
            elif isinstance(hit.get("metadata"), Mapping):
                md = hit["metadata"]
                out_nodes.append(
                    _row_to_labelled_node(
                        {
                            "id": md.get("__id", nid),
                            "name": md.get("__name", nid),
                            "label": md.get("__label", "entity"),
                            "text": md.get("__text", ""),
                            "node_kind": md.get("__node_kind", "entity"),
                            "props_json": md.get("__props_json", "{}"),
                        }
                    )
                )
                out_scores.append(score)
        return out_nodes, out_scores

    def vector_query(
        self,
        query: VectorStoreQuery,
        **kwargs: Any,
    ) -> tuple[list[LabelledNode], list[float]]:
        if query.query_embedding is None:
            return [], []
        top_k = max(1, int(query.similarity_top_k or 10))
        eq_filter, filter_expr = translate_metadata_filters(query.filters)
        hits = self._client.vector_topk(
            self.vector_collection,
            query.query_embedding,
            k=top_k,
            metric=self.vector_metric,
            eq_filter=eq_filter,
            filter_expr=filter_expr,
        )
        hit_ids = [
            str(h.get("id") or h.get("vec_id"))
            for h in hits
            if h.get("id") or h.get("vec_id")
        ]
        fetched = self.get(ids=hit_ids) if hit_ids else []
        return self._hydrate_vector_hits(hits, fetched)

    async def avector_query(
        self,
        query: VectorStoreQuery,
        **kwargs: Any,
    ) -> tuple[list[LabelledNode], list[float]]:
        if query.query_embedding is None:
            return [], []
        top_k = max(1, int(query.similarity_top_k or 10))
        eq_filter, filter_expr = translate_metadata_filters(query.filters)
        hits = await self._client.avector_topk(
            self.vector_collection,
            query.query_embedding,
            k=top_k,
            metric=self.vector_metric,
            eq_filter=eq_filter,
            filter_expr=filter_expr,
        )
        hit_ids = [
            str(h.get("id") or h.get("vec_id"))
            for h in hits
            if h.get("id") or h.get("vec_id")
        ]
        fetched = await self.aget(ids=hit_ids) if hit_ids else []
        return self._hydrate_vector_hits(hits, fetched)

    def get_schema(self, refresh: bool = False) -> dict[str, Any]:
        if self._cached_schema is None or refresh:
            labels = self.structured_query(
                "MATCH (n:__KGNode__) RETURN DISTINCT n.label AS label LIMIT 100"
            )
            rels = self.structured_query(
                "MATCH (s:__KGNode__)-[r]->(t:__KGNode__) "
                "RETURN DISTINCT s.label AS source, COALESCE(r.rel_label, type(r)) AS relation, "
                "t.label AS target LIMIT 100"
            )
            self._cached_schema = {
                "node_labels": [str(r.get("label")) for r in labels if r.get("label")],
                "triplets": [
                    f"(:{r.get('source')})-[:{r.get('relation')}]->(:{r.get('target')})"
                    for r in rels
                    if r.get("relation")
                ],
            }
        return self._cached_schema

    async def aget_schema(self, refresh: bool = False) -> dict[str, Any]:
        if self._cached_schema is None or refresh:
            labels = await self.astructured_query(
                "MATCH (n:__KGNode__) RETURN DISTINCT n.label AS label LIMIT 100"
            )
            rels = await self.astructured_query(
                "MATCH (s:__KGNode__)-[r]->(t:__KGNode__) "
                "RETURN DISTINCT s.label AS source, COALESCE(r.rel_label, type(r)) AS relation, "
                "t.label AS target LIMIT 100"
            )
            self._cached_schema = {
                "node_labels": [str(r.get("label")) for r in labels if r.get("label")],
                "triplets": [
                    f"(:{r.get('source')})-[:{r.get('relation')}]->(:{r.get('target')})"
                    for r in rels
                    if r.get("relation")
                ],
            }
        return self._cached_schema

    def get_schema_str(self, refresh: bool = False) -> str:
        schema = self.get_schema(refresh=refresh)
        return (
            f"Node labels: {', '.join(schema['node_labels']) or '(none)'}\n"
            f"Relationships: {', '.join(schema['triplets']) or '(none)'}"
        )

    async def aget_schema_str(self, refresh: bool = False) -> str:
        schema = await self.aget_schema(refresh=refresh)
        return (
            f"Node labels: {', '.join(schema['node_labels']) or '(none)'}\n"
            f"Relationships: {', '.join(schema['triplets']) or '(none)'}"
        )
