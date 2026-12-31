"""LlamaIndex BasePydanticVectorStore backed by OriginChainDB HNSW + BM25 RRF."""

from __future__ import annotations

import asyncio
from collections.abc import Mapping, Sequence
from typing import Any

from llama_index.core.bridge.pydantic import PrivateAttr
from llama_index.core.schema import BaseNode, MetadataMode, TextNode
from llama_index.core.vector_stores.types import (
    BasePydanticVectorStore,
    MetadataFilters,
    VectorStoreQuery,
    VectorStoreQueryMode,
    VectorStoreQueryResult,
)
from llama_index.core.vector_stores.utils import metadata_dict_to_node, node_to_metadata_dict

from llama_index_originchaindb.client import OriginChainDBClient, OriginChainDBError, VectorMetric
from llama_index_originchaindb.filters import (
    translate_metadata_filters,
    translate_metadata_filters_to_es,
)


class OriginChainDBVectorStore(BasePydanticVectorStore):
    """LlamaIndex vector store powered by OriginChainDB HNSW and native BM25 RRF.

    Supports:
    - ``VectorStoreQueryMode.DEFAULT``: HNSW vector kNN over
      ``POST {OC_URL}/vector/{collection}/topk``
    - ``VectorStoreQueryMode.TEXT_SEARCH``: Elasticsearch-compatible BM25 Query DSL over
      ``POST {OC_URL}/es/{es_index}/_search``
    - ``VectorStoreQueryMode.HYBRID`` / ``SEMANTIC_HYBRID``: single-database HNSW + BM25
      Reciprocal Rank Fusion (RRF) respecting ``query.alpha`` and ``MetadataFilters``.
    """

    stores_text: bool = True
    flat_metadata: bool = False

    collection_name: str = "llamaindex_nodes"
    es_index: str | None = None
    metric: VectorMetric = "cosine"
    enable_hybrid: bool = True
    rrf_k: int = 60
    text_key: str = "text"

    _client: OriginChainDBClient = PrivateAttr()

    def __init__(
        self,
        *,
        client: OriginChainDBClient | None = None,
        url: str | None = None,
        token: str | None = None,
        collection_name: str = "llamaindex_nodes",
        es_index: str | None = None,
        metric: VectorMetric = "cosine",
        enable_hybrid: bool = True,
        rrf_k: int = 60,
        text_key: str = "text",
        flat_metadata: bool = False,
        **kwargs: Any,
    ) -> None:
        super().__init__(
            collection_name=collection_name,
            es_index=es_index,
            metric=metric,
            enable_hybrid=enable_hybrid,
            rrf_k=rrf_k,
            text_key=text_key,
            flat_metadata=flat_metadata,
            **kwargs,
        )
        self._client = client or OriginChainDBClient(url=url, token=token)

    @classmethod
    def class_name(cls) -> str:
        return "OriginChainDBVectorStore"

    @property
    def client(self) -> OriginChainDBClient:
        return self._client

    def _resolved_es_index(self) -> str:
        return self.es_index or self.collection_name.replace(".", "_")

    def _serialize_nodes(
        self,
        nodes: Sequence[BaseNode],
    ) -> tuple[list[str], list[dict[str, Any]], list[tuple[str, dict[str, Any]]]]:
        ids: list[str] = []
        vec_records: list[dict[str, Any]] = []
        es_records: list[tuple[str, dict[str, Any]]] = []

        for node in nodes:
            embedding = node.get_embedding()
            node_id = str(node.node_id)
            text = node.get_content(metadata_mode=MetadataMode.NONE)
            meta_dict = node_to_metadata_dict(
                node,
                remove_text=False,
                flat_metadata=self.flat_metadata,
            )
            meta_dict[self.text_key] = text
            if node.ref_doc_id is not None:
                meta_dict.setdefault("ref_doc_id", node.ref_doc_id)

            ids.append(node_id)
            vec_records.append(
                {
                    "id": node_id,
                    "embedding": embedding,
                    "metadata": meta_dict,
                }
            )
            es_records.append((node_id, dict(meta_dict)))

        return ids, vec_records, es_records

    def add(self, nodes: Sequence[BaseNode], **add_kwargs: Any) -> list[str]:
        if not nodes:
            return []
        ids, vec_records, es_records = self._serialize_nodes(nodes)
        self._client.vector_put_bulk(self.collection_name, vec_records, metric=self.metric)
        if self.enable_hybrid:
            self._client.es_bulk_index(self._resolved_es_index(), es_records)
        return ids

    async def aadd(self, nodes: Sequence[BaseNode], **add_kwargs: Any) -> list[str]:
        if not nodes:
            return []
        ids, vec_records, es_records = self._serialize_nodes(nodes)
        await self._client.avector_put_bulk(
            self.collection_name,
            vec_records,
            metric=self.metric,
        )
        if self.enable_hybrid:
            await self._client.aes_bulk_index(self._resolved_es_index(), es_records)
        return ids

    def _deserialize_node(self, node_id: str, metadata: Mapping[str, Any]) -> BaseNode:
        meta_copy = dict(metadata)
        text = str(meta_copy.get(self.text_key, ""))
        try:
            node = metadata_dict_to_node(meta_copy)
            if isinstance(node, TextNode) and not node.text and text:
                node.text = text
            return node
        except Exception:
            clean_meta = {
                k: v
                for k, v in meta_copy.items()
                if not str(k).startswith("_") and k != self.text_key
            }
            return TextNode(id_=node_id, text=text, metadata=clean_meta)

    def _build_es_query_body(
        self,
        query_str: str | None,
        filters: MetadataFilters | None,
        size: int,
    ) -> dict[str, Any]:
        filter_clause = translate_metadata_filters_to_es(filters)
        must_clauses: list[dict[str, Any]] = []
        if query_str and query_str.strip():
            must_clauses.append({"match": {self.text_key: {"query": query_str}}})

        if must_clauses and filter_clause is not None:
            es_query: dict[str, Any] = {
                "bool": {"must": must_clauses, "filter": [filter_clause]}
            }
        elif must_clauses:
            es_query = must_clauses[0]
        elif filter_clause is not None:
            es_query = {"bool": {"filter": [filter_clause]}}
        else:
            es_query = {"match_all": {}}

        return {"size": max(1, int(size)), "query": es_query}

    def _find_matching_ids_via_es(self, es_query: Mapping[str, Any]) -> list[str]:
        payload = self._client.es_search(
            self._resolved_es_index(),
            {"size": 10_000, "query": dict(es_query)},
        )
        hits = payload.get("hits", {}).get("hits", [])
        return [str(h["_id"]) for h in hits if isinstance(h, Mapping) and "_id" in h]

    async def _afind_matching_ids_via_es(self, es_query: Mapping[str, Any]) -> list[str]:
        payload = await self._client.aes_search(
            self._resolved_es_index(),
            {"size": 10_000, "query": dict(es_query)},
        )
        hits = payload.get("hits", {}).get("hits", [])
        return [str(h["_id"]) for h in hits if isinstance(h, Mapping) and "_id" in h]

    def delete(self, ref_doc_id: str, **delete_kwargs: Any) -> None:
        matched_ids = self._find_matching_ids_via_es({"term": {"ref_doc_id": ref_doc_id}})
        targets = matched_ids or [ref_doc_id]
        self._client.vector_delete_bulk(self.collection_name, targets)
        if self.enable_hybrid:
            self._client.es_delete_docs(self._resolved_es_index(), targets)

    async def adelete(self, ref_doc_id: str, **delete_kwargs: Any) -> None:
        matched_ids = await self._afind_matching_ids_via_es(
            {"term": {"ref_doc_id": ref_doc_id}}
        )
        targets = matched_ids or [ref_doc_id]
        await self._client.avector_delete_bulk(self.collection_name, targets)
        if self.enable_hybrid:
            await self._client.aes_delete_docs(self._resolved_es_index(), targets)

    def delete_nodes(
        self,
        node_ids: list[str] | None = None,
        filters: MetadataFilters | None = None,
        **delete_kwargs: Any,
    ) -> None:
        targets: list[str] = list(node_ids or [])
        if filters is not None:
            es_clause = translate_metadata_filters_to_es(filters)
            if es_clause is not None:
                filtered_ids = self._find_matching_ids_via_es(es_clause)
                if node_ids is not None:
                    allowed = set(node_ids)
                    targets = [nid for nid in filtered_ids if nid in allowed]
                else:
                    targets = filtered_ids
        if targets:
            self._client.vector_delete_bulk(self.collection_name, targets)
            if self.enable_hybrid:
                self._client.es_delete_docs(self._resolved_es_index(), targets)

    async def adelete_nodes(
        self,
        node_ids: list[str] | None = None,
        filters: MetadataFilters | None = None,
        **delete_kwargs: Any,
    ) -> None:
        targets: list[str] = list(node_ids or [])
        if filters is not None:
            es_clause = translate_metadata_filters_to_es(filters)
            if es_clause is not None:
                filtered_ids = await self._afind_matching_ids_via_es(es_clause)
                if node_ids is not None:
                    allowed = set(node_ids)
                    targets = [nid for nid in filtered_ids if nid in allowed]
                else:
                    targets = filtered_ids
        if targets:
            await self._client.avector_delete_bulk(self.collection_name, targets)
            if self.enable_hybrid:
                await self._client.aes_delete_docs(self._resolved_es_index(), targets)

    def clear(self) -> None:
        ids = self._client.get_vector_ids(self.collection_name)
        if not ids and self.enable_hybrid:
            ids = self._find_matching_ids_via_es({"match_all": {}})
        if ids:
            self._client.vector_delete_bulk(self.collection_name, ids)
        if self.enable_hybrid:
            self._client.es_delete_index(self._resolved_es_index())

    async def aclear(self) -> None:
        ids = await self._client.aget_vector_ids(self.collection_name)
        if not ids and self.enable_hybrid:
            ids = await self._afind_matching_ids_via_es({"match_all": {}})
        if ids:
            await self._client.avector_delete_bulk(self.collection_name, ids)
        if self.enable_hybrid:
            await self._client.aes_delete_index(self._resolved_es_index())

    def _vector_hits_to_result(self, hits: list[dict[str, Any]]) -> VectorStoreQueryResult:
        nodes: list[BaseNode] = []
        similarities: list[float] = []
        ids: list[str] = []
        for hit in hits:
            node_id = str(hit.get("id") or hit.get("vec_id") or "")
            meta = hit.get("metadata") or {}
            nodes.append(self._deserialize_node(node_id, meta))
            similarities.append(float(hit.get("score", 0.0)))
            ids.append(node_id)
        return VectorStoreQueryResult(nodes=nodes, similarities=similarities, ids=ids)

    def _es_hits_to_result(
        self,
        es_payload: Mapping[str, Any],
        top_k: int,
    ) -> VectorStoreQueryResult:
        raw_hits = es_payload.get("hits", {}).get("hits", [])
        nodes: list[BaseNode] = []
        similarities: list[float] = []
        ids: list[str] = []
        for hit in raw_hits[:top_k]:
            if not isinstance(hit, Mapping):
                continue
            node_id = str(hit.get("_id") or "")
            source = hit.get("_source") or {}
            nodes.append(self._deserialize_node(node_id, source))
            similarities.append(float(hit.get("_score") or 0.0))
            ids.append(node_id)
        return VectorStoreQueryResult(nodes=nodes, similarities=similarities, ids=ids)

    def _fuse_hybrid_rrf(
        self,
        vector_hits: list[dict[str, Any]],
        es_payload: Mapping[str, Any],
        *,
        top_k: int,
        alpha: float | None,
    ) -> VectorStoreQueryResult:
        # alpha=1.0 -> pure vector, alpha=0.0 -> pure BM25, None -> equal weights (1.0, 1.0)
        vec_weight = 1.0 if alpha is None else float(alpha)
        bm25_weight = 1.0 if alpha is None else float(1.0 - alpha)

        rrf_scores: dict[str, float] = {}
        meta_by_id: dict[str, dict[str, Any]] = {}

        if vec_weight > 0.0:
            for rank, hit in enumerate(vector_hits, start=1):
                nid = str(hit.get("id") or hit.get("vec_id") or "")
                if not nid:
                    continue
                rrf_scores[nid] = rrf_scores.get(nid, 0.0) + vec_weight / (self.rrf_k + rank)
                if hit.get("metadata"):
                    meta_by_id[nid] = dict(hit["metadata"])

        raw_es_hits = es_payload.get("hits", {}).get("hits", [])
        if bm25_weight > 0.0:
            for rank, hit in enumerate(raw_es_hits, start=1):
                if not isinstance(hit, Mapping):
                    continue
                nid = str(hit.get("_id") or "")
                if not nid:
                    continue
                rrf_scores[nid] = rrf_scores.get(nid, 0.0) + bm25_weight / (self.rrf_k + rank)
                if nid not in meta_by_id and isinstance(hit.get("_source"), Mapping):
                    meta_by_id[nid] = dict(hit["_source"])

        ordered_ids = sorted(
            rrf_scores.keys(),
            key=lambda nid: (-rrf_scores[nid], nid),
        )[:top_k]

        nodes = [self._deserialize_node(nid, meta_by_id.get(nid, {})) for nid in ordered_ids]
        similarities = [round(rrf_scores[nid], 8) for nid in ordered_ids]
        return VectorStoreQueryResult(nodes=nodes, similarities=similarities, ids=ordered_ids)

    def query(self, query: VectorStoreQuery, **kwargs: Any) -> VectorStoreQueryResult:
        mode = query.mode
        top_k = max(1, int(query.similarity_top_k or 10))
        fetch_k = max(top_k, int(query.hybrid_top_k or top_k * 2))
        eq_filter, filter_expr = translate_metadata_filters(query.filters)

        if mode == VectorStoreQueryMode.DEFAULT:
            if query.query_embedding is None:
                raise OriginChainDBError(
                    "VectorStoreQuery.query_embedding is required for DEFAULT query mode."
                )
            hits = self._client.vector_topk(
                self.collection_name,
                query.query_embedding,
                k=top_k,
                metric=self.metric,
                eq_filter=eq_filter,
                filter_expr=filter_expr,
            )
            return self._vector_hits_to_result(hits)

        if mode == VectorStoreQueryMode.TEXT_SEARCH:
            es_body = self._build_es_query_body(query.query_str, query.filters, size=top_k)
            es_payload = self._client.es_search(self._resolved_es_index(), es_body)
            return self._es_hits_to_result(es_payload, top_k=top_k)

        if mode in (VectorStoreQueryMode.HYBRID, VectorStoreQueryMode.SEMANTIC_HYBRID):
            vector_hits: list[dict[str, Any]] = []
            if query.query_embedding is not None:
                vector_hits = self._client.vector_topk(
                    self.collection_name,
                    query.query_embedding,
                    k=fetch_k,
                    metric=self.metric,
                    eq_filter=eq_filter,
                    filter_expr=filter_expr,
                )
            es_body = self._build_es_query_body(query.query_str, query.filters, size=fetch_k)
            es_payload = self._client.es_search(self._resolved_es_index(), es_body)
            return self._fuse_hybrid_rrf(
                vector_hits,
                es_payload,
                top_k=top_k,
                alpha=query.alpha,
            )

        raise OriginChainDBError(f"Unsupported VectorStoreQueryMode: {mode!r}")

    async def aquery(self, query: VectorStoreQuery, **kwargs: Any) -> VectorStoreQueryResult:
        mode = query.mode
        top_k = max(1, int(query.similarity_top_k or 10))
        fetch_k = max(top_k, int(query.hybrid_top_k or top_k * 2))
        eq_filter, filter_expr = translate_metadata_filters(query.filters)

        if mode == VectorStoreQueryMode.DEFAULT:
            if query.query_embedding is None:
                raise OriginChainDBError(
                    "VectorStoreQuery.query_embedding is required for DEFAULT query mode."
                )
            hits = await self._client.avector_topk(
                self.collection_name,
                query.query_embedding,
                k=top_k,
                metric=self.metric,
                eq_filter=eq_filter,
                filter_expr=filter_expr,
            )
            return self._vector_hits_to_result(hits)

        if mode == VectorStoreQueryMode.TEXT_SEARCH:
            es_body = self._build_es_query_body(query.query_str, query.filters, size=top_k)
            es_payload = await self._client.aes_search(self._resolved_es_index(), es_body)
            return self._es_hits_to_result(es_payload, top_k=top_k)

        if mode in (VectorStoreQueryMode.HYBRID, VectorStoreQueryMode.SEMANTIC_HYBRID):
            es_body = self._build_es_query_body(query.query_str, query.filters, size=fetch_k)
            if query.query_embedding is not None:
                vector_hits, es_payload = await asyncio.gather(
                    self._client.avector_topk(
                        self.collection_name,
                        query.query_embedding,
                        k=fetch_k,
                        metric=self.metric,
                        eq_filter=eq_filter,
                        filter_expr=filter_expr,
                    ),
                    self._client.aes_search(self._resolved_es_index(), es_body),
                )
            else:
                vector_hits = []
                es_payload = await self._client.aes_search(self._resolved_es_index(), es_body)

            return self._fuse_hybrid_rrf(
                vector_hits,
                es_payload,
                top_k=top_k,
                alpha=query.alpha,
            )

        raise OriginChainDBError(f"Unsupported VectorStoreQueryMode: {mode!r}")
