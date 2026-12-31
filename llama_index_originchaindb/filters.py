"""Translate LlamaIndex MetadataFilters into OriginChainDB typed_v1 and ES Query DSL."""

from __future__ import annotations

from typing import Any

from llama_index.core.vector_stores.types import (
    FilterCondition,
    FilterOperator,
    MetadataFilter,
    MetadataFilters,
)

from llama_index_originchaindb.client import OriginChainDBError


def _translate_single_filter_typed(mf: MetadataFilter) -> dict[str, Any]:
    key = mf.key
    val = mf.value
    op = mf.operator

    if op == FilterOperator.EQ:
        return {key: {"$eq": val}}
    if op == FilterOperator.NE:
        return {key: {"$ne": val}}
    if op == FilterOperator.GT:
        return {key: {"$gt": val}}
    if op == FilterOperator.GTE:
        return {key: {"$gte": val}}
    if op == FilterOperator.LT:
        return {key: {"$lt": val}}
    if op == FilterOperator.LTE:
        return {key: {"$lte": val}}
    if op == FilterOperator.IN:
        items = list(val) if isinstance(val, (list, tuple, set)) else [val]
        return {key: {"$in": items}}
    if op == FilterOperator.NIN:
        items = list(val) if isinstance(val, (list, tuple, set)) else [val]
        return {key: {"$nin": items}}
    if op == FilterOperator.CONTAINS:
        # OriginChainDB typed_v1 list membership matches scalar against stored list via $eq
        return {key: {"$eq": val}}
    if op == FilterOperator.ANY:
        items = list(val) if isinstance(val, (list, tuple, set)) else [val]
        return {key: {"$in": items}}
    if op == FilterOperator.ALL:
        items = list(val) if isinstance(val, (list, tuple, set)) else [val]
        return {"$and": [{key: {"$eq": item}} for item in items]}
    if op == FilterOperator.IS_EMPTY:
        return {key: {"$exists": False}}
    raise OriginChainDBError(f"Unsupported MetadataFilter operator for vector filter: {op!r}")


def _translate_group_typed(filters: MetadataFilters) -> dict[str, Any]:
    children: list[dict[str, Any]] = []
    for item in filters.filters:
        if isinstance(item, MetadataFilters):
            children.append(_translate_group_typed(item))
        elif isinstance(item, MetadataFilter):
            children.append(_translate_single_filter_typed(item))

    if not children:
        return {}

    cond = filters.condition or FilterCondition.AND
    if cond == FilterCondition.NOT:
        inner = children[0] if len(children) == 1 else {"$and": children}
        return {"$not": inner}
    if len(children) == 1:
        return children[0]
    if cond == FilterCondition.OR:
        return {"$or": children}
    return {"$and": children}


def translate_metadata_filters(
    filters: MetadataFilters | None,
) -> tuple[dict[str, Any] | None, dict[str, Any] | None]:
    """Translate LlamaIndex ``MetadataFilters`` into OriginChainDB ``(filter, filter_expr)``.

    Returns ``(eq_filter, None)`` when every filter is a top-level ``AND`` of unique-key
    ``EQ`` scalar predicates (OriginChainDB's ``legacy_eq_map`` fast path), or
    ``(None, filter_expr)`` using OriginChainDB's ``typed_v1`` operator grammar otherwise.
    Never returns both non-None, respecting OriginChainDB's single-dialect rule.
    """
    if filters is None or not filters.filters:
        return None, None

    cond = filters.condition or FilterCondition.AND
    if cond == FilterCondition.AND and all(
        isinstance(f, MetadataFilter)
        and f.operator == FilterOperator.EQ
        and not isinstance(f.value, (list, dict))
        for f in filters.filters
    ):
        keys = [f.key for f in filters.filters if isinstance(f, MetadataFilter)]
        if len(set(keys)) == len(keys):
            eq_map = {
                f.key: f.value for f in filters.filters if isinstance(f, MetadataFilter)
            }
            return eq_map, None

    expr = _translate_group_typed(filters)
    return (None, expr) if expr else (None, None)


def _translate_single_filter_es(mf: MetadataFilter) -> dict[str, Any]:
    key = mf.key
    val = mf.value
    op = mf.operator

    if op in (FilterOperator.EQ, FilterOperator.CONTAINS):
        return {"term": {key: val}}
    if op == FilterOperator.NE:
        return {"bool": {"must_not": [{"term": {key: val}}]}}
    if op == FilterOperator.GT:
        return {"range": {key: {"gt": val}}}
    if op == FilterOperator.GTE:
        return {"range": {key: {"gte": val}}}
    if op == FilterOperator.LT:
        return {"range": {key: {"lt": val}}}
    if op == FilterOperator.LTE:
        return {"range": {key: {"lte": val}}}
    if op in (FilterOperator.IN, FilterOperator.ANY):
        items = list(val) if isinstance(val, (list, tuple, set)) else [val]
        return {"terms": {key: items}}
    if op == FilterOperator.NIN:
        items = list(val) if isinstance(val, (list, tuple, set)) else [val]
        return {"bool": {"must_not": [{"terms": {key: items}}]}}
    if op == FilterOperator.ALL:
        items = list(val) if isinstance(val, (list, tuple, set)) else [val]
        return {"bool": {"filter": [{"term": {key: item}} for item in items]}}
    if op in (FilterOperator.TEXT_MATCH, FilterOperator.TEXT_MATCH_INSENSITIVE):
        return {"match": {key: {"query": str(val)}}}
    if op == FilterOperator.IS_EMPTY:
        return {"bool": {"must_not": [{"exists": {"field": key}}]}}
    raise OriginChainDBError(f"Unsupported MetadataFilter operator for BM25 filter: {op!r}")


def translate_metadata_filters_to_es(
    filters: MetadataFilters | None,
) -> dict[str, Any] | None:
    """Translate LlamaIndex ``MetadataFilters`` into an Elasticsearch Query DSL bool clause."""
    if filters is None or not filters.filters:
        return None

    clauses: list[dict[str, Any]] = []
    for item in filters.filters:
        if isinstance(item, MetadataFilters):
            sub = translate_metadata_filters_to_es(item)
            if sub is not None:
                clauses.append(sub)
        elif isinstance(item, MetadataFilter):
            clauses.append(_translate_single_filter_es(item))

    if not clauses:
        return None

    cond = filters.condition or FilterCondition.AND
    if cond == FilterCondition.NOT:
        return {"bool": {"must_not": clauses}}
    if cond == FilterCondition.OR:
        return {"bool": {"should": clauses, "minimum_should_match": 1}}
    if len(clauses) == 1:
        return clauses[0]
    return {"bool": {"filter": clauses}}
