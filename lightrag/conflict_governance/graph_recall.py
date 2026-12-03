"""Bounded graph evidence hints for the issue judge, never verdicts."""

from lightrag.constants import GRAPH_FIELD_SEP


async def source_neighbors(graph, claims, origin):
    subjects = list(dict.fromkeys(c["subject"] for c in claims if c.get("subject")))[:8]
    if graph is None or not subjects:
        return []
    nodes = await graph.get_nodes_batch(subjects)
    if not nodes:
        return []
    # A company-wide hub may have thousands of edges. Its own sources still
    # provide hints, but expanding every edge would dominate a small import.
    degrees = await graph.node_degrees_batch(list(nodes))
    expandable = [name for name in nodes if 0 < degrees.get(name, 0) <= 12]
    edges = await graph.get_nodes_edges_batch(expandable) if expandable else {}
    pairs = list(
        dict.fromkeys(
            pair for adjacent in edges.values() for pair in map(tuple, adjacent)
        )
    )[:24]
    relations = (
        await graph.get_edges_batch([{"src": a, "tgt": b} for a, b in pairs])
        if pairs
        else {}
    )
    result = []
    for record in [*relations.values(), *nodes.values()]:
        for chunk_id in (record.get("source_id") or "").split(GRAPH_FIELD_SEP)[:6]:
            if chunk_id and chunk_id != origin and chunk_id not in result:
                result.append(chunk_id)
                if len(result) == 24:
                    return result
    return result
