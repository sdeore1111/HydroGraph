"""
HydroGraph backend - naive proportional flow baseline.

This is a deliberately unrealistic baseline used only for comparison
against the GNN in /network/compare: each node splits its outgoing
flow EVENLY across all downhill pipes (no slope-weighting) and never
caps flow at a node's capacity while propagating (no capacity
awareness) - overflow is only flagged afterward by comparing the
uncapped accumulated flow to capacity. This mirrors a naive "just
split it evenly and see who's over" approach an engineer might
reach for without a network-aware model, which is the point of
comparison.
"""

from schemas import NetworkIO


def naive_proportional_flow(network: NetworkIO) -> dict[int, float]:
    """
    Compute naive per-node flow: even split across downhill pipes,
    no capacity capping while propagating. Returns {node_id: flow_rate}.
    """
    nodes_by_id = {n.id: n for n in network.nodes}

    # Downhill adjacency: same topological rule as simulate_flow()
    # (a pipe only carries flow from higher to lower elevation), but
    # here flow is split evenly across those pipes instead of by slope.
    downhill_neighbors: dict[int, list[int]] = {n.id: [] for n in network.nodes}
    for e in network.edges:
        u, v = nodes_by_id[e.source], nodes_by_id[e.target]
        if u.elevation > v.elevation:
            downhill_neighbors[u.id].append(v.id)
        elif v.elevation > u.elevation:
            downhill_neighbors[v.id].append(u.id)
        # equal elevation: no valid gravity direction, pipe carries nothing here

    nodes_by_elevation = sorted(network.nodes, key=lambda n: n.elevation, reverse=True)

    incoming: dict[int, float] = {n.id: 0.0 for n in network.nodes}
    naive_flow: dict[int, float] = {}

    for node in nodes_by_elevation:
        base_inflow = node.base_inflow or 0.0
        total_in = incoming[node.id] + base_inflow

        naive_flow[node.id] = total_in  # uncapped - no capacity awareness

        neighbors = downhill_neighbors[node.id]
        if not neighbors:
            continue

        share = total_in / len(neighbors)
        for neighbor_id in neighbors:
            incoming[neighbor_id] += share

    return naive_flow
