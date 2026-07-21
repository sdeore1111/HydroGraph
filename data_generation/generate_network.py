"""
HydroGraph - Synthetic Wastewater Network Generator
Step 1: Generate manholes (nodes) with elevation, depth, and capacity.
"""

import json

import networkx as nx
import numpy as np

# Set a seed for reproducibility during development/testing.
# We can remove or randomize this later once the pipeline is verified.
RNG_SEED = 42
rng = np.random.default_rng(RNG_SEED)


def generate_manholes(
    num_nodes: int,
    area_size: float = 1000.0,
    capacity_range: tuple[float, float] = (18.0, 70.0),
) -> nx.Graph:
    """
    Generate a set of manhole nodes with randomized but physically
    plausible attributes.

    Args:
        num_nodes: number of manholes to generate.
        area_size: the network spans a square area of area_size x area_size
                    (in meters), used to place manholes in 2D space.
        capacity_range: (min, max) L/s a manhole can handle before
                    overflow. Lower values simulate a network under
                    more stress (see generate_dataset.py's "stressed"
                    generation mode).

    Returns:
        A NetworkX graph with nodes added (no edges yet).
    """
    G = nx.Graph()

    for node_id in range(num_nodes):
        # Random 2D position - determines distance between manholes later,
        # which feeds into pipe length.
        x = rng.uniform(0, area_size)
        y = rng.uniform(0, area_size)

        # Elevation: wastewater networks generally slope from high to low
        # ground toward an outlet. We'll use a gradient based on position
        # plus some noise, so the network has a natural "downhill" direction.
        base_elevation = 50.0 - (x + y) / (2 * area_size) * 40.0  # ranges ~10-50m
        elevation = base_elevation + rng.normal(0, 1.5)  # add local noise

        # Depth: how deep the manhole is buried (meters). Typically 1-6m.
        depth = rng.uniform(1.0, 6.0)

        # Capacity: max flow the manhole can handle before overflow (L/s).
        capacity = rng.uniform(*capacity_range)

        G.add_node(
            node_id,
            x=x,
            y=y,
            elevation=round(elevation, 2),
            depth=round(depth, 2),
            capacity=round(capacity, 2),
        )

    return G


def generate_pipes(
    G: nx.Graph,
    k_nearest: int = 5,
    min_slope: float = 0.001,
) -> nx.Graph:
    """
    Connect manholes with pipes, favoring downhill connections so the
    network behaves like a gravity sewer system.

    Approach:
        1. For each node, find its k nearest neighbors by 2D distance.
        2. Build a minimum spanning tree over those candidate edges,
           weighted to prefer short, downhill connections. This
           guarantees every node has a single connected path toward
           the lowest points in the network (no orphan manholes).
        3. Add a handful of extra nearby downhill edges on top of the
           tree for realism (a real network isn't a strict tree).

    Args:
        G: graph with nodes already created by generate_manholes().
        k_nearest: how many nearest neighbors to consider per node
                   when building candidate edges.
        min_slope: minimum pipe slope (m/m) enforced so every pipe has
                   at least a small physically-installable gravity fall.

    Returns:
        The same graph, now with pipe edges added.
    """
    node_ids = list(G.nodes())
    positions = np.array([(G.nodes[n]["x"], G.nodes[n]["y"]) for n in node_ids])
    elevations = np.array([G.nodes[n]["elevation"] for n in node_ids])

    # Pairwise distances between all nodes, used to find nearest neighbors.
    dist_matrix = np.linalg.norm(positions[:, None, :] - positions[None, :, :], axis=-1)

    candidate_graph = nx.Graph()
    candidate_graph.add_nodes_from(node_ids)

    for i, node_i in enumerate(node_ids):
        # Nearest neighbors of node_i, excluding itself.
        neighbor_order = np.argsort(dist_matrix[i])
        neighbor_order = neighbor_order[neighbor_order != i][:k_nearest]

        for j in neighbor_order:
            node_j = node_ids[j]
            if candidate_graph.has_edge(node_i, node_j):
                continue

            length = dist_matrix[i, j]
            elev_drop = elevations[i] - elevations[j]

            # Edge weight favors short, downhill connections: a steep
            # downhill drop lowers the cost, an uphill connection raises
            # it heavily so the spanning tree avoids pumping stations.
            uphill_penalty = 0.0 if elev_drop > 0 else abs(elev_drop) * 50.0
            weight = length + uphill_penalty

            candidate_graph.add_edge(node_i, node_j, weight=weight, length=length)

    # Spanning tree guarantees full connectivity with the cheapest
    # (shortest, most-downhill) set of edges.
    mst = nx.minimum_spanning_tree(candidate_graph, weight="weight")

    for node_i, node_j in mst.edges():
        _add_pipe(G, node_i, node_j, positions, elevations, node_ids, min_slope)

    # Sprinkle in a few extra downhill nearest-neighbor edges beyond the
    # tree so the network has some redundancy, like a real sewer system.
    extra_edge_budget = max(1, len(node_ids) // 10)
    added = 0
    for i, node_i in enumerate(node_ids):
        if added >= extra_edge_budget:
            break
        neighbor_order = np.argsort(dist_matrix[i])
        neighbor_order = neighbor_order[neighbor_order != i][:k_nearest]
        for j in neighbor_order:
            node_j = node_ids[j]
            if G.has_edge(node_i, node_j):
                continue
            if elevations[i] <= elevations[j]:
                continue  # only add clearly downhill extras
            _add_pipe(G, node_i, node_j, positions, elevations, node_ids, min_slope)
            added += 1
            break

    return G


def _add_pipe(G, node_i, node_j, positions, elevations, node_ids, min_slope):
    """Compute pipe attributes and add the edge to G."""
    i = node_ids.index(node_i)
    j = node_ids.index(node_j)

    length = float(np.linalg.norm(positions[i] - positions[j]))
    elev_drop = float(elevations[i] - elevations[j])
    slope = max(abs(elev_drop) / length, min_slope) if length > 0 else min_slope

    # Roughness: Manning's-style coefficient for pipe material, typically
    # ~0.011-0.015 for concrete/PVC sewer pipe.
    roughness = rng.uniform(0.011, 0.015)

    G.add_edge(
        node_i,
        node_j,
        length=round(length, 2),
        slope=round(slope, 5),
        roughness=round(roughness, 4),
    )


def simulate_flow(
    G: nx.Graph,
    base_inflow_range: tuple[float, float] = (1.0, 7.0),
) -> nx.Graph:
    """
    Simulate wastewater flow through the network using a simplified
    proportional flow model.

    Approach:
        1. Every node gets a small random base inflow (wastewater
           entering directly at that manhole, e.g. from connected homes).
        2. Nodes are processed from highest to lowest elevation, so a
           node's upstream contributions are always known before it's
           processed (this only works because pipes are downhill-only,
           which generate_pipes() already guarantees).
        3. At each node: total inflow = base inflow + water arriving
           from upstream pipes. Anything beyond the node's capacity
           becomes overflow and does NOT propagate further; only the
           capped amount continues downstream.
        4. If a node has multiple downhill pipes, outgoing flow is
           split proportionally to each pipe's slope (steeper pipes
           carry more flow). A node with no downhill pipe is an outlet.
        5. Each pipe's flow_rate is the amount that actually passed
           through it, and pressure_loss is a simplified head-loss
           estimate: rougher/longer pipes and flatter slopes lose more
           pressure for the same flow.

    Args:
        G: graph with nodes and pipes already created.
        base_inflow_range: (min, max) L/s of wastewater generated
                            directly at each manhole.

    Returns:
        The same graph, with flow_rate/overflow added to nodes and
        flow_rate/pressure_loss added to edges.
    """
    nodes_by_elevation = sorted(
        G.nodes(), key=lambda n: G.nodes[n]["elevation"], reverse=True
    )

    incoming_flow = {n: 0.0 for n in G.nodes()}
    base_inflow = {n: float(rng.uniform(*base_inflow_range)) for n in G.nodes()}

    for node in nodes_by_elevation:
        capacity = G.nodes[node]["capacity"]
        total_in = incoming_flow[node] + base_inflow[node]

        outflow = min(total_in, capacity)
        overflow = max(0.0, total_in - capacity)

        G.nodes[node]["base_inflow"] = round(base_inflow[node], 3)
        G.nodes[node]["flow_rate"] = round(total_in, 3)
        G.nodes[node]["overflow"] = round(overflow, 3)

        # Downhill neighbors are the only valid outgoing pipes (gravity flow).
        downhill_edges = [
            (node, nbr)
            for nbr in G.neighbors(node)
            if G.nodes[nbr]["elevation"] < G.nodes[node]["elevation"]
        ]

        if not downhill_edges:
            continue  # this node is an outlet; flow leaves the network here

        slopes = [G.edges[e]["slope"] for e in downhill_edges]
        slope_sum = sum(slopes)

        for (u, v), slope in zip(downhill_edges, slopes):
            share = slope / slope_sum
            pipe_flow = outflow * share

            edge = G.edges[u, v]
            length = edge["length"]
            roughness = edge["roughness"]
            pipe_slope = edge["slope"]

            # Simplified proportional head-loss estimate: longer, rougher
            # pipes lose more pressure; steeper slope helps flow move
            # more freely and reduces loss.
            pressure_loss = (roughness * length * pipe_flow) / (pipe_slope * 1000.0)

            edge["flow_rate"] = round(pipe_flow, 3)
            edge["pressure_loss"] = round(pressure_loss, 5)

            incoming_flow[v] += pipe_flow

    return G


def graph_to_dict(G: nx.Graph) -> dict:
    """
    Convert a graph (nodes, pipes, and all computed attributes) into
    the plain-dict JSON structure used both for single-network export
    and as one entry in a multi-network dataset:

        {
            "nodes": [{"id": ..., <node attrs>}, ...],
            "edges": [{"source": ..., "target": ..., <edge attrs>}, ...]
        }
    """
    return {
        "nodes": [
            {"id": node_id, **attrs} for node_id, attrs in G.nodes(data=True)
        ],
        "edges": [
            {"source": u, "target": v, **attrs} for u, v, attrs in G.edges(data=True)
        ],
    }


def export_to_json(G: nx.Graph, filepath: str) -> None:
    """
    Export a single graph to a JSON file, so it can be loaded later to
    build GNN training data (e.g. converted into a PyTorch Geometric
    Data object).
    """
    with open(filepath, "w") as f:
        json.dump(graph_to_dict(G), f, indent=2)


if __name__ == "__main__":
    # Quick manual test: generate 10 nodes and print their attributes
    # so we can visually verify this looks reasonable before moving on.
    G = generate_manholes(num_nodes=10)

    print(f"Generated {G.number_of_nodes()} manholes:\n")
    for node_id, attrs in G.nodes(data=True):
        print(f"Node {node_id}: {attrs}")

    G = generate_pipes(G)

    print(f"\nGenerated {G.number_of_edges()} pipes:\n")
    for u, v, attrs in G.edges(data=True):
        print(f"Pipe {u}-{v}: {attrs}")

    print(f"\nConnected: {nx.is_connected(G)}")

    G = simulate_flow(G)

    print("\nNode flow results:\n")
    for node_id, attrs in G.nodes(data=True):
        print(
            f"Node {node_id}: elev={attrs['elevation']}, capacity={attrs['capacity']}, "
            f"flow_rate={attrs['flow_rate']}, overflow={attrs['overflow']}"
        )

    print("\nPipe flow results:\n")
    for u, v, attrs in G.edges(data=True):
        print(f"Pipe {u}-{v}: flow_rate={attrs['flow_rate']}, pressure_loss={attrs['pressure_loss']}")

    output_path = "data_generation/sample_network.json"
    export_to_json(G, output_path)
    print(f"\nExported graph to {output_path}")