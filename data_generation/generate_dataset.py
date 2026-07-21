"""
HydroGraph - Batch dataset generator.

Generates many separate synthetic wastewater networks (varying size)
and saves them as a list of graphs in a single JSON file, so the GNN
can be trained/validated/tested on genuinely different network
topologies instead of one 10-node graph.

RNG note: generate_network.rng is created ONCE at module import
(seed=42) and its state advances across every call to
generate_manholes()/generate_pipes()/simulate_flow(). Looping those
functions here does NOT produce duplicate networks - each call draws
fresh random values from the same advancing generator. The fixed seed
only makes the *entire batch* reproducible run-to-run.

Mixed generation mode: earlier testing showed that with generous
capacity relative to inflow, overflow essentially never happens (0/100
graphs) - useless as a training signal for the "minimize overflow"
objective. A first fix (single "normal" setting) got ~24% of graphs
to overflow. To get a stronger, more balanced overflow signal without
making every network implausibly overloaded, each graph here is
randomly generated under one of two settings:
  - "normal": same capacity/inflow ranges as the single-mode dataset.
  - "stressed": tighter capacity margins and higher inflow, simulating
    a network under heavier load (e.g. wet-weather / infiltration
    conditions). Roughly 4x more likely to produce an overflow node.
The two modes are randomly interleaved (not grouped) in the final
dataset, and each graph is tagged with which mode produced it - purely
for our own debugging/analysis, not as a model input feature.
"""

import json

from generate_network import generate_manholes, generate_pipes, graph_to_dict, rng, simulate_flow

NUM_GRAPHS = 800
MIN_NODES = 8
MAX_NODES = 20
OUTPUT_PATH = "data_generation/dataset.json"

# (capacity_range, base_inflow_range) per mode.
MODE_SETTINGS = {
    "normal": {"capacity_range": (18.0, 70.0), "base_inflow_range": (1.0, 7.0)},
    "stressed": {"capacity_range": (14.0, 55.0), "base_inflow_range": (2.0, 7.0)},
}


def generate_dataset(num_graphs: int, min_nodes: int, max_nodes: int) -> list[dict]:
    dataset = []

    for _ in range(num_graphs):
        # Randomly interleaved, ~50/50 mode choice per graph (not
        # grouped in blocks), so train/val/test splits each end up
        # with a mix of both regimes rather than one split skewing
        # toward "normal" or "stressed" networks.
        mode = "normal" if rng.uniform() < 0.5 else "stressed"
        settings = MODE_SETTINGS[mode]

        num_nodes = int(rng.integers(min_nodes, max_nodes + 1))

        G = generate_manholes(num_nodes=num_nodes, capacity_range=settings["capacity_range"])
        G = generate_pipes(G)
        G = simulate_flow(G, base_inflow_range=settings["base_inflow_range"])

        graph_dict = graph_to_dict(G)
        graph_dict["mode"] = mode  # metadata only - not a model input feature
        dataset.append(graph_dict)

    return dataset


def print_summary(dataset: list[dict]) -> None:
    node_counts = [len(g["nodes"]) for g in dataset]
    all_flow_rates = [n["flow_rate"] for g in dataset for n in g["nodes"]]
    overflow_graphs = sum(
        1 for g in dataset if any(n["overflow"] > 0 for n in g["nodes"])
    )

    # Sanity check that the shared, advancing RNG actually produced
    # distinct networks rather than near-copies.
    unique_node_counts = len(set(node_counts))
    unique_first_elevations = len({g["nodes"][0]["elevation"] for g in dataset})

    print(f"Generated {len(dataset)} networks\n")
    print(f"Nodes per graph:  min={min(node_counts)}, max={max(node_counts)}, "
          f"avg={sum(node_counts) / len(node_counts):.1f}")
    print(f"flow_rate:        min={min(all_flow_rates):.3f}, max={max(all_flow_rates):.3f}, "
          f"avg={sum(all_flow_rates) / len(all_flow_rates):.3f}")
    print(f"Graphs with overflow: {overflow_graphs} / {len(dataset)} "
          f"({overflow_graphs / len(dataset) * 100:.1f}%)")

    print("\nBreakdown by generation mode:")
    for mode in MODE_SETTINGS:
        mode_graphs = [g for g in dataset if g["mode"] == mode]
        mode_overflow = sum(1 for g in mode_graphs if any(n["overflow"] > 0 for n in g["nodes"]))
        print(f"  {mode:9s}: {len(mode_graphs):3d} graphs, "
              f"{mode_overflow:3d} with overflow "
              f"({mode_overflow / len(mode_graphs) * 100:.1f}%)")

    print(f"\nVariety check: {unique_node_counts} distinct node-counts, "
          f"{unique_first_elevations} distinct values for node-0 elevation "
          f"across all {len(dataset)} graphs (confirms RNG is producing "
          f"different networks, not copies)")


if __name__ == "__main__":
    dataset = generate_dataset(NUM_GRAPHS, MIN_NODES, MAX_NODES)

    with open(OUTPUT_PATH, "w") as f:
        json.dump(dataset, f, indent=2)

    print(f"Saved dataset to {OUTPUT_PATH}\n")
    print_summary(dataset)
