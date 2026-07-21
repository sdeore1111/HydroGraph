"""
HydroGraph backend - quick endpoint smoke test using FastAPI's
TestClient (runs the app in-process, no real server needed).
"""

import json

from fastapi.testclient import TestClient

from main import app


def main():
    # TestClient must be used as a context manager for FastAPI's
    # lifespan startup (model loading) to actually run.
    with TestClient(app) as client:
        print("=== GET /health ===")
        resp = client.get("/health")
        print(resp.status_code, resp.json())

        print("\n=== POST /network/generate ===")
        resp = client.post("/network/generate", json={"min_nodes": 8, "max_nodes": 12, "mode": "stressed"})
        print(resp.status_code)
        network = resp.json()
        print(f"Generated {len(network['nodes'])} nodes, {len(network['edges'])} edges")
        print(json.dumps(network["nodes"][0], indent=2))

        print("\n=== POST /network/predict ===")
        resp = client.post("/network/predict", json=network)
        print(resp.status_code)
        predictions = resp.json()
        print(json.dumps(predictions["predictions"][:3], indent=2))

        print("\n=== POST /network/compare ===")
        resp = client.post("/network/compare", json=network)
        print(resp.status_code)
        comparison = resp.json()
        print(f"naive_overflow_count: {comparison['naive_overflow_count']}")
        print(f"gnn_overflow_count:   {comparison['gnn_overflow_count']}")
        print(json.dumps(comparison["nodes"][:3], indent=2))


def overflow_variance_check(num_runs: int = 20, mode: str = "stressed"):
    """
    Calls /network/generate + /network/compare `num_runs` times and
    prints the overflow counts for each run - used to distinguish
    "the frontend has a bug always showing 0/0" from "0/0 was just
    normal run-to-run variance in a small sample of clicks."
    """
    with TestClient(app) as client:
        naive_hits = 0
        gnn_hits = 0

        print(f"=== {num_runs} generate+compare runs (mode={mode}) ===")
        for i in range(num_runs):
            network = client.post(
                "/network/generate",
                json={"min_nodes": 10, "max_nodes": 18, "mode": mode},
            ).json()
            cmp = client.post("/network/compare", json=network).json()

            naive_hits += cmp["naive_overflow_count"] > 0
            gnn_hits += cmp["gnn_overflow_count"] > 0

            print(
                f"run {i:2d} | nodes={len(network['nodes']):2d} | "
                f"naive_overflow={cmp['naive_overflow_count']} | "
                f"gnn_overflow={cmp['gnn_overflow_count']}"
            )

        print(f"\nRuns with naive overflow > 0: {naive_hits}/{num_runs} ({naive_hits / num_runs * 100:.0f}%)")
        print(f"Runs with gnn overflow > 0:   {gnn_hits}/{num_runs} ({gnn_hits / num_runs * 100:.0f}%)")


if __name__ == "__main__":
    main()
    print()
    overflow_variance_check()
