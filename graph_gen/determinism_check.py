from __future__ import annotations

import argparse
import hashlib
import json
from typing import Dict, Iterable, List, Tuple

from .generation import build_chunk_graph


def chunk_fingerprint(
    seed: int,
    circle_level: int,
    local_density: int,
    motorway_strength: int,
    constraint_strength: int,
    river_rarity: int,
    river_complexity: int,
    rail_strength: int,
    station_density: int,
    cx: int,
    cy: int,
) -> str:
    nodes, highway_edges, local_edges, rail_edges, stations = build_chunk_graph(
        seed,
        cx,
        cy,
        circle_level,
        local_density,
        motorway_strength,
        constraint_strength,
        river_rarity,
        river_complexity,
        rail_strength,
        station_density,
    )
    payload = {
        "nodes": [[round(x, 4), round(y, 4)] for x, y in nodes],
        "highway_edges": [list(edge) for edge in highway_edges],
        "local_edges": [list(edge) for edge in local_edges],
        "rail_edges": [list(edge) for edge in rail_edges],
        "stations": [list(station) for station in stations],
    }
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def iter_coords(radius: int) -> Iterable[Tuple[int, int]]:
    for cx in range(-radius, radius + 1):
        for cy in range(-radius, radius + 1):
            yield cx, cy


def build_snapshot(
    seed: int,
    circle_level: int,
    local_density: int,
    motorway_strength: int,
    constraint_strength: int,
    river_rarity: int,
    river_complexity: int,
    rail_strength: int,
    station_density: int,
    radius: int,
) -> Dict[str, str]:
    out: Dict[str, str] = {}
    for cx, cy in iter_coords(radius):
        out[f"{cx},{cy}"] = chunk_fingerprint(
            seed,
            circle_level,
            local_density,
            motorway_strength,
            constraint_strength,
            river_rarity,
            river_complexity,
            rail_strength,
            station_density,
            cx,
            cy,
        )
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Check deterministic chunk generation hashes.")
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--circle", type=int, default=100)
    parser.add_argument("--density", type=int, default=100)
    parser.add_argument("--motorway", type=int, default=100)
    parser.add_argument("--constraint", type=int, default=100)
    parser.add_argument("--rivers", type=int, default=45)
    parser.add_argument("--river-complexity", type=int, default=45)
    parser.add_argument("--rail-strength", type=int, default=60)
    parser.add_argument("--station-density", type=int, default=55)
    parser.add_argument("--radius", type=int, default=2)
    parser.add_argument("--write", type=str, default="")
    parser.add_argument("--compare", type=str, default="")
    args = parser.parse_args()

    snapshot = build_snapshot(
        args.seed,
        args.circle,
        args.density,
        args.motorway,
        args.constraint,
        args.rivers,
        args.river_complexity,
        args.rail_strength,
        args.station_density,
        args.radius,
    )

    # Self-consistency check in-process for quick regression confidence.
    snapshot_repeat = build_snapshot(
        args.seed,
        args.circle,
        args.density,
        args.motorway,
        args.constraint,
        args.rivers,
        args.river_complexity,
        args.rail_strength,
        args.station_density,
        args.radius,
    )
    if snapshot != snapshot_repeat:
        raise SystemExit("Determinism check failed: snapshot mismatch between repeated runs.")

    if args.compare:
        with open(args.compare, "r", encoding="utf-8") as handle:
            baseline = json.load(handle)
        if baseline != snapshot:
            changed = [key for key in snapshot.keys() if baseline.get(key) != snapshot.get(key)]
            print(f"Mismatch in {len(changed)} chunks. Example: {changed[:5]}")
            raise SystemExit(1)
        print("Determinism check passed against baseline.")
    else:
        print("Determinism check passed (self-consistency).")

    if args.write:
        with open(args.write, "w", encoding="utf-8") as handle:
            json.dump(snapshot, handle, indent=2, sort_keys=True)
        print(f"Wrote snapshot to {args.write}")


if __name__ == "__main__":
    main()
