from __future__ import annotations

import time
from concurrent.futures import FIRST_COMPLETED, Future, ProcessPoolExecutor, wait
from typing import Dict, List, Optional, Tuple

from .config import WORKER_MAX_IN_FLIGHT, WORKER_PROCESSES
from .generation import build_chunk_graph

ChunkCoord = Tuple[int, int]
JobKey = Tuple[int, int, int]


def _generate_chunk_task(
    version: int,
    global_seed: int,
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
) -> Tuple[int, int, int, object, float]:
    started = time.perf_counter()
    chunk_data = build_chunk_graph(
        global_seed,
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
    elapsed_ms = (time.perf_counter() - started) * 1000.0
    return version, cx, cy, chunk_data, elapsed_ms


class ChunkWorkerPool:
    def __init__(self, processes: int = WORKER_PROCESSES, max_in_flight: int = WORKER_MAX_IN_FLIGHT) -> None:
        self._executor = ProcessPoolExecutor(max_workers=max(1, processes))
        self._max_in_flight = max(1, max_in_flight)
        self._futures: Dict[Future, JobKey] = {}
        self._in_flight: Dict[JobKey, Future] = {}

    def close(self) -> None:
        self._executor.shutdown(wait=False, cancel_futures=True)

    def clear_tracking(self) -> None:
        # Keep processes alive; cancel queued work and forget stale jobs.
        for fut in list(self._futures.keys()):
            fut.cancel()
        self._in_flight.clear()
        self._futures.clear()

    def in_flight_count(self) -> int:
        return len(self._futures)

    def has_in_flight(self, version: int, coord: ChunkCoord) -> bool:
        return (version, coord[0], coord[1]) in self._in_flight

    def submit(
        self,
        version: int,
        global_seed: int,
        circle_level: int,
        local_density: int,
        motorway_strength: int,
        constraint_strength: int,
        river_rarity: int,
        river_complexity: int,
        rail_strength: int,
        station_density: int,
        coord: ChunkCoord,
    ) -> bool:
        key: JobKey = (version, coord[0], coord[1])
        if key in self._in_flight:
            return False
        if len(self._futures) >= self._max_in_flight:
            return False
        fut = self._executor.submit(
            _generate_chunk_task,
            version,
            global_seed,
            circle_level,
            local_density,
            motorway_strength,
            constraint_strength,
            river_rarity,
            river_complexity,
            rail_strength,
            station_density,
            coord[0],
            coord[1],
        )
        self._futures[fut] = key
        self._in_flight[key] = fut
        return True

    def poll_completed(self, max_results: int) -> List[Tuple[int, int, int, object, float]]:
        if not self._futures or max_results <= 0:
            return []

        completed: List[Tuple[int, int, int, object, float]] = []
        pending = set(self._futures.keys())
        while pending and len(completed) < max_results:
            done, pending = wait(pending, timeout=0, return_when=FIRST_COMPLETED)
            if not done:
                break
            for fut in done:
                key = self._futures.pop(fut, None)
                if key is not None:
                    self._in_flight.pop(key, None)
                try:
                    version, cx, cy, chunk_data, elapsed_ms = fut.result()
                    completed.append((version, cx, cy, chunk_data, elapsed_ms))
                except Exception:
                    # Swallow worker failure for resilience; caller can continue.
                    continue
                if len(completed) >= max_results:
                    break
        return completed
