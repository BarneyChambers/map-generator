# Sprint 0 - Baseline and Safety Rails

## Objectives
- Establish safe instrumentation before algorithmic changes.
- Make visual A/B comparisons reproducible.
- Keep runtime behavior unchanged when flags are off.

## Scope
- Add feature flags to `graph_gen/config.py`.
- Add deterministic snapshot controls in `graph_gen/app.py`.
- Add chunk metrics helper in `graph_gen/generation.py`.
- Show chunk metrics in the existing performance HUD.

## Deliverables
- `ENABLE_CHUNK_DEBUG_STATS` flag.
- `ENABLE_SNAPSHOT_MODE` and snapshot constants (seed, zoom, offsets, circle level).
- `chunk_debug_stats(chunk_data)` helper returning:
  - node count
  - highway edge count
  - local edge count
  - isolated node count
  - dead-end count
  - intersection count
  - local component count
- HUD lines for aggregated visible-chunk metrics.

## Acceptance Criteria
- App launches with no behavior change by default.
- With performance HUD on, chunk metrics are visible and stable.
- Snapshot mode can reset to deterministic camera/world state for visual comparison.

## Risks
- HUD updates can add overhead if metric computation is too expensive.
- Snapshot mode can confuse manual testing if accidentally left enabled.

## Mitigations
- Keep metric calculations lightweight and bounded to visible chunks.
- Gate all Sprint 0 additions behind config flags.

## Status
- [x] Added feature flags and snapshot constants in `graph_gen/config.py`.
- [x] Added `chunk_debug_stats(chunk_data)` in `graph_gen/generation.py`.
- [x] Added aggregated chunk debug lines to performance HUD in `graph_gen/app.py`.
- [x] Added deterministic snapshot wiring in `graph_gen/app.py`:
  - startup state support when `ENABLE_SNAPSHOT_MODE` is on
  - `F5` reset to deterministic snapshot seed/camera/zoom/circle level
  - world-mutating controls disabled while snapshot mode is enabled
