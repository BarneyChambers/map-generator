# Sprint v2.3 - Cartographic Legibility

## Objectives
- Improve readability so map looks like a map at multiple zoom levels.
- Reduce far-zoom local-road clutter.
- Emphasize hierarchy and land context.

## Planned Work
- Tighten zoom thresholds for local/residential edge rendering.
- Keep collector visibility at mid zoom while suppressing noisy residential detail.
- Add lightweight land tint overlay (river) before roads.
- Preserve performance through simple, low-cost overlay rendering.

## Acceptance Criteria
- At far zoom, motorway/arterial network reads clearly.
- Residential clutter is reduced until zoom-in.
- Water context remains visible without UI lag.
- Cached chunk rendering behavior remains stable.
