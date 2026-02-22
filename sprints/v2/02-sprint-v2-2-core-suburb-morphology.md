# Sprint v2.2 - Core vs Suburb Morphology

## Objectives
- Make road texture vary by urban intensity (core, inner city, outskirts).
- Reduce uniform-density look across chunks.
- Improve hierarchy readability by changing spacing/connectivity with centrality.

## Planned Work
- Add deterministic city-center field in world space.
- Scale local density, spacing, and degree budgets by centrality.
- Increase central connectivity while allowing looser suburban fabric.
- Tune feeder distance and local keep rates by morphology.

## Acceptance Criteria
- City core appears denser with tighter spacing and more connected local mesh.
- Outskirts appear looser with larger spacing and fewer dense loops.
- Morphology transitions smoothly across chunk boundaries.
- Pan/zoom interaction remains responsive.
