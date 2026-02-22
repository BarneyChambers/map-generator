# Road Realism Sprint Plan (Updated)

## Goal
Make the generator read as a believable city system (regional freeways + feeders + neighborhoods), while preserving deterministic chunks and smooth interaction.

## Current State
- Core hierarchy, seam handling, and async generation are in place.
- Visual realism gap is now mostly city-scale structure and morphology consistency.

## Updated Sprint Sequence

### Sprint 0 - Baseline and Safety Rails
- Feature flags, deterministic snapshot mode, and debug HUD metrics.

### Sprint 1 - Geometry Cleanup
- Reduce micro-zigzags and degenerate geometry.
- Prune tiny stubs and collapse noisy chains.

### Sprint 2 - Road Hierarchy
- Maintain 4 road classes with class-specific generation/rendering.
- Add class distribution checks so hierarchy stays city-like across chunks.

### Sprint 3 - District Direction Fields
- Add district-scale directional coherence and gradual transitions.
- Drive spacing, curvature, and local density from low-frequency fields.

### Sprint 3.5 - Regional Backbone and Land Constraints (New)
- Build deterministic multi-chunk freeway backbones (radial/corridor/orbital tendencies).
- Add coarse land-constraint masks (e.g. open/limited/blocked zones).
- Force collector/arterial feeders from neighborhoods to backbone.

### Sprint 4 - Block-First Local Streets
- Generate parcel-like blocks from major-road skeleton.
- Derive local streets from block boundaries with controlled connector budgets.

### Sprint 5 - Intersection and Junction Pass
- Normalize junction geometry and improve merge/ramp readability.
- Ensure class-aware transitions at intersection approaches.

### Sprint 6 - Multi-Scale Rendering
- Keep low zoom legible and high zoom detailed.
- Preserve class readability without visual clutter.

### Sprint 7 - Seam Continuity
- Enforce cross-chunk continuation of heading/class/spacing.
- Remove seam artifacts without over-densifying borders.

### Sprint 8 - Performance Hardening
- Profile stage timings and preserve frame pacing under load.
- Tune worker queue, cache policies, and generation budgets.

## Exit Criteria
- Motorway/arterial corridors are visible across many chunks, including low circle settings.
- Local roads connect to major roads smoothly with minimal isolated pockets.
- Chunk seams are not visually identifiable during pan/zoom.
- Interaction remains responsive on target hardware.
