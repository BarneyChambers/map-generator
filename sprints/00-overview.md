# Road Realism Sprint Plan

## Goal
Make generated roads and intersections look more like real map tiles while preserving deterministic generation, chunk stitching, and interactive performance.

## Sprint Sequence

### Sprint 0 - Baseline and Safety Rails
- Add feature flags for staged rollout.
- Add deterministic snapshot mode for visual comparisons.
- Add per-chunk debug metrics and expose them in HUD.

### Sprint 1 - Geometry Cleanup
- Constrain heading change and minimum segment lengths.
- Add post-pass cleanup for stubs, near-collinear chains, and near-duplicate nodes.

### Sprint 2 - Hierarchy Model
- Move from 2 road classes to 4 classes.
- Encode class-specific generation and rendering rules.

### Sprint 3 - District Direction Fields
- Add low-frequency orientation fields and district blending.
- Use district parameters to shape spacing, curvature, and density.

### Sprint 4 - Block-First Local Streets
- Generate coherent blocks/cells and derive local roads from boundaries.

### Sprint 5 - Intersection and Junction Pass
- Normalize intersections and support roundabout/ramp patterns.

### Sprint 6 - Multi-Scale Rendering
- Add zoom-aware simplification and class-dependent visibility.

### Sprint 7 - Seam Continuity
- Carry class/heading hints at chunk boundaries for smoother cross-chunk continuation.

### Sprint 8 - Performance Hardening
- Profile each stage, cache reusable intermediates, and tune worker budgets.
