# Sprint 1 - Geometry Cleanup

## Objectives
- Reduce noisy scribbles and unrealistic micro-zigzags.
- Preserve connectivity while improving line quality.

## Planned Work
- Add max heading delta and min segment length constraints.
- Add post-pass cleanup:
  - prune short dead-end stubs
  - collapse near-collinear chains
  - merge near-duplicate nodes

## Acceptance Criteria
- Lower dead-end and tiny-segment rates versus Sprint 0 baseline.
- Fewer abrupt local-road turns at equal zoom.
