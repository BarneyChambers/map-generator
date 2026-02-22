# Sprint 2 - Road Hierarchy

## Objectives
- Introduce a realistic road-class hierarchy.
- Render classes with clear visual distinction.

## Planned Work
- Replace 2-class edges with 4 classes:
  - motorway
  - arterial
  - collector
  - residential
- Add class-specific generation constraints (spacing, curvature, crossing).
- Update rendering widths/colors/casing by road class.
- Add deterministic class coverage targets per chunk/macro-region:
  - motorway minimum corridor presence
  - arterial continuity score
  - collector-to-residential ratio bounds

## Acceptance Criteria
- Visual hierarchy is readable at normal zoom.
- Connectivity remains robust across chunks.
- Class distribution stays within target bands across visible chunks.
