# Sprint 4 - Block-First Generation

## Objectives
- Shift local street generation toward realistic block parcels.

## Planned Work
- Derive coarse block cells from major roads.
- Subdivide cells by district rules.
- Build local streets from block boundaries and controlled connectors.
- Enforce feeder connectors from block networks to nearest arterial/motorway.
- Add anti-island policy: each retained local component must have deterministic major-road access.

## Acceptance Criteria
- Blocks are coherent and map-like.
- Fewer isolated random local-road fragments.
- Most visible local roads connect to higher-order roads via collectors.
