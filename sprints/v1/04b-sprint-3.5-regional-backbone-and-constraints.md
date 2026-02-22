# Sprint 3.5 - Regional Backbone and Land Constraints

## Objectives
- Add persistent city-scale structure that spans many chunks.
- Make motorway placement independent of circles while remaining deterministic.
- Shape road growth with coarse land constraints so layouts feel less synthetic.

## Planned Work
- Add a deterministic regional backbone generator over macro tiles:
  - corridor chains that continue across chunk boundaries
  - optional ring-like arcs (not mandatory every region)
  - stable per-region motorway density target
- Add land-constraint mask sampling in world space:
  - passable zones
  - constrained zones (reduced local density)
  - blocked zones (no local growth)
- Add feeder policy:
  - each populated local district must connect to nearest arterial/motorway via collectors
  - cap feeder spacing to avoid isolated local "islands"
- Add morphology presets per macro district:
  - urban core, mixed urban, suburban
  - each preset controls spacing, connector frequency, and block irregularity

## Acceptance Criteria
- With low circles (e.g. <= 20%), visible motorway corridors still appear in most views.
- At least one major corridor traverses each macro region and continues across chunks.
- Local networks in visible chunks have deterministic feeder connections into arterial/motorway classes.
- Constraint zones visibly alter network density without breaking chunk seam continuity.

## Risks
- Over-constraining masks can create sparse voids.
- Backbone forcing can produce unnatural straightness if not blended.

## Mitigations
- Use soft scoring for corridor selection, not hard lines everywhere.
- Keep deterministic jitter and curvature constraints per corridor segment.
- Validate with snapshot comparisons at multiple zoom levels.
