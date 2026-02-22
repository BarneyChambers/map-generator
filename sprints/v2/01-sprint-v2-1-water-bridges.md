# Sprint v2.1 - Water and Bridge Structure

## Objectives
- Introduce a deterministic river that shapes city form.
- Prevent local-road carpets from crossing water everywhere.
- Create sparse, intentional crossing bands that read like bridges.

## Planned Work
- Add river centerline and width field in world space.
- Fold river proximity into land buildability masks.
- Restrict local edge crossings over river except collector roads in bridge bands.
- Render river overlay so map silhouette reads geographically.

## Acceptance Criteria
- Continuous river feature is visible across many chunks.
- Local/residential roads avoid river interior.
- Crossings cluster at sparse locations instead of random everywhere.
- Output remains deterministic for fixed seed and sliders.
