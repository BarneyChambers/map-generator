# Highway Graph Generator

Simple Python desktop app that generates a white, city-highway-style graph on a black background.

## Project Structure

```text
graph-gen/
  main.py                 # Thin entrypoint
  graph_gen/
    app.py                # Runtime loop and input handling
    config.py             # Constants and type aliases
    geometry.py           # Math and geometric helpers
    generation.py         # Procedural chunk/road generation
    rendering.py          # Drawing and UI widgets
```

## Setup

```bash
python -m pip install -r requirements.txt
```

## Run

```bash
python main.py
```

## Determinism Check

Use the determinism harness to verify chunk generation stability after algorithm changes:

```bash
python -m graph_gen.determinism_check --seed 1 --circle 35 --density 100 --motorway 100 --constraint 100 --rivers 45 --river-complexity 45 --rail-strength 60 --station-density 55 --radius 1
```

Suggested regression matrix:
- quick sanity: `radius 0` on 2-3 seeds
- integration confidence: `radius 1` on 2 seeds
- deeper confidence before release: `radius 2` on 1 seed

## Usage

- A graph is generated automatically when the app opens.
- Click the `Generate` button to create a new random highway graph.
# map-generator
