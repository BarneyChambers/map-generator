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

## Usage

- A graph is generated automatically when the app opens.
- Click the `Generate` button to create a new random highway graph.
# map-generator
