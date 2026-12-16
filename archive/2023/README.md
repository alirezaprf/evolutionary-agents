# January 2023 · Computational intelligence

These files preserve selected work from a team submission for the [EvolutionaryGames](https://github.com/HosseinZaredar/EvolutionaryGames) assignment. The class interfaces follow the supplied starter. The course engine and graphics stay with the upstream project.

| File | Contents |
| --- | --- |
| [nn.py](nn.py) | Original NumPy network with one scalar bias per layer |
| [controller.py.txt](controller.py.txt) | Verbatim excerpt of the normalization and steering methods in player.py |
| [operators.py.txt](operators.py.txt) | Verbatim excerpt of the mutation and crossover methods in evolution.py |
| [plotter.py](plotter.py) | Original plotting script using pandas and Matplotlib |
| [helicopter.txt](helicopter.txt) | 503 comma-separated rows of minimum, maximum and average fitness |

The excerpts depend on the assignment classes. Only the comparison test imports the original network. The plotting script is optional and expects this folder as its working directory.

## What's changed since the assignment?

The [current demo](../../evolution.py) keeps the 5 → 3 → 1 controller, sigmoid threshold, distance-based fitness, cubic selection weights and layer mutation. It replaces the game engine with a fixed twelve-gate simulation and scales horizontal progress by course length.

The original selection code sampled a pair once and reused it for many children. The demo samples parents independently for each child, passes on parent biases, keeps one champion and supports odd population sizes. A single seeded NumPy generator drives the run.

## Dates and attribution

The import commits use the archived files' modification times as author dates, rounded down to whole seconds. Committer dates record the actual imports. This is a recovered snapshot of shared coursework. Original Git history and individual line ownership are unavailable. The new simulator and presentation have separate, current commits.
