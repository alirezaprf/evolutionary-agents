"""Evolve a population of tiny 5 → 3 → 1 flight controllers."""

import argparse
import json
from pathlib import Path

import numpy as np


HEIGHT = 720
SPEED = 8
SPACING = 480
RADIUS = 115  # Half the opening at each gate
CENTERS = (300, 410, 320, 220, 310, 445, 420, 290, 235, 350, 470, 365)
FINISH = SPACING * len(CENTERS)
# Each row holds 15 input weights, one shared hidden bias, 3 output
# weights and one output bias, in that order.
LAYERS = ((0, 15), (16, 19))


def initialize(rng, size):
    genes = rng.random((size, 20)) - 0.5
    genes[:, [15, 19]] = rng.standard_normal((size, 2)) - 0.5
    return genes


def steer(genes, inputs):
    weights = genes[:, :15].reshape(-1, 3, 5)
    hidden = np.einsum("ijk,ik->ij", weights, inputs) + genes[:, 15:16]
    hidden = 1 / (1 + np.exp(-hidden))
    output = (genes[:, 16:19] * hidden).sum(axis=1) + genes[:, 19]
    # The original sigmoid(output) >= 0.5 is equivalent to output >= 0.
    return np.where(output >= 0, 1, -1)


def fly(genes):
    """Return each agent's last safe distance and altitude at every step."""
    size = len(genes)
    paths = np.full((size, FINISH // SPEED + 1), np.nan)
    paths[:, 0] = 275
    velocity = np.zeros(size)
    distance = np.zeros(size, dtype=int)
    alive = np.arange(size)
    for step, x in enumerate(range(0, FINISH, SPEED)):
        gate = x // SPACING
        y = paths[alive, step]
        inputs = np.empty((len(alive), 5))
        inputs[:, 0] = (SPACING - x % SPACING) / 1280
        inputs[:, 1] = (CENTERS[gate] - y) / HEIGHT
        inputs[:, 2] = x / FINISH
        inputs[:, 3] = y / HEIGHT
        inputs[:, 4] = velocity[alive] / 10

        velocity[alive] -= 0.15 * steer(genes[alive], inputs)
        y = y + velocity[alive]
        safe = (y >= 0) & (y <= HEIGHT)
        if (x + SPEED) % SPACING == 0:
            safe &= abs(y - CENTERS[gate]) <= RADIUS
        alive = alive[safe]
        if not len(alive):
            break
        paths[alive, step + 1] = y[safe]
        distance[alive] = x + SPEED
    return distance, paths


def offspring(rng, genes, fitness, mutation):
    """Sample by cubed distance and cross over each parameter independently."""
    n = len(genes)
    scores = fitness.astype(float) ** 3
    probabilities = scores / scores.sum() if scores.any() else None
    a, b = rng.choice(n, size=(2, n), p=probabilities)
    children = np.where(rng.random(genes.shape) < 0.5, genes[a], genes[b])
    immigrants = rng.random(n) < 0.05
    children[immigrants] = initialize(rng, immigrants.sum())
    for i in np.flatnonzero(rng.random(n) < mutation):
        start, bias = LAYERS[rng.integers(2)]
        children[i, start:bias] += rng.normal(-0.08, 0.08, bias - start)
        children[i, bias] += rng.uniform(-0.05, 0.05)
    children[0] = genes[fitness.argmax()]
    return children


def train(seed=0, population=120, generations=20, mutation=0.1):
    if population < 2 or generations < 1 or seed < 0 or not 0 <= mutation <= 1:
        raise ValueError("Use population >= 2, generations >= 1, seed >= 0 and mutation in [0, 1].")
    rng = np.random.default_rng(seed)
    genes = initialize(rng, population)
    history = []
    traces = []
    for generation in range(generations):
        fitness, paths = fly(genes)
        best = int(fitness.argmax())
        history.append([int(fitness[best]), float(np.median(fitness))])
        if generation in (0, generations - 1):
            # Include the champion first, then a sample of the same population.
            order = [best] + [i for i in range(population) if i != best][:23]
            traces.append([paths[i, :fitness[i] // SPEED + 1].round(1).tolist() for i in order])
        if generation + 1 < generations:
            genes = offspring(rng, genes, fitness, mutation)
    return dict(seed=seed, population=population, mutation=mutation, height=HEIGHT,
                gates=CENTERS, radius=RADIUS, spacing=SPACING, speed=SPEED,
                history=history, traces=traces)


def save_report(report, path):
    template = Path(__file__).with_name("replay.html.in").read_text(encoding="utf-8")
    payload = json.dumps(report, allow_nan=False, separators=(",", ":"))
    path.write_text(template.replace("__RUN_DATA__", payload), encoding="utf-8", newline="\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--population", type=int, default=120)
    parser.add_argument("--generations", type=int, default=20)
    parser.add_argument("--mutation", type=float, default=0.1)
    parser.add_argument("--output", type=Path, default=Path("replay.html"))
    args = parser.parse_args()
    try:
        run = train(args.seed, args.population, args.generations, args.mutation)
    except ValueError as exc:
        parser.error(str(exc))
    for gen, (best, median) in enumerate(run["history"], 1):
        print(f"Generation {gen:3}   best {best:4}   median {median:4.0f}")
    save_report(run, args.output)
    print(f"Open {args.output.resolve().as_uri()}")


if __name__ == "__main__":
    main()
