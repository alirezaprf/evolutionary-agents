![Evolutionary Agents](docs/images/cover.png)

# Evolutionary Agents

Can a neural network with just **20 parameters** fly through twelve gates? In the first generation, every agent misses the first opening. By generation 12, one has crossed the entire course.

This is a small neuroevolution experiment based on a 2023 computational intelligence team project. The [original network and training log](archive/2023/) sit alongside a new NumPy simulator and an offline flight replay.

**[Get the interactive replay](docs/example.html)** · Select **Download raw file** on GitHub and open the HTML file locally. It works offline without Python.

![Seed 0 replay with the first and final flight paths and a plot of best and median distance](docs/images/replay.png)

The orange line follows the best agent in generation 20. The cyan line ends where the first generation's best agent last flew safely. Drag the slider to inspect a gate or turn off **Sample paths** to compare just those two flights.

## Run an experiment

Use Python 3.11–3.13 and NumPy. From the repository root, create a virtual environment and activate it with `.venv\Scripts\Activate.ps1` on Windows or `source .venv/bin/activate` on macOS and Linux.

```sh
python -m venv .venv
# Activate the environment here
python -m pip install -r requirements.txt
python evolution.py
```

Open `replay.html` in a browser. Each run prints the best and median distances and writes a self-contained report. Give a second run its own filename to keep both.

```sh
python evolution.py --seed 3 --population 120 --generations 20 --mutation 0.1 --output seed3.html
```

## What evolves?

Each agent sees five numbers at every step. They represent the horizontal and vertical offsets to the next opening, progress along the course, height and vertical velocity.

1. **Steer.** Three sigmoid units feed one binary decision, accelerate up or down. Each layer shares a single bias, giving 18 weights and two biases.
2. **Score.** Every step moves the agent eight units forward. Its fitness is the last safe distance before hitting a gate or leaving the flight area.
3. **Breed.** The best controller survives. Parent selection favors longer flights in proportion to distance cubed. Each child inherits individual weights and biases from its parents.
4. **Vary.** Random newcomers and occasional mutations introduce new behavior. A mutation perturbs one layer's weights and its shared bias.

The [simulation](evolution.py) evaluates the active agents together. The [tests](test_evolution.py) compare the resulting steering decisions with the original network using identical weights and inputs.

## Results on the fixed course

With **seed 0**, the first finish occurs in generation **12**. The median reaches the finish in generation **17**. Other initial populations take different paths.

| Seed | Best distance at generation 20 | Median distance | Gates cleared by best |
| ---: | ---: | ---: | ---: |
| 0 | 5,760 | 5,760 | 12 / 12 |
| 1 | 5,760 | 3,832 | 12 / 12 |
| 2 | 5,760 | 5,760 | 12 / 12 |
| 3 | 2,872 | 2,392 | 5 / 12 |
| 4 | 5,760 | 5,760 | 12 / 12 |

These five runs used 120 agents and a 10% mutation probability. Training and evaluation used the same gates. Performance on unseen courses remains an open question.

## From the 2023 project

![Original helicopter fitness log showing 503 records with a peak of 69,816 at record 390](docs/images/log.svg)

The [helicopter log](archive/2023/helicopter.txt) records minimum, maximum and mean fitness. The highest value was **69,816** at record 390. The logger appended rows without marking run boundaries, so the horizontal axis counts records. The original course used different geometry and scoring distances from the new simulator.

See [archive notes](archive/2023/README.md) for the recovered files, implementation changes and dates.

## Tests

```sh
python -m unittest discover -v
```

## Credits and license

The original team submission used [EvolutionaryGames](https://github.com/HosseinZaredar/EvolutionaryGames), a course framework by [Hossein Zaredar](https://github.com/HosseinZaredar) and [Matin Tavakoli](https://github.com/MatinTavakoli), with thanks to [Parnian Rad](https://github.com/Parnian-Rad). The course engine, sprites and saved models are omitted.

The [MIT license](LICENSE) applies to the new simulator, replay and tests by [alirezaprf](https://github.com/alirezaprf). The recovered coursework retains its original authorship. The cover was generated with OpenAI's image generation tool. The replay screenshot and fitness chart come from the simulation and archived data.
