import importlib.util
import tempfile
import unittest
from pathlib import Path

import numpy as np

import evolution as sim


class ControllerTests(unittest.TestCase):
    def test_batch_matches_2023_forward_pass(self):
        path = Path(__file__).parent / "archive/2023/nn.py"
        spec = importlib.util.spec_from_file_location("original_nn", path)
        original = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(original)
        model = original.NeuralNetwork([5, 3, 1])
        rng = np.random.default_rng(42)
        genes = sim.initialize(rng, 32)
        signals = rng.normal(size=(32, 5))
        expected = []
        for g, signal in zip(genes, signals):
            model.layers = [original.Layer(g[:15].reshape(3, 5), g[15]),
                            original.Layer(g[16:19].reshape(1, 3), g[19])]
            expected.append(1 if model.forward(signal).item() >= 0.5 else -1)
        np.testing.assert_array_equal(sim.steer(genes, signals), expected)

    def test_zero_output_steers_up_and_misses_first_gate(self):
        genes = np.zeros((1, 20))
        distance, paths = sim.fly(genes)
        self.assertEqual(distance[0], sim.SPACING - sim.SPEED)
        self.assertAlmostEqual(paths[0, 1], 274.85)
        self.assertTrue(np.isnan(paths[0, sim.SPACING // sim.SPEED]))

    def test_offspring_preserve_one_champion_and_leave_parents_intact(self):
        rng = np.random.default_rng(9)
        genes = sim.initialize(rng, 17)
        saved = genes.copy()
        children = sim.offspring(rng, genes, np.arange(17), 1)
        np.testing.assert_array_equal(genes, saved)
        np.testing.assert_array_equal(children[0], genes[-1])
        self.assertEqual(children.shape, genes.shape)

    def test_no_fitness_still_produces_finite_children(self):
        rng = np.random.default_rng(8)
        children = sim.offspring(rng, sim.initialize(rng, 5), np.zeros(5), 0.1)
        self.assertTrue(np.isfinite(children).all())


class ReplayTests(unittest.TestCase):
    def test_repeatable(self):
        self.assertEqual(sim.train(9, 15, 4), sim.train(9, 15, 4))

    def test_default_run(self):
        report = sim.train()
        best = [row[0] for row in report["history"]]
        self.assertEqual(best, sorted(best))
        self.assertEqual(best[0], 472)
        self.assertEqual(best.index(sim.FINISH) + 1, 12)
        champion = report["traces"][-1][0]
        self.assertEqual(len(champion), sim.FINISH // sim.SPEED + 1)
        for i, center in enumerate(sim.CENTERS, 1):
            self.assertLessEqual(abs(champion[i * sim.SPACING // sim.SPEED] - center),
                                 sim.RADIUS)

    def test_one_generation_report(self):
        report = sim.train(generations=1)
        self.assertEqual(len(report["traces"]), 1)
        with tempfile.TemporaryDirectory() as output:
            file = Path(output) / "flight.html"
            sim.save_report(report, file)
            html = file.read_text(encoding="utf-8")
            self.assertNotIn("__RUN_DATA__", html)
            self.assertNotIn("NaN", html)
            self.assertIn('"history":[[472,472.0]]', html)

    def test_invalid_inputs(self):
        for args in (dict(seed=-1), dict(population=1), dict(generations=0),
                     dict(mutation=-0.1), dict(mutation=1.1)):
            with self.subTest(**args), self.assertRaises(ValueError):
                sim.train(**args)


if __name__ == "__main__":
    unittest.main()
