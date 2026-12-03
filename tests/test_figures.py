from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
import warnings
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from examples import synthetic_panel
from src.analysis.panel import prepare
from src.visualization import figures

ROOT = Path(__file__).resolve().parents[1]
ALL = {
    "sue_distribution", "dispersion_distribution", "surprise_vs_disagreement",
    "surprise_disagreement_heatmap", "interaction_effect", "announcement_ar", "car_paths",
}


class FigureTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        warnings.simplefilter("ignore", RuntimeWarning)
        panel, cls.paths = synthetic_panel.make_synthetic(100, 12, 7)
        cls.panel = prepare(panel)

    def tearDown(self):
        plt.close("all")

    def test_all_figures_drawn_with_paths(self):
        drawn = figures.draw(self.panel, self.paths)
        self.assertEqual(set(drawn), ALL)
        for name, (fig, data) in drawn.items():
            self.assertFalse(data.empty, name)
            self.assertTrue(fig.axes, name)

    def test_path_figures_need_paths(self):
        drawn = figures.draw(self.panel)
        self.assertEqual(set(drawn), ALL - {"announcement_ar", "car_paths"})

    def test_histogram_counts_every_event(self):
        _, data = figures.sue_distribution(self.panel)
        self.assertEqual(data["events"].sum(), self.panel["sue"].notna().sum())

    def test_heatmap_data_matches_cells(self):
        _, data = figures.surprise_disagreement_heatmap(self.panel)
        self.assertEqual(len(data), 2 * 5 * 3)
        self.assertEqual(data.groupby("window")["events"].sum().nunique(), 1)

    def test_interaction_lines_cross_at_zero_surprise(self):
        _, data = figures.interaction_effect(self.panel)
        self.assertEqual(set(data["dispersion_level"]), {"p25", "p50", "p75"})
        # Fitted CAR is measured relative to SUE = 0, so every line is increasing
        # in SUE here and has the sign of SUE.
        for _, line in data.groupby(["window", "dispersion_level"]):
            self.assertTrue(np.all(np.sign(line["fitted_car"]) == np.sign(line["sue"])))

    def test_end_labels_are_separated(self):
        fig, ax = plt.subplots()
        ax.set_ylim(0, 1)
        figures.end_labels(ax, [("a", 1, 0.50), ("b", 1, 0.51), ("c", 1, 0.9)])
        positions = sorted(text.xy[1] for text in ax.texts)
        self.assertGreaterEqual(positions[1] - positions[0], 0.06 - 1e-12)

    def test_write_creates_png_and_csv_once(self):
        with tempfile.TemporaryDirectory() as temp:
            target = Path(temp) / "figures"
            figures.write(target, {"sue_distribution": figures.sue_distribution(self.panel)})
            self.assertTrue((target / "sue_distribution.png").stat().st_size > 1000)
            self.assertTrue((target / "sue_distribution.csv").is_file())
            with self.assertRaises(FileExistsError):
                figures.write(target, {"sue_distribution": figures.sue_distribution(self.panel)})

    def test_command_line(self):
        with tempfile.TemporaryDirectory() as temp:
            temp = Path(temp)
            panel, paths = synthetic_panel.make_synthetic(60, 8, 2)
            panel.to_csv(temp / "event_panel.csv", index=False)
            paths.to_csv(temp / "event_abnormal_returns.csv", index=False)
            result = subprocess.run([
                sys.executable, "-W", "ignore", "-m", "src.visualization.figures",
                "--input", str(temp / "event_panel.csv"),
                "--paths", str(temp / "event_abnormal_returns.csv"),
                "--output-dir", str(temp / "out"),
            ], cwd=ROOT, capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual({p.stem for p in (temp / "out").glob("*.png")}, ALL)


if __name__ == "__main__":
    unittest.main()