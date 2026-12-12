"""Checks on a made-up recording, where the right answer is known.   Run:  python -m unittest -v"""
import contextlib
import io
import os
import tempfile
import unittest
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")

import numpy as np

import afferent_pipeline as P
from make_demo_recording import write_recording


class PipelineOnMadeUpRecording(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with tempfile.TemporaryDirectory() as folder, contextlib.redirect_stdout(io.StringIO()):
            path = Path(folder) / "demo.c3d"
            cls.true_angle = write_recording(path)
            cls.d = P.load_c3d(path)
            cls.off = P.offline_pipeline(cls.d, P.step3_find_channels(cls.d))
        cls.fs = cls.d["fs_m"]

    def test_elbow_angle_matches_the_true_angle(self):
        expected = self.true_angle - self.true_angle.min()           # the pipeline shifts the minimum to 0
        error = np.abs(self.off["angle"] - expected)
        self.assertLess(np.nanpercentile(error, 99), 1.5)

    def test_short_marker_gap_is_filled(self):
        self.assertFalse(np.isnan(self.off["angle"][1500:1510]).any())

    def test_biceps_shortens_and_triceps_lengthens_with_flexion(self):
        ok = ~np.isnan(self.off["angle"])
        r = {m: np.corrcoef(self.off["angle"][ok], self.off["kin"][m][0][ok])[0, 1] for m in P.MUSCLES}
        self.assertLess(r["Biceps"], -0.99)
        self.assertGreater(r["Triceps"], 0.99)

    def test_all_cycles_are_found_and_split_into_two_types(self):
        angle = self.off["angle"]
        cycles = P.detect_cycles(angle, self.fs, P.analysis_window(angle, self.fs))
        with contextlib.redirect_stdout(io.StringIO()):
            groups, *_ = P.classify_cycles(angle, cycles, self.fs)
        self.assertGreaterEqual(len(cycles), 10)                     # 12 lifts; the first and last may be cut off
        self.assertLessEqual(abs(len(groups["Type 1"]) - len(groups["Type 2"])), 1)

    def test_firing_rates_are_never_negative(self):
        for rates in self.off["afferent"].values():
            for fibre in ("Ia", "II"):
                self.assertGreaterEqual(np.nanmin(rates[fibre]), 0)


class AfferentModel(unittest.TestCase):
    def test_rest_gives_the_base_rate(self):
        r = P.prochazka(np.array([100.0]), np.array([0.0]), np.array([0.0]))
        self.assertAlmostEqual(r["Ia"][0], P.GAIN["ia_base"])
        self.assertAlmostEqual(r["II"][0], P.GAIN["ii_base"])

    def test_stretching_raises_ia_and_shortening_lowers_it(self):
        r = P.prochazka(np.full(3, 100.0), np.array([-10.0, 0.0, 10.0]), np.zeros(3))
        self.assertTrue(r["Ia"][0] < r["Ia"][1] < r["Ia"][2])


if __name__ == "__main__":
    unittest.main()
