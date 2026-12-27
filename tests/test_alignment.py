import unittest

from app.ipeds_connect.alignment import FASTER, IN_STEP, NO_DATA, SLOWER, alignment, annual_rate, lag_label


class AlignmentTests(unittest.TestCase):
    def test_annual_rate_compounds(self):
        self.assertAlmostEqual(annual_rate(100, 10), 7.177, places=3)
        self.assertAlmostEqual(annual_rate(-50, 5), -12.945, places=3)
        self.assertIsNone(annual_rate(None, 5))
        self.assertIsNone(annual_rate(-100, 5))

    def test_same_scale_comparison(self):
        # +10% over 5 years (1.92%/yr) vs +20% over 10 years (1.84%/yr) is in step,
        # although the raw percentages differ by 10 points.
        result = alignment(10, 20)
        self.assertEqual(result["alignment"], IN_STEP)
        self.assertLess(abs(result["annual_gap_points"]), 0.2)

    def test_faster_and_slower(self):
        self.assertEqual(alignment(70, 5)["alignment"], FASTER)
        self.assertEqual(alignment(-30, 5)["alignment"], SLOWER)

    def test_missing_data(self):
        self.assertEqual(alignment(None, 5)["alignment"], NO_DATA)
        self.assertEqual(alignment(12, float("nan"))["alignment"], NO_DATA)

    def test_lag_label_requires_enough_years(self):
        self.assertEqual(lag_label(0.99, 0.001, 3), "Not enough years to tell")
        self.assertEqual(lag_label(0.95, 0.01, 5), "Moves with jobs")
        self.assertEqual(lag_label(-0.95, 0.01, 5), "Moves against jobs")
        self.assertEqual(lag_label(0.4, 0.5, 5), "No clear link")


if __name__ == "__main__":
    unittest.main()
