import unittest

import pandas as pd

from app import build_outcomes as bo


class OutcomeTests(unittest.TestCase):
    def test_weighted_median(self):
        self.assertEqual(bo.weighted_median(pd.Series([10, 20, 30]), pd.Series([1, 1, 10])), 30)
        self.assertIsNone(bo.weighted_median(pd.Series([None]), pd.Series([1])))

    def test_build_aggregates_and_skips_suppressed(self):
        fos = pd.DataFrame({
            "UNITID": ["1", "2", "3", "4"],
            "CIPCODE": ["5138", "5138", "5139", "5138"],
            "CREDLEV": ["3", "3", "3", "3"],
            "EARN_MDN_1YR": ["60000", "70000", "80000", "PrivacySuppressed"],
            "EARN_COUNT_WNE_1YR": ["10", "10", "10", "10"],
            "DEBT_ALL_STGP_EVAL_MDN": ["20000", "25000", "NULL", "30000"],
        })
        out = bo.build(fos, "test.csv")
        row = out["by_field"]["51|Bachelor's degree"]
        self.assertEqual(row["programs_reporting"], 3)
        self.assertEqual(row["median_earnings_1yr"], 70000)
        self.assertEqual(out["columns_used"]["earnings"], "EARN_MDN_1YR")

    def test_score_matches_site_formula(self):
        p = {"bls_occupational_growth": 10, "program_net_pct_change": 20, "bls_annual_openings_mapped": 100}
        self.assertEqual(bo.viascope_score(p), round(55 + 13 + 3.2 + 6))


if __name__ == "__main__":
    unittest.main()
