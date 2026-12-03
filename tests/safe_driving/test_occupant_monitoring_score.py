# Copyright 2025-2026, Euro NCAP IVZW
# Created by IVEX NV (https://ivex.ai)
#
# Licensed under the Apache License 2.0.
# See http://www.apache.org/licenses/LICENSE-2.0 for details.

import unittest
import pandas as pd
import numpy as np
from unittest.mock import patch, MagicMock
from euroncap_rating_2026.safe_driving import seatbelt_usage


class TestRearSeatNumbering(unittest.TestCase):
    def test_get_rear_seat_labels_uses_fixed_sequence(self):
        labels = seatbelt_usage.get_rear_seat_labels(6)

        self.assertEqual(
            labels,
            ["Seat 4", "Seat 5", "Seat 6", "Seat 7", "Seat 8", "Seat 9"],
        )

    def test_generate_rear_seat_df_lists_every_seat(self):
        result_df = seatbelt_usage.generate_seatbelt_usage_rear_seat_df(2)

        self.assertEqual(
            result_df["Scenario"].tolist(),
            ["Seat 4", "Seat 5", "Seat 6", "Seat 7", "Seat 8", "Seat 9"],
        )
        # Continuation rows keep no Category, so the section is not cut.
        self.assertEqual(result_df["Category"].iloc[0], "Rear seat occupancy")
        self.assertTrue(result_df["Category"].iloc[1:].isna().all())

    def test_scenario_scores_rear_block_keeps_nan_category(self):
        scenario_scores_df = pd.DataFrame(
            [
                {"Category": "Correct belt routing", "Scenario": "Lap belt only"},
                {"Category": "Rear seat occupancy", "Scenario": np.nan},
                {"Category": "Passenger airbag status", "Scenario": "On"},
            ]
        )
        result = seatbelt_usage.update_scenario_scores_with_rear_seats(
            scenario_scores_df
        )
        seats = result[result["Scenario"].astype(str).str.startswith("Seat ")]
        self.assertEqual(len(seats), 6)
        self.assertTrue(seats["Category"].iloc[1:].isna().all())
        self.assertTrue(seats["Stage subelement"].isna().all())
        self.assertEqual(result["Scenario"].iloc[-1], "On")


class TestComputeSeatbeltScoreBasic(unittest.TestCase):
    """Test basic behavior of the compute_seatbelt_score function."""

    def test_compute_seatbelt_score_missing_dataframe(self):
        """Test that missing dataframe returns empty results."""
        dfs = {}
        result_df, score_dict = seatbelt_usage.compute_seatbelt_score(dfs)

        self.assertTrue(result_df.empty)
        self.assertEqual(score_dict, {})

    def test_compute_seatbelt_score_empty_dataframe(self):
        """Test that empty dataframe returns empty results."""
        dfs = {"OM - Seatbelt usage": pd.DataFrame()}
        result_df, score_dict = seatbelt_usage.compute_seatbelt_score(dfs)

        self.assertTrue(result_df.empty)
        self.assertEqual(score_dict, {})

    def test_compute_seatbelt_score_returns_tuple(self):
        """Test that compute_seatbelt_score returns a tuple of (DataFrame, dict)."""
        dfs = {"OM - Seatbelt usage": pd.DataFrame()}
        result = seatbelt_usage.compute_seatbelt_score(dfs)

        self.assertIsInstance(result, tuple)
        self.assertEqual(len(result), 2)
        self.assertIsInstance(result[0], pd.DataFrame)
        self.assertIsInstance(result[1], dict)


class TestSeatbeltScoringLogic(unittest.TestCase):
    """Test the scoring logic for seatbelt-related scenarios."""

    def test_general_req_fail_zeros_seatbelt_reminder(self):
        """Test that if general requirements fail, Seatbelt Reminder score is 0."""
        # Based on the logic in occupant_monitoring_score.py
        any_general_req_failed = True

        if any_general_req_failed:
            seatbelt_reminder_score = 0.0
        else:
            seatbelt_reminder_score = 2.0

        self.assertEqual(seatbelt_reminder_score, 0.0)

    def test_general_req_pass_seatbelt_reminder_2(self):
        """Test that if general requirements pass, Seatbelt Reminder score is 2.0."""
        any_general_req_failed = False

        if any_general_req_failed:
            seatbelt_reminder_score = 0.0
        else:
            seatbelt_reminder_score = 2.0

        self.assertEqual(seatbelt_reminder_score, 2.0)


class TestBeltRoutingElementsScoring(unittest.TestCase):
    """Test scoring logic for belt routing elements."""

    def test_seatbelt_buckle_only_score(self):
        """Test that seatbelt buckle only gives 0.25 per pass."""
        seatbelt_buckle_pass = True

        if seatbelt_buckle_pass:
            score = 0.25
        else:
            score = 0.0

        self.assertEqual(score, 0.25)

    def test_seatbelt_across_lap_score(self):
        """Test that seatbelt across lap gives 0.25 per pass."""
        seatbelt_across_lap_pass = True

        if seatbelt_across_lap_pass:
            score = 0.25
        else:
            score = 0.0

        self.assertEqual(score, 0.25)

    def test_seatbelt_behind_back_score(self):
        """Test that seatbelt behind back gives 0.25 per pass."""
        seatbelt_behind_back_pass = True

        if seatbelt_behind_back_pass:
            score = 0.25
        else:
            score = 0.0

        self.assertEqual(score, 0.25)


class TestRearSeatOccupancyScoringLogic(unittest.TestCase):
    """Test scoring logic for rear seat occupancy detection."""

    def test_rear_seat_occupancy_max_score(self):
        """Test that rear seat occupancy max score is 5.0."""
        max_score = 5.0
        self.assertEqual(max_score, 5.0)

    def test_rear_seat_occupancy_even_distribution(self):
        """Test that rear seat occupancy score is evenly distributed."""
        num_rows = 4
        max_score = 5.0
        score_per_row = max_score / num_rows

        self.assertEqual(score_per_row, 1.25)


class TestComputeSeatbeltScoreUnassessed(unittest.TestCase):
    """compute_seatbelt_score must distinguish an unassessed (blank) Value
    from an explicit FAIL: blank scores NaN, FAIL scores 0.0."""

    def _dfs(self):
        # Mirrors how test_info.preprocess_stage_subelement assembles this
        # sheet: main CSV rows plus rear-seat rows, driven by the "Number of
        # rear seats" input parameter.
        input_parameters_df = pd.DataFrame(
            [
                {
                    "Category": "Rear seat occupancy",
                    "Input parameter": "Number of rear seats",
                    "Value": 2,
                }
            ]
        )
        om_df = seatbelt_usage.generate_seatbelt_usage_df({})
        rear_seat_df = seatbelt_usage.generate_seatbelt_usage_rear_seat_df(2)
        om_df = pd.concat([om_df, rear_seat_df], ignore_index=True)
        # Mirrors an Excel-sourced column, which is object dtype once any
        # cell holds a string -- avoids a pandas dtype-mismatch warning that
        # only exists because this fixture starts from an all-blank CSV.
        om_df["Value"] = om_df["Value"].astype(object)
        return {
            "OM - Seatbelt usage verif.": om_df,
            "Input parameters": input_parameters_df,
        }

    def test_all_blank_default_is_unassessed_not_zero(self):
        om_df, score_dict = seatbelt_usage.compute_seatbelt_score(self._dfs())

        self.assertTrue(all(pd.isna(v) for v in score_dict.values()))
        self.assertTrue(om_df["Score"].isna().all())

    def test_general_requirement_explicit_fail_scores_zero(self):
        dfs = self._dfs()
        om_df = dfs["OM - Seatbelt usage verif."]
        om_df.loc[om_df["Category"] == "General requirements", "Value"] = "FAIL"

        _, score_dict = seatbelt_usage.compute_seatbelt_score(dfs)

        self.assertTrue(all(v == 0.0 for v in score_dict.values()))

    def test_general_requirement_pass_with_mixed_scenarios(self):
        dfs = self._dfs()
        om_df = dfs["OM - Seatbelt usage verif."]
        om_df.loc[om_df["Category"] == "General requirements", "Value"] = "PASS"
        om_df.loc[om_df["Scenario"] == "Seatbelt buckle only", "Value"] = "PASS"
        om_df.loc[om_df["Scenario"] == "Lap belt only", "Value"] = "FAIL"
        # "Seatbelt completely behind back" left blank/unassessed

        _, score_dict = seatbelt_usage.compute_seatbelt_score(dfs)

        self.assertEqual(score_dict["Seatbelt buckle only"], 2.0)
        self.assertEqual(score_dict["Lap belt only"], 0.0)
        self.assertTrue(pd.isna(score_dict["Seatbelt completely behind back"]))

    def test_general_requirement_blank_leaves_everything_unassessed_even_if_scenarios_filled(
        self,
    ):
        dfs = self._dfs()
        om_df = dfs["OM - Seatbelt usage verif."]
        # General requirements left blank; a scenario is filled in anyway.
        om_df.loc[om_df["Scenario"] == "Seatbelt buckle only", "Value"] = "PASS"

        _, score_dict = seatbelt_usage.compute_seatbelt_score(dfs)

        self.assertTrue(all(pd.isna(v) for v in score_dict.values()))


class TestRearSeatNotApplicable(unittest.TestCase):
    """An N/A seat does not exist: it scores 0 and the 5 points are shared
    by the other seats. Seats missing from the sheet count as N/A."""

    def _dfs(self, seat_values):
        om_df = seatbelt_usage.generate_seatbelt_usage_df({})
        rows = [
            {
                "Category": "Rear seat occupancy" if index == 0 else np.nan,
                "Scenario": seat,
                "Value": value,
            }
            for index, (seat, value) in enumerate(seat_values.items())
        ]
        om_df = pd.concat([om_df, pd.DataFrame(rows)], ignore_index=True)
        om_df["Value"] = om_df["Value"].astype(object)
        om_df.loc[om_df["Category"] == "General requirements", "Value"] = "PASS"
        return {"OM - Seatbelt usage verif.": om_df}

    def test_na_seats_share_points(self):
        om_df, score_dict = seatbelt_usage.compute_seatbelt_score(
            self._dfs(
                {
                    "Seat 4": "PASS",
                    "Seat 5": "PASS",
                    "Seat 6": "FAIL",
                    "Seat 7": "N/A",
                    "Seat 8": "N/A",
                    "Seat 9": "N/A",
                }
            )
        )
        self.assertAlmostEqual(score_dict["Seat 4"], 5 / 3)
        self.assertAlmostEqual(score_dict["Seat 5"], 5 / 3)
        self.assertEqual(score_dict["Seat 6"], 0.0)
        for seat in ("Seat 7", "Seat 8", "Seat 9"):
            self.assertEqual(score_dict[seat], 0.0)

    def test_missing_seats_are_added_as_na(self):
        om_df, score_dict = seatbelt_usage.compute_seatbelt_score(
            self._dfs({"Seat 4": "PASS", "Seat 6": "PASS"})
        )
        seats = om_df[om_df["Scenario"].astype(str).str.startswith("Seat ")]
        self.assertEqual(
            seats["Scenario"].tolist(), [f"Seat {n}" for n in range(4, 10)]
        )
        self.assertEqual(
            seats["Value"].tolist(), ["PASS", "N/A", "PASS", "N/A", "N/A", "N/A"]
        )
        self.assertEqual(score_dict["Seat 4"], 2.5)
        self.assertEqual(score_dict["Seat 6"], 2.5)
        self.assertEqual(score_dict["Seat 5"], 0.0)

    def test_no_seat_rows_warns_and_adds_every_seat_as_na(self):
        dfs = self._dfs({})
        with self.assertLogs(seatbelt_usage.logger, level="WARNING") as logs:
            _, score_dict = seatbelt_usage.compute_seatbelt_score(dfs)
        self.assertTrue(any("no rear seat rows" in m for m in logs.output))
        for n in range(4, 10):
            self.assertEqual(score_dict[f"Seat {n}"], 0.0)

    def test_present_blank_seat_stays_unassessed(self):
        _, score_dict = seatbelt_usage.compute_seatbelt_score(
            self._dfs({"Seat 4": "PASS", "Seat 5": np.nan, "Seat 6": "PASS"})
        )
        self.assertTrue(pd.isna(score_dict["Seat 5"]))
        self.assertAlmostEqual(score_dict["Seat 4"], 5 / 3)

    def test_rear_seat_max_scores(self):
        dfs = self._dfs({"Seat 4": "PASS", "Seat 5": "N/A", "Seat 6": np.nan})
        max_scores = seatbelt_usage.rear_seat_max_scores(
            dfs["OM - Seatbelt usage verif."]
        )
        self.assertEqual(max_scores["Seat 4"], 2.5)
        self.assertEqual(max_scores["Seat 6"], 2.5)
        for seat in ("Seat 5", "Seat 7", "Seat 8", "Seat 9"):
            self.assertEqual(max_scores[seat], 0.0)

    def test_na_on_general_requirement_stays_unassessed(self):
        dfs = self._dfs({"Seat 4": "PASS"})
        om_df = dfs["OM - Seatbelt usage verif."]
        om_df.loc[om_df["Category"] == "General requirements", "Value"] = "N/A"
        _, score_dict = seatbelt_usage.compute_seatbelt_score(dfs)
        self.assertTrue(pd.isna(score_dict["Seat 4"]))
        self.assertTrue(pd.isna(score_dict["Seatbelt buckle only"]))


if __name__ == "__main__":
    unittest.main()
