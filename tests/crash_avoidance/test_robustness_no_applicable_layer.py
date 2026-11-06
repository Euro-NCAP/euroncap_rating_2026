# Copyright 2025-2026, Euro NCAP IVZW
# Created by IVEX NV (https://ivex.ai)
#
# Licensed under the Apache License 2.0.
# See http://www.apache.org/licenses/LICENSE-2.0 for details.

"""Robustness layer score when a scenario's robustness column is blank.

A claimed scenario whose column in the robustness sheet is entirely blank has
no applicable layer. The score divided by that count of 0 and the whole
calculation failed. The robustness score is now 0
in every total and shows as "-" on the scenario's Robustness row.
"""

import unittest
from importlib import import_module

import pandas as pd

from euroncap_rating_2026 import common
from euroncap_rating_2026.crash_avoidance import (
    data_model,
    matrix_processing,
    test_info,
)

# crash_avoidance/__init__.py rebinds the package attribute "compute_score"
# to the click Command (for the CLI), shadowing the module of the same name.
crash_avoidance_compute_score = import_module(
    "euroncap_rating_2026.crash_avoidance.compute_score"
)

LOADCASE = "CCRm"
STANDARD_TOTAL = data_model.TOTAL_SCORES[LOADCASE]["Standard"]
NaN = float("nan")


def blank_robustness_df():
    return pd.DataFrame(
        {
            "Robustness layer": ["Layer 0", "Layer 1", "Layer 2"],
            LOADCASE: [None, None, None],
        }
    )


def correct_standard_point():
    test_point = matrix_processing.TestPoint(
        row=0,
        col=0,
        color=common.PredictionColor.GREEN,
        test_range=matrix_processing.TestRange.STANDARD,
        attributes={"VUT speed": "50 km/h"},
    )
    return matrix_processing.ComputedTestPoint(
        test_point, test_name=LOADCASE, value=0.0
    )


def loadcase_score(robustness_df):
    layer_score = test_info.compute_robustness_layer_score(
        robustness_df, LOADCASE, LOADCASE
    )
    return test_info.compute_loadcase_score(
        LOADCASE,
        LOADCASE,
        [correct_standard_point()],
        matrix_processing.PredictionSource.VTA,
        matrix_processing.PredictionSource.VTA,
        STANDARD_TOTAL,
        0.0,
        layer_score,
    )


class TestNoApplicableRobustnessLayer(unittest.TestCase):
    def test_blank_column_scores_zero_and_is_flagged(self):
        layer_score = test_info.compute_robustness_layer_score(
            blank_robustness_df(), LOADCASE, LOADCASE
        )
        self.assertEqual(layer_score.tested_score, 0.0)
        self.assertEqual(layer_score.constant_score, 0.0)
        self.assertEqual(layer_score.total_score, 0.0)
        self.assertTrue(layer_score.not_calculated)

    def test_claimed_column_is_not_flagged(self):
        df = blank_robustness_df()
        df[LOADCASE] = ["YES", "NO", None]
        layer_score = test_info.compute_robustness_layer_score(df, LOADCASE, LOADCASE)
        self.assertFalse(layer_score.not_calculated)

    def test_flag_reaches_the_loadcase_score(self):
        result = loadcase_score(blank_robustness_df())
        self.assertEqual(result.standard_score, STANDARD_TOTAL)
        self.assertEqual(result.robustness_layer_score, 0.0)
        self.assertTrue(result.robustness_not_calculated)

    def test_claimed_column_leaves_the_loadcase_score_unflagged(self):
        df = blank_robustness_df()
        df[LOADCASE] = ["YES", "NO", None]
        self.assertFalse(loadcase_score(df).robustness_not_calculated)


def score_dfs():
    return {
        "Scenario Scores": pd.DataFrame(
            {
                "Stage": ["Crash Avoidance", NaN, NaN, NaN, NaN, NaN],
                "Stage element": ["Frontal Collisions", NaN, NaN, NaN, NaN, NaN],
                "Stage subelement": ["Car & PTW", NaN, NaN, NaN, NaN, NaN],
                "Category": ["Longitudinal", NaN, NaN, NaN, NaN, NaN],
                "Scenario": ["CCRs", NaN, NaN, "CCRm", NaN, NaN],
                "Layer": ["Standard", "Extended", "Robustness"] * 2,
                "Score": [0.0] * 6,
                "Max score": [1.0] * 6,
            }
        ),
        "Category Scores": pd.DataFrame(
            {
                "Stage": ["Crash Avoidance"],
                "Stage element": ["Frontal Collisions"],
                "Stage subelement": ["Car & PTW"],
                "Category": ["Longitudinal"],
                "Score": [0.0],
                "Max score": [6.0],
            }
        ),
        "Test Scores": pd.DataFrame(
            {
                "Stage": ["Crash Avoidance"],
                "Stage element": ["Frontal Collisions"],
                "Stage subelement": ["Car & PTW"],
                "Score": [0.0],
                "Max score": [40.0],
            }
        ),
        # Required by the general requirements check; empty gives no fail.
        "FC - Ped & Cyc pred. (bg)": pd.DataFrame(),
        "FC - Car & PTW pred. (bg)": pd.DataFrame(),
    }


class TestRobustnessDashInScenarioScores(unittest.TestCase):
    def setUp(self):
        loadcase_score_dict = {
            "Frontal Collisions": {
                "Car & PTW": {
                    "CCRs": test_info.LoadcaseScore(
                        loadcase_name="CCRs",
                        standard_score=1.0,
                        extended_score=0.5,
                        robustness_layer_score=0.25,
                        total_score=1.75,
                    ),
                    "CCRm": test_info.LoadcaseScore(
                        loadcase_name="CCRm",
                        standard_score=1.0,
                        extended_score=0.5,
                        robustness_layer_score=0.0,
                        total_score=1.5,
                        robustness_not_calculated=True,
                    ),
                }
            }
        }
        self.updated = crash_avoidance_compute_score.get_updated_dfs(
            score_dfs(), loadcase_score_dict
        )

    def test_dash_only_on_the_flagged_robustness_row(self):
        scores = self.updated["Scenario Scores"]["Score"].tolist()
        self.assertEqual(scores, [1.0, 0.5, 0.25, 1.0, 0.5, "-"])

    def test_totals_count_the_dash_as_zero(self):
        self.assertEqual(self.updated["Category Scores"]["Score"].tolist(), [3.25])
        self.assertEqual(self.updated["Test Scores"]["Score"].tolist(), [3.25])


if __name__ == "__main__":
    unittest.main()
