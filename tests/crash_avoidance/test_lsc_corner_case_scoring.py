# Copyright 2025-2026, Euro NCAP IVZW
# Created by IVEX NV (https://ivex.ai)
#
# Licensed under the Apache License 2.0.
# See http://www.apache.org/licenses/LICENSE-2.0 for details.

"""LSC v1.2 5.3: every grid cell gets a sub-score from the OEM prediction,
updated by the verification test where one was run. Cells with no row on the
verification sheet (Corner Cases above 60 km/h, red, grey) keep their
prediction."""

import unittest

import pandas as pd

from euroncap_rating_2026 import common
from euroncap_rating_2026.crash_avoidance import (
    data_model,
    matrix_processing,
    test_info,
)

GREEN = common.PredictionColor.GREEN
RED = common.PredictionColor.RED
GREY = common.PredictionColor.GREY


def _grid(colors, speeds):
    return [
        matrix_processing.TestPoint(
            row=0,
            col=col,
            color=color,
            test_range=matrix_processing.TestRange.STANDARD,
            attributes={"Target speed": f"{speed} km/h"},
        )
        for col, (color, speed) in enumerate(zip(colors, speeds))
    ]


def _verification_df(scenario, grid, n_verified):
    """Rows for the first n_verified cells, each tested with no impact."""
    verified = grid[:n_verified]
    return pd.DataFrame(
        {
            "Scenario": [scenario] * len(verified),
            "Test point": [f"({tp.row}, {tp.col})" for tp in verified],
            "Range": [matrix_processing.TestRange.STANDARD.value] * len(verified),
            "OEM Prediction": [tp.color.value for tp in verified],
            "Value": [0.0] * len(verified),
        }
    )


def _score(scenario, grid, n_verified):
    input_params_df = pd.DataFrame(
        {
            "Input parameter": ["Vehicle response"],
            "Value": [data_model.VehicleResponse.WARNING.value],
        }
    )
    return test_info.compute_lsc_loadcase_score(
        scenario,
        {scenario: _verification_df(scenario, grid, n_verified)},
        input_params_df,
        grid,
        matrix_total_cells=len(grid),
    )


CMCSCP_SPEEDS = [20, 30, 40, 50, 60, 70, 80]


class TestLscCellsOffVerificationSheet(unittest.TestCase):
    def test_cmcscp_sfs_green_corner_cases_score_their_prediction(self):
        # 20-60 km/h verified without impact, 70 and 80 km/h are Corner
        # Cases (no verification row) predicted green.
        grid = _grid([GREEN] * 7, CMCSCP_SPEEDS)
        self.assertTrue(test_info.is_lsc_corner_case("CMCscp SfS", grid[5]))
        self.assertTrue(test_info.is_lsc_corner_case("CMCscp SfS", grid[6]))

        score, _ = _score("CMCscp SfS", grid, n_verified=5)

        self.assertAlmostEqual(score.standard_score, 3.0)
        self.assertAlmostEqual(score.total_score, 3.0)

    def test_cmftap_sfs_green_corner_case_scores_its_prediction(self):
        # Template grid: 30/45/60 km/h verified, the 80 km/h Corner Case has
        # no verification row.
        grid = _grid([GREEN] * 4, [30, 45, 60, 80])
        self.assertTrue(test_info.is_lsc_corner_case("CMFtap SfS", grid[3]))
        score, _ = _score("CMFtap SfS", grid, n_verified=3)

        self.assertAlmostEqual(score.standard_score, 3.0)

    def test_corner_case_predicted_red_still_scores_zero(self):
        grid = _grid([GREEN] * 6 + [RED], CMCSCP_SPEEDS)

        score, _ = _score("CMCscp SfS", grid, n_verified=5)

        self.assertAlmostEqual(score.standard_score, 3.0 * 6 / 7)

    def test_grey_cell_off_sheet_is_skipped(self):
        grid = _grid([GREEN] * 6 + [GREY], CMCSCP_SPEEDS)

        score, _ = _score("CMCscp SfS", grid, n_verified=5)

        # Grey adds nothing but still counts in the grid size.
        self.assertAlmostEqual(score.standard_score, 3.0 * 6 / 7)

    def test_off_sheet_cells_get_no_colour_write_back(self):
        grid = _grid([GREEN] * 7, CMCSCP_SPEEDS)

        _, computed_color_dict = _score("CMCscp SfS", grid, n_verified=5)

        self.assertEqual(
            set(computed_color_dict),
            {f"CMCscp SfS_(0, {col})" for col in range(5)},
        )


if __name__ == "__main__":
    unittest.main()
