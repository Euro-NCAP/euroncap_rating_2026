# Copyright 2025-2026, Euro NCAP IVZW
# Created by IVEX NV (https://ivex.ai)
#
# Licensed under the Apache License 2.0.
# See http://www.apache.org/licenses/LICENSE-2.0 for details.

"""
Regression test for the row-shift bookkeeping in
test_info.preprocess_stage_subelement: CPLA day, CPLA night, and CBLA all
share one sheet ("FC - Ped & Cyc pred."), top to bottom. When CPLA day's
collapse removes rows, CPLA night's matrix is relocated (by
matrix_processing.get_matrix_indices' label search) correctly in the
already-shrunk in-memory DataFrame -- but the worksheet rows reported in
StageSubelement.removed_prediction_rows must be translated back to the
*original* (pre-collapse) worksheet's coordinates, since report_writer later
replays the deletion on an untouched copy of that sheet. Getting this wrong
silently deletes the wrong physical rows.
"""

import unittest
from importlib.resources import files
from unittest.mock import patch

from euroncap_rating_2026 import common
from euroncap_rating_2026.crash_avoidance import data_model
from euroncap_rating_2026.crash_avoidance import matrix_processing
from euroncap_rating_2026.crash_avoidance import test_info

PREDICTION_SHEET = "FC - Ped & Cyc pred."

# Column indices within the color matrix (start_col=6): 75%, 50%, 25%, 10%.
IL_25_PERCENT_COL = 8
FUNCTION_COL = 2


def _declare_choice_band_aeb(df, df_row, color="green"):
    # The pristine template's color columns are all-NaN (float64 dtype) --
    # cast to object first so assigning a color string doesn't trip
    # pandas' FutureWarning about incompatible-dtype item assignment.
    if df.dtypes.iloc[IL_25_PERCENT_COL] != object:
        df.isetitem(IL_25_PERCENT_COL, df.iloc[:, IL_25_PERCENT_COL].astype(object))
    df.iloc[df_row, FUNCTION_COL] = "AEB"
    df.iloc[df_row, IL_25_PERCENT_COL] = color


class TestCplaCblaCollapseRowShift(unittest.TestCase):
    def setUp(self):
        pristine_path = str(files("data").joinpath("ca_template.xlsx"))
        self.dfs = common.read_excel_file_to_dfs(pristine_path)

    def test_cpla_day_collapse_does_not_corrupt_cpla_night_row_numbers(self):
        df = self.dfs[PREDICTION_SHEET]

        # CPLA day's choice-band rows for 50/60 km/h are DataFrame rows 7, 8
        # (matrix start_row=1, matrix-relative rows 6, 7) -- see
        # matrix_processing.get_start_row's special case for a sheet's first
        # matrix, whose title is absorbed into the column header.
        _declare_choice_band_aeb(df, 7)  # 50 km/h
        _declare_choice_band_aeb(df, 8)  # 60 km/h

        # CPLA night's choice-band rows for 50/60 km/h are DataFrame rows
        # 20, 21 (matrix start_row=14, matrix-relative rows 6, 7).
        _declare_choice_band_aeb(df, 20)  # 50 km/h
        _declare_choice_band_aeb(df, 21)  # 60 km/h

        with patch(
            "euroncap_rating_2026.crash_avoidance.test_info.get_vehicle_response",
            return_value=data_model.VehicleResponse.WARNING,
        ):
            result = test_info.preprocess_stage_subelement(
                self.dfs, "Frontal Collisions", "Pedestrian & cyclist"
            )

        removed_rows = result.removed_prediction_rows[PREDICTION_SHEET]

        # Worksheet (1-based, pre-collapse) rows: CPLA day's 50/60 choice
        # rows are 9, 10; CPLA night's are 22, 23 -- both in *original*
        # sheet coordinates, unaffected by CPLA day's collapse happening
        # first.
        self.assertEqual(sorted(removed_rows), [9, 10, 22, 23])

    def test_cbla_declared_aeb_removes_no_rows(self):
        """CBLA's 20 km/h rows at 50/60 km/h are separate test points from
        the 15 km/h rows, so declaring AEB on them removes nothing."""
        df = self.dfs[PREDICTION_SHEET]
        _declare_choice_band_aeb(df, 32)  # CBLA 50 km/h
        _declare_choice_band_aeb(df, 33)  # CBLA 60 km/h

        with patch(
            "euroncap_rating_2026.crash_avoidance.test_info.get_vehicle_response",
            return_value=data_model.VehicleResponse.WARNING,
        ):
            result = test_info.preprocess_stage_subelement(
                self.dfs, "Frontal Collisions", "Pedestrian & cyclist"
            )

        removed_rows = result.removed_prediction_rows.get(PREDICTION_SHEET, [])
        self.assertEqual(removed_rows, [])


class TestCblaAebPointsDrawnAndScored(unittest.TestCase):
    """End to end on the packaged template: AEB declared on CBLA's 50/60
    km/h rows at Target speed 20 km/h keeps all 9 CBLA rows, and the 50/20
    km/h AEB point is drawn and scored as FCW declared as AEB."""

    def test_50_20_aeb_point_drawn_and_scored(self):
        dfs = common.read_excel_file_to_dfs(
            str(files("data").joinpath("ca_template.xlsx"))
        )
        df = dfs[PREDICTION_SHEET]
        _declare_choice_band_aeb(df, 32)  # CBLA 50 km/h @ 20 km/h
        _declare_choice_band_aeb(df, 33)  # CBLA 60 km/h @ 20 km/h

        with (
            patch(
                "euroncap_rating_2026.crash_avoidance.test_info.get_vehicle_response",
                return_value=data_model.VehicleResponse.WARNING,
            ),
            patch("euroncap_rating_2026.crash_avoidance.matrix_processing.plot_matrix"),
        ):
            result = test_info.preprocess_stage_subelement(
                dfs, "Frontal Collisions", "Pedestrian & cyclist"
            )

        self.assertEqual(result.removed_prediction_rows, {})
        drawn = {
            (tp.attributes["VUT speed"], tp.attributes["Target speed"]): tp
            for tp in result.selected_points_dict["CBLA"]
        }
        point = drawn[("50 km/h", "20 km/h")]
        self.assertIn(("60 km/h", "20 km/h"), drawn)
        self.assertEqual(point.total_rows, 9)
        self.assertEqual(point.attributes["Function"], "AEB")
        self.assertEqual(point.attributes["Impact location"], "25%")
        self.assertEqual(point.test_range, matrix_processing.TestRange.STANDARD)

        # Scored as avoidance: no impact keeps Green, any impact is Red.
        for value, expected in (
            (0.0, common.PredictionColor.GREEN),
            (10.0, common.PredictionColor.RED),
        ):
            computed = matrix_processing.ComputedTestPoint(
                test_name="CBLA", test_point=point, value=value
            )
            self.assertEqual(computed.computed_color, expected, value)


if __name__ == "__main__":
    unittest.main()
