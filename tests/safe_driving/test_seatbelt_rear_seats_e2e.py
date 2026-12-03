# Copyright 2025-2026, Euro NCAP IVZW
# Created by IVEX NV (https://ivex.ai)
#
# Licensed under the Apache License 2.0.
# See http://www.apache.org/licenses/LICENSE-2.0 for details.

"""Seatbelt usage rear seat occupancy, Seat 4 to Seat 9.

The "OM - Seatbelt usage verif." sheet always lists every rear seat, like the
Euro NCAP Lab Assessment Sheet, whatever "Number of rear seats" says. A seat
row takes PASS, FAIL or N/A; N/A means the seat does not exist, so it scores
0 with a Max score of 0 and the 5 points are shared by the other seats. A
blank seat is an existing seat not yet assessed. A file preprocessed when
only the seats from "Number of rear seats" were listed scores as before: the
seats it does not carry count as N/A.
"""

import shutil
import tempfile
import unittest
from importlib.resources import files
from pathlib import Path

import openpyxl
import pandas as pd
from click.testing import CliRunner

from euroncap_rating_2026 import common
from euroncap_rating_2026.safe_driving.compute_score import compute_score
from euroncap_rating_2026.safe_driving.preprocess import preprocess

SHEET = "OM - Seatbelt usage verif."
SEATS = [f"Seat {n}" for n in range(4, 10)]


def _set_number_of_rear_seats(path, number):
    common.add_version_sheet(path, cli_command=common.CliCommand.GENERATE_TEMPLATE)
    wb = openpyxl.load_workbook(path)
    ws = wb["Input parameters"]
    header = [c.value for c in ws[1]]
    param_col = header.index("Input parameter") + 1
    value_col = header.index("Value") + 1
    for row in range(2, ws.max_row + 1):
        if ws.cell(row, param_col).value == "Number of rear seats":
            ws.cell(row, value_col).value = number
    wb.save(path)


def _preprocess(root: Path, number_of_rear_seats):
    (root / "in").mkdir()
    (root / "pre").mkdir()
    input_file = str(root / "in" / "sd_template.xlsx")
    shutil.copy(str(files("data").joinpath("sd_template.xlsx")), input_file)
    _set_number_of_rear_seats(input_file, number_of_rear_seats)
    result = CliRunner().invoke(
        preprocess, ["--input_file", input_file, "--output_path", str(root / "pre")]
    )
    assert result.exit_code == 0, result.output
    return str(root / "pre" / "sd_preprocessed_template.xlsx")


def _rows_by_scenario(ws):
    header = [c.value for c in ws[1]]
    scenario_col = header.index("Scenario") + 1
    return {
        str(ws.cell(row, scenario_col).value).strip(): row
        for row in range(2, ws.max_row + 1)
        if ws.cell(row, scenario_col).value is not None
    }


def _column(ws, name):
    return [c.value for c in ws[1]].index(name) + 1


class TestSeatbeltRearSeats(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._tmp = tempfile.TemporaryDirectory()
        cls.preprocessed_file = _preprocess(Path(cls._tmp.name), 3)

    @classmethod
    def tearDownClass(cls):
        cls._tmp.cleanup()

    def _score(self, seat_values, drop_seats=(), old_max_score=None):
        """Fill the verif. sheet (General requirements and belt routing
        PASS, the seats from *seat_values*), optionally remove seat rows as
        a file preprocessed before every seat was listed, run compute-score
        and return the report's Scenario Scores and Category Scores sheets
        and the seatbelt verif. sheet."""
        wb = openpyxl.load_workbook(self.preprocessed_file)
        ws = wb[SHEET]
        value_col = _column(ws, "Value")
        rows = _rows_by_scenario(ws)
        category_col = _column(ws, "Category")
        for row in range(2, ws.max_row + 1):
            if ws.cell(row, category_col).value == "General requirements":
                ws.cell(row, value_col).value = "PASS"
        for scenario in (
            "Seatbelt buckle only",
            "Seatbelt completely behind back",
            "Lap belt only",
        ):
            ws.cell(rows[scenario], value_col).value = "PASS"
        for seat, value in seat_values.items():
            ws.cell(rows[seat], value_col).value = value
        for seat in sorted(drop_seats, key=lambda s: rows[s], reverse=True):
            ws.delete_rows(rows[seat])

        scores_ws = wb["Scenario Scores"]
        score_rows = _rows_by_scenario(scores_ws)
        for seat in sorted(drop_seats, key=lambda s: score_rows[s], reverse=True):
            scores_ws.delete_rows(score_rows[seat])
        if old_max_score is not None:
            score_rows = _rows_by_scenario(scores_ws)
            max_col = _column(scores_ws, "Max score")
            for seat in SEATS:
                if seat in score_rows:
                    scores_ws.cell(score_rows[seat], max_col).value = old_max_score

        with tempfile.TemporaryDirectory() as tmp:
            filled = str(Path(tmp) / "filled.xlsx")
            wb.save(filled)
            out_dir = Path(tmp) / "out"
            out_dir.mkdir()
            result = CliRunner().invoke(
                compute_score, ["--input_file", filled, "--output_path", str(out_dir)]
            )
            self.assertEqual(result.exit_code, 0, result.output)
            report = next(p for p in out_dir.iterdir() if "report" in p.name)
            dfs = common.read_excel_file_to_dfs(
                str(report), preserve_na_sheets={SHEET: ("Value",)}
            )
            report_wb = openpyxl.load_workbook(report)
        return dfs, report_wb

    @staticmethod
    def _seat_scores(dfs):
        df = dfs["Scenario Scores"]
        seats = df[df["Scenario"].isin(SEATS)]
        return (
            seats["Scenario"].tolist(),
            seats["Score"].tolist(),
            seats["Max score"].tolist(),
        )

    @staticmethod
    def _rear_seat_category_score(dfs):
        df = dfs["Category Scores"]
        return df.loc[df["Category"] == "Rear seat occupancy", "Score"].iloc[0]

    def test_preprocess_lists_every_rear_seat(self):
        wb = openpyxl.load_workbook(self.preprocessed_file)
        ws = wb[SHEET]
        seats = [s for s in _rows_by_scenario(ws) if s.startswith("Seat ")]
        self.assertEqual(seats, SEATS)
        scores = [
            s for s in _rows_by_scenario(wb["Scenario Scores"]) if s.startswith("Seat ")
        ]
        self.assertEqual(scores, SEATS)

    def test_preprocess_without_number_of_rear_seats_lists_every_seat(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = _preprocess(Path(tmp), None)
            ws = openpyxl.load_workbook(path)[SHEET]
            seats = [s for s in _rows_by_scenario(ws) if s.startswith("Seat ")]
        self.assertEqual(seats, SEATS)

    def test_na_seats_share_the_points_with_the_others(self):
        dfs, _ = self._score(
            {
                "Seat 4": "PASS",
                "Seat 5": "PASS",
                "Seat 6": "FAIL",
                "Seat 7": "N/A",
                "Seat 8": "N/A",
                "Seat 9": "N/A",
            }
        )
        seats, scores, max_scores = self._seat_scores(dfs)
        self.assertEqual(seats, SEATS)
        for actual, expected in zip(scores, [5 / 3, 5 / 3, 0, 0, 0, 0]):
            self.assertAlmostEqual(actual, expected, places=3)
        for actual, expected in zip(max_scores, [5 / 3] * 3 + [0] * 3):
            self.assertAlmostEqual(actual, expected, places=3)
        self.assertAlmostEqual(self._rear_seat_category_score(dfs), 10 / 3, places=3)

    def test_na_survives_into_the_report(self):
        dfs, _ = self._score({seat: "N/A" for seat in SEATS[3:]})
        df = dfs[SHEET]
        values = df.set_index("Scenario").loc[SEATS[3:], "Value"].tolist()
        self.assertEqual(values, ["N/A"] * 3)

    def test_blank_seat_is_not_assessed(self):
        dfs, _ = self._score(
            {
                "Seat 4": "PASS",
                "Seat 5": "PASS",
                "Seat 7": "N/A",
                "Seat 8": "N/A",
                "Seat 9": "N/A",
            }
        )
        _, scores, _ = self._seat_scores(dfs)
        self.assertTrue(pd.isna(scores[2]))
        self.assertTrue(pd.isna(self._rear_seat_category_score(dfs)))

    def test_old_three_seat_file_scores_as_before(self):
        dfs, _ = self._score(
            {"Seat 4": "PASS", "Seat 5": "PASS", "Seat 6": "FAIL"},
            drop_seats=SEATS[3:],
            old_max_score=5 / 3,
        )
        seats, scores, max_scores = self._seat_scores(dfs)
        self.assertEqual(seats, SEATS)
        for actual, expected in zip(scores, [5 / 3, 5 / 3, 0, 0, 0, 0]):
            self.assertAlmostEqual(actual, expected, places=3)
        for actual, expected in zip(max_scores, [5 / 3] * 3 + [0] * 3):
            self.assertAlmostEqual(actual, expected, places=3)
        self.assertAlmostEqual(self._rear_seat_category_score(dfs), 10 / 3, places=3)
        values = dfs[SHEET].set_index("Scenario").loc[SEATS[3:], "Value"].tolist()
        self.assertEqual(values, ["N/A"] * 3)

    def test_old_two_seat_file_scores_as_before(self):
        # Two rear seats were listed as Seat 4 and Seat 6.
        dfs, _ = self._score(
            {"Seat 4": "PASS", "Seat 6": "PASS"},
            drop_seats=["Seat 5", "Seat 7", "Seat 8", "Seat 9"],
            old_max_score=2.5,
        )
        _, scores, max_scores = self._seat_scores(dfs)
        for actual, expected in zip(scores, [2.5, 0, 2.5, 0, 0, 0]):
            self.assertAlmostEqual(actual, expected, places=3)
        for actual, expected in zip(max_scores, [2.5, 0, 2.5, 0, 0, 0]):
            self.assertAlmostEqual(actual, expected, places=3)
        self.assertAlmostEqual(self._rear_seat_category_score(dfs), 5.0)

    def test_seat_rows_get_pass_fail_na_dropdown(self):
        _, report_wb = self._score({})
        ws = report_wb[SHEET]
        value_col = _column(ws, "Value")
        rows = _rows_by_scenario(ws)

        def dropdowns(scenario):
            cell = ws.cell(rows[scenario], value_col)
            return [
                v.formula1
                for v in ws.data_validations.dataValidation
                if cell.coordinate in v.sqref
            ]

        for seat in SEATS:
            self.assertEqual(dropdowns(seat), ['"PASS,FAIL,N/A"'], seat)
        self.assertEqual(dropdowns("Seatbelt buckle only"), ['"PASS,FAIL"'])


if __name__ == "__main__":
    unittest.main()
