# Copyright 2025-2026, Euro NCAP IVZW
# Created by IVEX NV (https://ivex.ai)
#
# Licensed under the Apache License 2.0.
# See http://www.apache.org/licenses/LICENSE-2.0 for details.

"""Rear Impact Lab Assessment Sheet v1.5: the Static-Front "Head restraint
structure assessment" (FAIL zeroes both front seats) and the Static-Rear
"Effective height < 50 mm from interior" (effective-height option b)),
plus the acceptance of workbooks that predate both rows."""

import os
import tempfile
import unittest

import numpy as np
import openpyxl
import pandas as pd

from euroncap_rating_2026.crash_protection import integrity
from euroncap_rating_2026.crash_protection.compute_score import calculate_score
from euroncap_rating_2026.crash_protection.data_loader import get_loadcases_from_df
from euroncap_rating_2026.crash_protection.dummy import (
    parse_non_use_position,
    parse_pass_fail,
)
from tests.crash_protection.legacy_fixtures import make_pre_las_v15_cp_workbook
from tests.crash_protection.test_rear_impact_seat_rows import (
    LOW_HEIGHT,
    OTHER_WHIPLASH_POINTS,
    PASSING_GEOMETRY,
    SECOND_ROW,
    THIRD_ROW,
    _pristine_path,
    _static_rear_dfs,
    _whiplash_scores,
    _with_values,
)
from tests.crash_protection.test_static_front_per_seat import _static_front_rows

STRUCTURE = "Head restraint structure assessment"
NEAR_INTERIOR = "Effective height < 50 mm from interior"


def _insert_row(df, position, values):
    row = pd.DataFrame([dict(zip(df.columns, values))], columns=df.columns)
    return pd.concat([df.iloc[:position], row, df.iloc[position:]], ignore_index=True)


def _with_las_v15_rows(dfs, structure=None, second=None, third=None):
    """*dfs* (previous layout) with the three v1.5 rows inserted where the
    template has them, holding the given values."""
    df = dfs["CP - Rear Whiplash"].copy()
    nan = np.nan
    for seat_name, value in ((THIRD_ROW, third), (SECOND_ROW, second)):
        seat = df["Seat position"].ffill()
        highest = df.index[
            (seat == seat_name) & (df["Criteria"] == "Effective height - Highest")
        ][0]
        df = _insert_row(
            df, highest + 1, [nan, nan, nan, nan, NEAR_INTERIOR, nan, nan, nan, value]
        )
    driver = df.index[df["Loadcase"] == "Static-Front"][0]
    df.loc[driver, "Loadcase"] = nan
    df = _insert_row(
        df,
        driver,
        ["Static-Front", nan, nan, nan, STRUCTURE, nan, nan, nan, structure],
    )
    dfs = dict(dfs)
    dfs["CP - Rear Whiplash"] = df
    return dfs


def _rear_dfs(second_values, third_angle="N/A", third_values=None):
    return _static_rear_dfs(25, third_angle, second_values, third_values)


def _passing_dfs():
    return _rear_dfs(_with_values(PASSING_GEOMETRY, "PASS"))


class TestHeadRestraintStructure(unittest.TestCase):
    def test_fail_zeroes_both_front_seats(self):
        result = calculate_score(_with_las_v15_rows(_passing_dfs(), structure="FAIL"))
        for sheet in ("CP - Dummy Scores", "CP - Body region scores"):
            with self.subTest(sheet=sheet):
                self.assertEqual(
                    _static_front_rows(result, sheet),
                    {"Driver": (0.0, 0.5), "Front Passenger": (0.0, 0.5)},
                )
        score, max_score = _whiplash_scores(result)
        self.assertEqual(max_score, 5.0)
        self.assertAlmostEqual(score, OTHER_WHIPLASH_POINTS, places=5)

    def test_pass_and_blank_change_nothing(self):
        expected = _whiplash_scores(calculate_score(_passing_dfs()))
        self.assertEqual(expected, (5.0, 5.0))
        for value in ("PASS", None, 1000):
            with self.subTest(value=value):
                result = calculate_score(
                    _with_las_v15_rows(_passing_dfs(), structure=value)
                )
                self.assertEqual(_whiplash_scores(result), expected)

    def test_structure_row_is_read_on_the_load_case(self):
        dfs = _with_las_v15_rows(_passing_dfs(), structure="FAIL")
        load_cases = {
            lc.name: lc for lc in get_loadcases_from_df(dfs["CP - Rear Whiplash"])
        }
        self.assertIs(load_cases["Static-Front"].head_restraint_structure, False)
        self.assertEqual(
            [seat.name for seat in load_cases["Static-Front"].seats],
            ["Driver", "Front Passenger"],
        )
        self.assertIsNone(load_cases["Rear-High"].head_restraint_structure)

    def test_rear_high_block_does_not_absorb_the_structure_row(self):
        dfs = _with_las_v15_rows(_passing_dfs(), structure="PASS")
        load_cases = {
            lc.name: lc for lc in get_loadcases_from_df(dfs["CP - Rear Whiplash"])
        }
        dummy = load_cases["Rear-High"].seats[0].dummy
        names = [
            item.name
            for body_region in dummy.body_region_list
            for item in body_region._criteria + body_region._measurement
        ]
        self.assertNotIn(STRUCTURE, names)
        self.assertIn("Seatback deflection", names)


class TestScoredWhiplashSheet(unittest.TestCase):
    """The seat-less structure row must not stop the scored
    'CP - Rear Whiplash' sheet from getting each Static-Front criterion's
    Colour and Score."""

    def test_static_front_criteria_get_colour_and_score(self):
        for structure in (None, "PASS", "FAIL"):
            with self.subTest(structure=structure):
                result = calculate_score(
                    _with_las_v15_rows(_passing_dfs(), structure=structure)
                )
                df = result["CP - Rear Whiplash"]
                rows = df[
                    (df["Loadcase"].ffill() == "Static-Front")
                    & df["Seat position"].ffill().isin(["Driver", "Front Passenger"])
                    & (df["Criteria"] != STRUCTURE)
                ]
                self.assertEqual(len(rows), 10)
                self.assertEqual(rows["Colour"].str.lower().tolist(), ["green"] * 10)
                # The effective height modifier is a measurement: no score.
                scored = rows[rows["Criteria"] != "Effective height modifier"]
                self.assertEqual([float(v) for v in scored["Score"]], [100.0] * 8)


class TestEffectiveHeightOptionB(unittest.TestCase):
    """Effective heights below 720 / 770 mm: option b) PASS meets the
    effective-height step, so the backset steps and the non-use share
    count; blank or FAIL scores as before (the whole row 0)."""

    def _score(self, dfs):
        score, max_score = _whiplash_scores(calculate_score(dfs))
        self.assertEqual(max_score, 5.0)
        return score - OTHER_WHIPLASH_POINTS

    def test_second_row(self):
        low = _with_values(LOW_HEIGHT, "PASS")
        self.assertAlmostEqual(self._score(_rear_dfs(low)), 0.0, places=5)
        for value, expected in (("PASS", 1.0), (1000, 1.0), ("FAIL", 0.0), (None, 0)):
            with self.subTest(value=value):
                dfs = _with_las_v15_rows(_rear_dfs(low), second=value)
                self.assertAlmostEqual(self._score(dfs), expected, places=5)

    def test_option_b_with_failing_backsets_keeps_only_the_height_step(self):
        values = _with_values((710, 750, None, 400, 400), None)
        dfs = _with_las_v15_rows(_rear_dfs(values), second="PASS")
        self.assertAlmostEqual(self._score(dfs), 0.375, places=5)

    def test_third_row(self):
        second = _with_values(PASSING_GEOMETRY, "PASS")
        third = _with_values(LOW_HEIGHT, "PASS")
        for value, expected in (("PASS", 1.0), (None, 0.5)):
            with self.subTest(value=value):
                dfs = _with_las_v15_rows(
                    _rear_dfs(second, 25, third), second="FAIL", third=value
                )
                self.assertAlmostEqual(self._score(dfs), expected, places=5)


class TestPreviousTemplate(unittest.TestCase):
    def _save(self, wb):
        fd, path = tempfile.mkstemp(suffix=".xlsx")
        os.close(fd)
        wb.save(path)
        self.addCleanup(os.remove, path)
        return path

    def _sanitized(self, wb):
        path = integrity.rebuild_trusted_input(self._save(wb))
        self.addCleanup(os.remove, path)
        return openpyxl.load_workbook(path, data_only=True)["CP - Rear Whiplash"]

    def test_file_without_the_rows_is_accepted_with_them_blank(self):
        wb = make_pre_las_v15_cp_workbook(_pristine_path())
        ws = wb["CP - Rear Whiplash"]
        self.assertEqual(ws["A29"].value, "Static-Front")
        self.assertEqual(ws["B29"].value, "Driver")
        ws["I41"].value = "PASS"  # second-row Non-Use position
        sanitized = self._sanitized(wb)
        self.assertEqual(sanitized["E29"].value, STRUCTURE)
        self.assertIsNone(sanitized["I29"].value)
        self.assertEqual(sanitized["E42"].value, NEAR_INTERIOR)
        self.assertIsNone(sanitized["I42"].value)
        self.assertEqual(sanitized["E43"].value, "Non-Use position")
        self.assertEqual(sanitized["I43"].value, "PASS")
        self.assertEqual(sanitized["E48"].value, NEAR_INTERIOR)

    def test_current_file_keeps_its_values(self):
        wb = openpyxl.load_workbook(_pristine_path())
        ws = wb["CP - Rear Whiplash"]
        for cell, label, value in (
            ("29", STRUCTURE, "FAIL"),
            ("48", NEAR_INTERIOR, "PASS"),
        ):
            self.assertEqual(ws[f"E{cell}"].value, label)
            ws[f"I{cell}"].value = value
        sanitized = self._sanitized(wb)
        self.assertEqual(sanitized["I29"].value, "FAIL")
        self.assertEqual(sanitized["I48"].value, "PASS")

    def test_dataframe_without_the_rows_scores_identically(self):
        for values in (PASSING_GEOMETRY, LOW_HEIGHT):
            with self.subTest(values=values):
                old = _rear_dfs(_with_values(values, "PASS"))
                new = _with_las_v15_rows(old)
                self.assertEqual(
                    _whiplash_scores(calculate_score(old)),
                    _whiplash_scores(calculate_score(new)),
                )


class TestParsePassFail(unittest.TestCase):
    def test_values(self):
        for value, expected in (
            ("PASS", True),
            ("fail", False),
            (1000, True),
            (0, False),
            (None, None),
            (np.nan, None),
            ("", None),
            ("N/A", None),
            ("maybe", None),
            (1, None),
        ):
            with self.subTest(value=value):
                self.assertIs(parse_pass_fail(value, STRUCTURE), expected)

    def test_non_use_position_alias(self):
        self.assertIs(parse_non_use_position("PASS"), True)
        self.assertIs(parse_non_use_position("FAIL"), False)
        self.assertIsNone(parse_non_use_position(None))


if __name__ == "__main__":
    unittest.main()
