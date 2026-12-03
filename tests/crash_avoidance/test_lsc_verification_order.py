# Copyright 2025-2026, Euro NCAP IVZW
# Created by IVEX NV (https://ivex.ai)
#
# Licensed under the Apache License 2.0.
# See http://www.apache.org/licenses/LICENSE-2.0 for details.

"""LSC v1.2 4.2 verification-test order (Euro NCAP only): the starting
cells, the follow-ups a result asks for, and the Car & PTW "considered
failed" rule."""

import shutil
import tempfile
import unittest
from importlib.resources import files
from pathlib import Path
from unittest.mock import patch

import openpyxl
import pandas as pd
from click.testing import CliRunner

from euroncap_rating_2026 import common
from euroncap_rating_2026.crash_avoidance import data_model, test_info
from euroncap_rating_2026.crash_avoidance.compute_score import compute_score
from euroncap_rating_2026.crash_avoidance.preprocess import preprocess
from euroncap_rating_2026.safe_driving import acc_performance

STEP = test_info.VERIFICATION_STEP_COLUMN
INITIAL = test_info.VERIFICATION_STEP_INITIAL
FOLLOW_UP = test_info.VERIFICATION_STEP_FOLLOW_UP
GREEN = common.PredictionColor.GREEN
RED = common.PredictionColor.RED

OTHER_PROTOCOL = "test-other-lsc-protocol"


def _row(scenario, grid, oem="Green", value=None, **attrs):
    row = {
        "Scenario": scenario,
        "Test point": f"({grid[0]}, {grid[1]})",
        "Range": "Standard",
        "OEM Prediction": oem,
        "Value": float("nan") if value is None else value,
    }
    row.update(attrs)
    return row


def _ladder(scenario, speeds, values=None, first_col=0):
    """One Car & PTW row per speed (one matrix row, one column per speed)."""
    values = values or {}
    return [
        _row(
            scenario,
            (0, first_col + i),
            value=values.get(speed),
            **{"VUT speed": "SfS", "Target speed": f"{speed} km/h"},
        )
        for i, speed in enumerate(speeds)
    ]


def _by_speed(rows):
    return {test_info._lsc_number(r["Target speed"]): r for r in rows}


def _grid(scenario, row_values, col_values, row_key, col_key, values=None):
    values = values or {}
    return [
        _row(
            scenario,
            (r, c),
            value=values.get((r, c)),
            **{row_key: rv, col_key: cv},
        )
        for r, rv in enumerate(row_values)
        for c, cv in enumerate(col_values)
    ]


def _steps(rows):
    return {r["Test point"]: r.get(STEP) for r in rows}


def _requests(requests):
    return sorted(
        (q.row["Test point"], q.requested_by["Test point"], q.trigger) for q in requests
    )


class TestConstants(unittest.TestCase):
    def test_step_constants_are_shared_with_acc(self):
        self.assertEqual(STEP, acc_performance.VERIFICATION_STEP_COLUMN)
        self.assertEqual(INITIAL, acc_performance.VERIFICATION_STEP_INITIAL)
        self.assertEqual(FOLLOW_UP, acc_performance.VERIFICATION_STEP_FOLLOW_UP)

    def test_nine_lsc_scenarios(self):
        lsc = data_model.STAGE_SUBELEMENT_TO_LOADCASES[
            data_model.StageSubelementKey.LSC
        ]
        self.assertEqual(
            test_info.LSC_VERIFICATION_STEP_SCENARIOS,
            {name for names in lsc.values() for name in names},
        )

    def test_step_column_sits_before_oem_prediction(self):
        order = common.VERIFICATION_COLUMN_ORDER
        self.assertEqual(order.index(STEP) + 1, order.index("OEM Prediction"))


class TestAssignLscVerificationSteps(unittest.TestCase):
    def test_car_ptw_lowest_claimed_speed_by_value(self):
        # 20 km/h predicted Red has no row; rows arrive out of speed order.
        rows = _ladder("CCCscp SfS", [50, 30, 60, 40])
        test_info.assign_lsc_verification_steps(rows)
        steps = {s: r[STEP] for s, r in _by_speed(rows).items()}
        self.assertEqual(
            steps, {30.0: INITIAL, 40.0: FOLLOW_UP, 50.0: FOLLOW_UP, 60.0: FOLLOW_UP}
        )

    def test_corner_cases_are_never_in_the_order(self):
        rows = _ladder("CMCscp SfS", [20, 30, 40, 50, 60, 70, 80])
        test_info.assign_lsc_verification_steps(rows)
        by_speed = _by_speed(rows)
        self.assertEqual(by_speed[20.0][STEP], INITIAL)
        self.assertNotIn(STEP, by_speed[70.0])
        self.assertNotIn(STEP, by_speed[80.0])

    def test_cpmrcm_one_and_two_metre_gaps_at_every_speed(self):
        rows = _grid(
            "CPMRCm",
            ["1.00 m", "1.50 m", "2.00 m"],
            ["5 km/h", "8 km/h"],
            "Gap",
            "Target speed",
        )
        test_info.assign_lsc_verification_steps(rows)
        for row in rows:
            expected = FOLLOW_UP if row["Gap"] == "1.50 m" else INITIAL
            self.assertEqual(row[STEP], expected, row)

    def test_cpmrcs_and_cpmfc_25_and_75_percent(self):
        for scenario, row_key, row_values in (
            ("CPMRCs", "VUT speed", ["4 km/h", "8 km/h"]),
            ("CPMFC", "Distance", ["d1", "d2"]),
        ):
            rows = _grid(
                scenario, row_values, ["25%", "50%", "75%"], row_key, "Impact location"
            )
            test_info.assign_lsc_verification_steps(rows)
            for row in rows:
                expected = FOLLOW_UP if row["Impact location"] == "50%" else INITIAL
                self.assertEqual(row[STEP], expected, (scenario, row))

    def test_cbnao_lowest_and_highest_speed_in_every_d(self):
        rows = _grid(
            "CBNAO SfS",
            ["1.50 m", "2.50 m"],
            ["10 km/h ", "15 km/h ", "20 km/h "],
            "d",
            "Target speed",
        )
        # 10 km/h at the second d is not claimed: it is simply not tested,
        # 15 km/h stays a follow-up.
        rows = [r for r in rows if r["Test point"] != "(1, 0)"]
        test_info.assign_lsc_verification_steps(rows)
        self.assertEqual(
            _steps(rows),
            {
                "(0, 0)": INITIAL,
                "(0, 1)": FOLLOW_UP,
                "(0, 2)": INITIAL,
                "(1, 1)": FOLLOW_UP,
                "(1, 2)": INITIAL,
            },
        )

    def test_cbda_four_corners(self):
        rows = _grid(
            "CBDA",
            ["0.50 m", "1.00 m", "1.50 m", "2.00 m"],
            ["10 km/h", "15 km/h", "20 km/h"],
            "Gap",
            "Target speed",
        )
        test_info.assign_lsc_verification_steps(rows)
        initial = sorted(t for t, s in _steps(rows).items() if s == INITIAL)
        self.assertEqual(initial, ["(0, 0)", "(0, 2)", "(3, 0)", "(3, 2)"])
        self.assertEqual(
            sum(1 for s in _steps(rows).values() if s == FOLLOW_UP), len(rows) - 4
        )

    def test_rows_of_other_scenarios_are_untouched(self):
        rows = [_row("CPNA day", (0, 0)), _row("ELK RE", (0, 0))]
        test_info.assign_lsc_verification_steps(rows)
        self.assertTrue(all(STEP not in r for r in rows))

    def test_deterministic(self):
        def fresh():
            return _grid(
                "CBDA",
                ["0.50 m", "1.00 m", "1.50 m", "2.00 m"],
                ["10 km/h", "15 km/h", "20 km/h"],
                "Gap",
                "Target speed",
            )

        first = _steps(test_info.assign_lsc_verification_steps(fresh()))
        for _ in range(5):
            self.assertEqual(
                _steps(test_info.assign_lsc_verification_steps(fresh())), first
            )


class TestCarPtwFollowUpsAndConsideredFailed(unittest.TestCase):
    def test_pass_requests_the_next_speed_up(self):
        rows = _ladder("CCCscp SfS", [20, 30, 40, 50, 60], {20: 0.0})
        self.assertEqual(
            _requests(test_info.lsc_follow_up_requests(rows)),
            [("(0, 1)", "(0, 0)", test_info.TRIGGER_PASSED)],
        )
        self.assertEqual(test_info.lsc_considered_failed(rows), [])

    def test_fail_makes_every_higher_speed_considered_failed(self):
        rows = _ladder("CCCscp SfS", [20, 30, 40, 50, 60], {20: 0.0, 30: 4.2, 50: 0.0})
        failed = test_info.lsc_considered_failed(rows)
        self.assertEqual(
            sorted(cf.row["Test point"] for cf in failed),
            ["(0, 2)", "(0, 3)", "(0, 4)"],
        )
        self.assertTrue(all(cf.failed_by["Test point"] == "(0, 1)" for cf in failed))
        # Only 20 km/h's pass asks for 30 km/h; the 50 km/h pass is above the
        # failure and asks for nothing.
        self.assertEqual(
            _requests(test_info.lsc_follow_up_requests(rows)),
            [("(0, 1)", "(0, 0)", test_info.TRIGGER_PASSED)],
        )

    def test_a_pass_never_requests_a_considered_failed_row(self):
        rows = _ladder("CMFtap SfS", [30, 45, 60], {30: 0.0, 45: 1.0}, first_col=0)
        # 45 km/h failed; 60 km/h is considered failed and never requested.
        rows[1]["Value"] = 1.0
        self.assertEqual(
            _requests(test_info.lsc_follow_up_requests(rows)),
            [("(0, 1)", "(0, 0)", test_info.TRIGGER_PASSED)],
        )

    def test_corner_cases_are_never_considered_failed(self):
        rows = _ladder("CMCscp SfS", [20, 30, 40, 50, 60, 70, 80], {50: 3.0})
        failed = sorted(
            cf.row["Target speed"] for cf in test_info.lsc_considered_failed(rows)
        )
        self.assertEqual(failed, ["60 km/h"])

    def test_blank_values_trigger_nothing(self):
        rows = _ladder("CCFtap SfS", [30, 45, 60])
        self.assertEqual(test_info.lsc_follow_up_requests(rows), [])
        self.assertEqual(test_info.lsc_considered_failed(rows), [])


class TestPedCycFollowUps(unittest.TestCase):
    def test_cpmrcm_impact_requests_one_and_a_half_metres_at_that_speed(self):
        rows = _grid(
            "CPMRCm",
            ["1.00 m", "1.50 m", "2.00 m"],
            ["5 km/h", "8 km/h"],
            "Gap",
            "Target speed",
            values={(2, 1): 2.0, (0, 0): 0.0, (0, 1): 0.0, (2, 0): 0.0},
        )
        self.assertEqual(
            _requests(test_info.lsc_follow_up_requests(rows)),
            [("(1, 1)", "(2, 1)", test_info.TRIGGER_IMPACT)],
        )
        self.assertEqual(test_info.lsc_considered_failed(rows), [])

    def test_cpmrcs_impact_requests_fifty_percent_at_that_speed(self):
        rows = _grid(
            "CPMRCs",
            ["4 km/h", "8 km/h"],
            ["25%", "50%", "75%"],
            "VUT speed",
            "Impact location",
            values={(0, 0): 1.5},
        )
        self.assertEqual(
            _requests(test_info.lsc_follow_up_requests(rows)),
            [("(0, 1)", "(0, 0)", test_info.TRIGGER_IMPACT)],
        )

    def test_cpmfc_any_impact_requests_fifty_percent_even_when_green(self):
        rows = _grid(
            "CPMFC",
            ["d1", "d2"],
            ["25%", "50%", "75%"],
            "Distance",
            "Impact location",
            values={(1, 2): 3.0, (0, 0): 0.0},
        )
        # Mitigated to within 0.5 km/h of the baseline: Green, but an impact.
        rows[5]["Value baseline"] = 3.0
        self.assertEqual(test_info.lsc_verification_row_colour(rows[5]), GREEN)
        self.assertEqual(
            _requests(test_info.lsc_follow_up_requests(rows)),
            [("(1, 1)", "(1, 2)", test_info.TRIGGER_IMPACT)],
        )

    def test_cbnao_impact_requests_the_middle_speed_at_that_d(self):
        rows = _grid(
            "CBNAO SfS",
            ["1.50 m", "2.50 m"],
            ["10 km/h ", "15 km/h ", "20 km/h "],
            "d",
            "Target speed",
            values={(1, 2): 4.0, (1, 0): 0.0},
        )
        self.assertEqual(
            _requests(test_info.lsc_follow_up_requests(rows)),
            [("(1, 1)", "(1, 2)", test_info.TRIGGER_IMPACT)],
        )

    def test_impact_on_a_follow_up_cell_requests_nothing(self):
        rows = _grid(
            "CPMRCs",
            ["4 km/h"],
            ["25%", "50%", "75%"],
            "VUT speed",
            "Impact location",
            values={(0, 1): 2.0},
        )
        self.assertEqual(test_info.lsc_follow_up_requests(rows), [])

    def test_follow_up_goes_only_to_a_cell_with_a_row(self):
        rows = _grid(
            "CPMRCm",
            ["1.00 m", "2.00 m"],
            ["5 km/h"],
            "Gap",
            "Target speed",
            values={(0, 0): 2.0},
        )
        self.assertEqual(test_info.lsc_follow_up_requests(rows), [])

    def test_cbda_miss_requests_neighbours_and_chains(self):
        rows = _grid(
            "CBDA",
            ["0.50 m", "1.00 m", "1.50 m", "2.00 m"],
            ["10 km/h", "15 km/h", "20 km/h"],
            "Gap",
            "Target speed",
        )
        for row in rows:
            row["Type of system"] = "Warning"
            row["Door selected"] = "Driver"
        cells = {r["Test point"]: r for r in rows}
        # (0, 0) misses; its neighbour (0, 1) misses too; (1, 0) meets its
        # prediction.
        for tp in ("(0, 0)", "(0, 1)"):
            cells[tp]["Value"] = 0.5
        cells["(1, 0)"]["Value"] = 3.0
        met = test_info.lsc_verification_row_colour(cells["(1, 0)"])
        cells["(1, 0)"]["OEM Prediction"] = met.value.capitalize()
        self.assertEqual(test_info.lsc_verification_row_colour(cells["(0, 0)"]), RED)

        self.assertEqual(
            _requests(test_info.lsc_follow_up_requests(rows)),
            sorted(
                [
                    ("(1, 0)", "(0, 0)", test_info.TRIGGER_NOT_MET),
                    ("(0, 1)", "(0, 0)", test_info.TRIGGER_NOT_MET),
                    ("(0, 0)", "(0, 1)", test_info.TRIGGER_NOT_MET),
                    ("(0, 2)", "(0, 1)", test_info.TRIGGER_NOT_MET),
                    ("(1, 1)", "(0, 1)", test_info.TRIGGER_NOT_MET),
                ]
            ),
        )


def _score(scenario, rows, grid, protocol=None, step_column=True):
    df = pd.DataFrame(rows)
    if not step_column:
        df = df.drop(columns=[STEP], errors="ignore")
    input_params_df = pd.DataFrame(
        {
            "Input parameter": ["Vehicle response"],
            "Value": [data_model.VehicleResponse.WARNING.value],
        }
    )
    return test_info.compute_lsc_loadcase_score(
        scenario,
        {scenario: df},
        input_params_df,
        grid,
        matrix_total_cells=len(grid),
        protocol=protocol,
    )


def _points(scenario, speeds):
    return [test_info._lsc_row_test_point(row) for row in _ladder(scenario, speeds)]


class TestConsideredFailedScoring(unittest.TestCase):
    SPEEDS = [20, 30, 40, 50, 60]
    # 20 km/h passes, 30 km/h fails, 40 km/h is untested, 50 km/h passes.
    VALUES = {20: 0.0, 30: 4.2, 50: 0.0}

    @classmethod
    def setUpClass(cls):
        common.register_protocol(
            common.ProtocolSpec(OTHER_PROTOCOL, "Other programme", "Other")
        )

    @classmethod
    def tearDownClass(cls):
        common.PROTOCOLS.pop(OTHER_PROTOCOL, None)

    def _run(self, protocol=None, step_column=True):
        rows = test_info.assign_lsc_verification_steps(
            _ladder("CCCscp SfS", self.SPEEDS, self.VALUES)
        )
        return _score(
            "CCCscp SfS",
            rows,
            _points("CCCscp SfS", self.SPEEDS),
            protocol=protocol,
            step_column=step_column,
        )

    def test_higher_speeds_score_red(self):
        score, colours = self._run()
        standard = data_model.TOTAL_SCORES["CCCscp SfS"]["Standard"]
        self.assertAlmostEqual(score.total_score, standard * 1 / 5)
        self.assertEqual(
            [colours[f"CCCscp SfS_(0, {c})"] for c in range(5)],
            [GREEN, RED, RED, RED, RED],
        )

    def test_without_step_column_scores_as_before(self):
        score, colours = self._run(step_column=False)
        standard = data_model.TOTAL_SCORES["CCCscp SfS"]["Standard"]
        self.assertAlmostEqual(score.total_score, standard * 4 / 5)
        self.assertEqual(colours["CCCscp SfS_(0, 3)"], GREEN)

    def test_other_protocol_scores_as_before(self):
        before, before_colours = self._run(step_column=False)
        other, other_colours = self._run(protocol=OTHER_PROTOCOL)
        self.assertAlmostEqual(other.total_score, before.total_score)
        self.assertEqual(other_colours, before_colours)

    def test_corner_cases_keep_their_prediction(self):
        speeds = [20, 30, 40, 50, 60, 70, 80]
        rows = test_info.assign_lsc_verification_steps(
            _ladder("CMCscp SfS", speeds[:5], {20: 0.0, 30: 2.0})
        )
        score, colours = _score("CMCscp SfS", rows, _points("CMCscp SfS", speeds))
        standard = data_model.TOTAL_SCORES["CMCscp SfS"]["Standard"]
        # 20 km/h Green, 30-60 km/h Red, 70 and 80 km/h Corner Cases keep
        # their Green prediction (no verification row, no written colour).
        self.assertAlmostEqual(score.total_score, standard * 3 / 7)
        self.assertNotIn("CMCscp SfS_(0, 5)", colours)


def _template_dfs():
    return common.read_excel_file_to_dfs(
        str(files("data").joinpath("ca_template.xlsx"))
    )


def _claim_car_ptw(dfs):
    """Predict every non-corner Car & PTW cell Green, 20 km/h CCCscp Red."""
    df = dfs["LSC - Car & PTW pred."].copy()
    for r, cols in (
        (1, range(1, 6)),
        (5, range(1, 6)),
        (9, range(2, 5)),
        (13, range(2, 5)),
    ):
        for c in cols:
            df.iat[r, c] = "Green"
    df.iat[1, 1] = "Red"
    dfs["LSC - Car & PTW pred."] = df
    return dfs


class TestPreprocessDrawsTheStep(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        common.register_protocol(
            common.ProtocolSpec(OTHER_PROTOCOL, "Other programme", "Other")
        )

    @classmethod
    def tearDownClass(cls):
        common.PROTOCOLS.pop(OTHER_PROTOCOL, None)

    def _preprocess(self, **kwargs):
        return test_info.preprocess_stage_subelement(
            _claim_car_ptw(_template_dfs()),
            "Low Speed Collisions",
            "Car & PTW",
            **kwargs,
        )

    def test_unpinned_draw_writes_row_and_point(self):
        result = self._preprocess()
        df = result.test_points_df
        cccscp = df[df["Scenario"] == "CCCscp SfS"]
        self.assertEqual(
            dict(zip(cccscp["Target speed"], cccscp[STEP])),
            {
                "30 km/h": INITIAL,
                "40 km/h": FOLLOW_UP,
                "50 km/h": FOLLOW_UP,
                "60 km/h": FOLLOW_UP,
            },
        )
        for scenario, points in result.selected_points_dict.items():
            rows = df[df["Scenario"] == scenario]
            for point in points:
                row = rows[rows["Test point"] == f"({point.row}, {point.col})"]
                self.assertEqual(point.attributes[STEP], row[STEP].iloc[0])

    def test_other_protocol_has_no_step(self):
        result = self._preprocess(protocol=OTHER_PROTOCOL)
        self.assertNotIn(STEP, result.test_points_df.columns)

    def test_pinned_pass_copies_the_input_and_never_draws(self):
        pinned = {
            "CCCscp SfS": [
                {"Target speed": "30 km/h", STEP: FOLLOW_UP},
                {"Target speed": "40 km/h", STEP: INITIAL},
            ]
        }
        with patch.object(
            test_info, "assign_lsc_verification_steps", side_effect=AssertionError
        ):
            result = self._preprocess(input_selected_points=pinned)
        df = result.test_points_df
        self.assertEqual(
            dict(zip(df["Target speed"], df[STEP])),
            {"30 km/h": FOLLOW_UP, "40 km/h": INITIAL},
        )

    def test_pinned_pass_without_the_key_writes_no_default(self):
        pinned = {"CCCscp SfS": [{"Target speed": "30 km/h"}]}
        result = self._preprocess(input_selected_points=pinned)
        self.assertNotIn(STEP, result.test_points_df.columns)


class TestLscRoundTrip(unittest.TestCase):
    """CLI preprocess -> fill Values -> CLI compute-score on CCCscp SfS:
    20 km/h passes, 30 km/h fails, so 40-60 km/h are considered failed."""

    PREDICTIONS = {
        "B3": "Red",
        "C3": "Green",
        "D3": "Green",
        "E3": "Green",
        "F3": "Green",
    }
    VALUES = {"30 km/h": 0.0, "40 km/h": 3.5, "60 km/h": 0.0}

    @classmethod
    def setUpClass(cls):
        cls._tmp = tempfile.TemporaryDirectory()
        root = Path(cls._tmp.name)
        input_dir, pre_dir, out_dir = root / "in", root / "pre", root / "out"
        for d in (input_dir, pre_dir, out_dir):
            d.mkdir()
        input_file = str(input_dir / "ca_template.xlsx")
        shutil.copy(str(files("data").joinpath("ca_template.xlsx")), input_file)
        common.add_version_sheet(
            input_file, cli_command=common.CliCommand.GENERATE_TEMPLATE
        )
        wb = openpyxl.load_workbook(input_file)
        for address, prediction in cls.PREDICTIONS.items():
            wb["LSC - Car & PTW pred."][address] = prediction
        wb.save(input_file)

        runner = CliRunner()
        result = runner.invoke(
            preprocess, ["--input_file", input_file, "--output_path", str(pre_dir)]
        )
        assert result.exit_code == 0, result.output
        cls.preprocessed_file = str(pre_dir / "ca_preprocessed_template.xlsx")

        wb = openpyxl.load_workbook(cls.preprocessed_file)
        ws = wb["LSC - Car & PTW verif."]
        header_row, header = cls._header(ws)
        for row in range(header_row + 1, ws.max_row + 1):
            speed = ws.cell(row, header.index("Target speed") + 1).value
            if (
                ws.cell(row, header.index("Scenario") + 1).value == "CCCscp SfS"
                and speed in cls.VALUES
            ):
                ws.cell(row, header.index("Value") + 1).value = cls.VALUES[speed]
        wb.save(cls.preprocessed_file)

        result = runner.invoke(
            compute_score,
            ["--input_file", cls.preprocessed_file, "--output_path", str(out_dir)],
        )
        assert result.exit_code == 0, result.output
        cls.report_file = str(next(p for p in out_dir.iterdir() if "report" in p.name))

    @classmethod
    def tearDownClass(cls):
        cls._tmp.cleanup()

    @staticmethod
    def _header(ws):
        for row in range(1, ws.max_row + 1):
            values = [c.value for c in ws[row]]
            if "Test point" in values:
                return row, values
        raise AssertionError("no header row")

    def _cccscp(self, path):
        ws = openpyxl.load_workbook(path)["LSC - Car & PTW verif."]
        header_row, header = self._header(ws)
        rows = {}
        for row in range(header_row + 1, ws.max_row + 1):
            values = dict(zip(header, (c.value for c in ws[row])))
            if values.get("Scenario") == "CCCscp SfS":
                rows[values["Target speed"]] = values
        return header, rows

    def test_preprocess_writes_the_step_before_the_prediction(self):
        header, rows = self._cccscp(self.preprocessed_file)
        self.assertEqual(header.index(STEP) + 1, header.index("OEM Prediction"))
        self.assertEqual(rows["30 km/h"][STEP], INITIAL)
        self.assertEqual(rows["50 km/h"][STEP], FOLLOW_UP)

    def test_report_keeps_the_step_and_colours_considered_failed_red(self):
        header, rows = self._cccscp(self.report_file)
        self.assertIn(STEP, header)
        self.assertEqual(
            {speed: row["Colour"] for speed, row in rows.items()},
            {
                "30 km/h": "Green",
                "40 km/h": "Red",
                "50 km/h": "Red",
                "60 km/h": "Red",
            },
        )


if __name__ == "__main__":
    unittest.main()
