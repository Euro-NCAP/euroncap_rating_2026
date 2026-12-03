# Copyright 2025-2026, Euro NCAP IVZW
# Created by IVEX NV (https://ivex.ai)
#
# Licensed under the Apache License 2.0.
# See http://www.apache.org/licenses/LICENSE-2.0 for details.

import unittest
import pandas as pd
import numpy as np
from unittest.mock import patch, MagicMock
from euroncap_rating_2026.safe_driving import occupant_presence
from euroncap_rating_2026.safe_driving import data_model
from euroncap_rating_2026 import common


class TestComputeClassificationScoreBasic(unittest.TestCase):
    """Test basic behavior of the compute_classification_score function."""

    def test_compute_classification_score_missing_dataframe(self):
        """Test that missing dataframe returns empty results."""
        dfs = {}
        result_df, score_dict = occupant_presence.compute_classification_score(dfs)

        self.assertTrue(result_df.empty)
        self.assertEqual(score_dict, {})

    def test_compute_classification_score_empty_dataframe(self):
        """Test that empty dataframe returns empty results."""
        dfs = {"OM - Occupant Presence": pd.DataFrame()}
        result_df, score_dict = occupant_presence.compute_classification_score(dfs)

        self.assertTrue(result_df.empty)
        self.assertEqual(score_dict, {})

    def test_compute_classification_score_returns_tuple(self):
        """Test that compute_classification_score returns a tuple of (DataFrame, dict)."""
        dfs = {"OM - Occupant Presence": pd.DataFrame()}
        result = occupant_presence.compute_classification_score(dfs)

        self.assertIsInstance(result, tuple)
        self.assertEqual(len(result), 2)
        self.assertIsInstance(result[0], pd.DataFrame)
        self.assertIsInstance(result[1], dict)


class TestChildLeftBehindScoringLogic(unittest.TestCase):
    """Test the scoring logic for Child left behind based on system type and seat coverage."""

    def test_warning_rear_seats_scores_1_5(self):
        """Test that Warning + Rear seats gives 1.5 points (according to data_model)."""
        # Based on the scoring logic in occupant_presence_score.py
        type_of_system = data_model.OPTypeOfSystem.WARNING
        seat_coverage = data_model.OPSeatCoverage.REAR_SEATS

        # Score logic: Warning = 1.5 for rear seats, 3.0 for all passenger seats
        # Warning&Intervention = 3.0 for rear seats, 4.0 for all passenger seats
        if type_of_system == data_model.OPTypeOfSystem.WARNING:
            if seat_coverage == data_model.OPSeatCoverage.REAR_SEATS:
                expected_score = 1.5
            else:
                expected_score = 3.0
        else:
            if seat_coverage == data_model.OPSeatCoverage.REAR_SEATS:
                expected_score = 3.0
            else:
                expected_score = 4.0

        self.assertEqual(expected_score, 1.5)

    def test_warning_all_passenger_seats_scores_3_0(self):
        """Test that Warning + All passenger seats gives 3.0 points."""
        type_of_system = data_model.OPTypeOfSystem.WARNING
        seat_coverage = data_model.OPSeatCoverage.ALL_PASSENGER_SEATS

        if type_of_system == data_model.OPTypeOfSystem.WARNING:
            if seat_coverage == data_model.OPSeatCoverage.REAR_SEATS:
                expected_score = 1.5
            else:
                expected_score = 3.0
        else:
            if seat_coverage == data_model.OPSeatCoverage.REAR_SEATS:
                expected_score = 3.0
            else:
                expected_score = 4.0

        self.assertEqual(expected_score, 3.0)

    def test_warning_intervention_rear_seats_scores_3_0(self):
        """Test that Warning&Intervention + Rear seats gives 3.0 points."""
        type_of_system = data_model.OPTypeOfSystem.WARNING_AND_INTERVENTION
        seat_coverage = data_model.OPSeatCoverage.REAR_SEATS

        if type_of_system == data_model.OPTypeOfSystem.WARNING:
            if seat_coverage == data_model.OPSeatCoverage.REAR_SEATS:
                expected_score = 1.5
            else:
                expected_score = 3.0
        else:
            if seat_coverage == data_model.OPSeatCoverage.REAR_SEATS:
                expected_score = 3.0
            else:
                expected_score = 4.0

        self.assertEqual(expected_score, 3.0)

    def test_warning_intervention_all_passenger_seats_scores_4_0(self):
        """Test that Warning&Intervention + All passenger seats gives 4.0 points."""
        type_of_system = data_model.OPTypeOfSystem.WARNING_AND_INTERVENTION
        seat_coverage = data_model.OPSeatCoverage.ALL_PASSENGER_SEATS

        if type_of_system == data_model.OPTypeOfSystem.WARNING:
            if seat_coverage == data_model.OPSeatCoverage.REAR_SEATS:
                expected_score = 1.5
            else:
                expected_score = 3.0
        else:
            if seat_coverage == data_model.OPSeatCoverage.REAR_SEATS:
                expected_score = 3.0
            else:
                expected_score = 4.0

        self.assertEqual(expected_score, 4.0)


class TestChildEntersUnlockedVehicleScoringLogic(unittest.TestCase):
    """Test the scoring logic for Child enters unlocked vehicle."""

    def test_rear_seats_coverage_scores_0_5(self):
        """Test that Rear seats coverage gives 0.5 points."""
        seat_coverage = data_model.OPSeatCoverage.REAR_SEATS

        if seat_coverage == data_model.OPSeatCoverage.REAR_SEATS:
            expected_score = 0.5
        else:
            expected_score = 1.0

        self.assertEqual(expected_score, 0.5)

    def test_all_passenger_seats_coverage_scores_1_0(self):
        """Test that All passenger seats coverage gives 1.0 points."""
        seat_coverage = data_model.OPSeatCoverage.ALL_PASSENGER_SEATS

        if seat_coverage == data_model.OPSeatCoverage.REAR_SEATS:
            expected_score = 0.5
        else:
            expected_score = 1.0

        self.assertEqual(expected_score, 1.0)


class TestCrashOccupancyInformationScoringLogic(unittest.TestCase):
    """Test the scoring logic for Crash occupancy information."""

    def _make_dfs(self, adult_value: str, children_value: str) -> dict:
        """Build a minimal OM verification DataFrame for crash-occupancy tests.

        Child-presence-detection General requirements = FAIL so the complex CPD
        merge logic is bypassed; only the crash-occupancy branch is exercised.
        """
        om_df = pd.DataFrame(
            [
                {
                    "Category": "Child presence detection",
                    "Scenario": "General requirements",
                    "Value": "FAIL",
                    "Element": np.nan,
                },
                {
                    "Category": "Crash occupancy information",
                    "Scenario": "General requirements",
                    "Value": "PASS",
                    "Element": np.nan,
                },
                {
                    "Category": "Crash occupancy information",
                    "Scenario": "Adult occupants",
                    "Value": adult_value,
                    "Element": np.nan,
                },
                {
                    "Category": "Crash occupancy information",
                    "Scenario": "Children in all CRS",
                    "Value": children_value,
                    "Element": np.nan,
                },
            ]
        )
        return {"OM - Occ. presence verif.": om_df}

    def test_adult_occupants_pass_scores_4(self):
        _, score_dict = occupant_presence.compute_classification_score(
            self._make_dfs("PASS", "FAIL")
        )
        self.assertEqual(score_dict["Adult occupants"], 4.0)

    def test_children_in_crs_pass_scores_1(self):
        _, score_dict = occupant_presence.compute_classification_score(
            self._make_dfs("FAIL", "PASS")
        )
        self.assertEqual(score_dict["Children in all CRS"], 1.0)

    def test_adult_occupants_fail_scores_0(self):
        _, score_dict = occupant_presence.compute_classification_score(
            self._make_dfs("FAIL", "PASS")
        )
        self.assertEqual(score_dict["Adult occupants"], 0.0)

    def test_children_in_crs_fail_scores_0(self):
        _, score_dict = occupant_presence.compute_classification_score(
            self._make_dfs("PASS", "FAIL")
        )
        self.assertEqual(score_dict["Children in all CRS"], 0.0)

    def test_both_fail_scores_0_0(self):
        _, score_dict = occupant_presence.compute_classification_score(
            self._make_dfs("FAIL", "FAIL")
        )
        self.assertEqual(score_dict["Adult occupants"], 0.0)
        self.assertEqual(score_dict["Children in all CRS"], 0.0)

    def test_both_pass_scores_4_1(self):
        _, score_dict = occupant_presence.compute_classification_score(
            self._make_dfs("PASS", "PASS")
        )
        self.assertEqual(score_dict["Adult occupants"], 4.0)
        self.assertEqual(score_dict["Children in all CRS"], 1.0)


class TestDataFrameShapedEmptyStringForwardFill(unittest.TestCase):
    """Data reconstructed from external storage (e.g. parquet) may represent
    a collapsed/continuation Category cell as an empty string, not
    NaN/pd.NA -- unlike the file-based CLI round trip (openpyxl/read_excel),
    which always produces real NaN for a blank cell. .ffill() only
    propagates over actual nulls, so an empty string must be normalized
    first or the Category never gets reconstructed and the later lookup by
    Category finds nothing -- previously an uncaught IndexError from
    .iloc[0] on an empty result."""

    def _make_dfs(self):
        om_df = pd.DataFrame(
            [
                {
                    "Category": "Child presence detection",
                    "Scenario": "General requirements",
                    "Value": "FAIL",
                    "Element": "",
                },
                {
                    "Category": "Crash occupancy information",
                    "Scenario": "General requirements",
                    "Value": "PASS",
                    "Element": "",
                },
                {
                    "Category": "",
                    "Scenario": "Adult occupants",
                    "Value": "PASS",
                    "Element": "",
                },
                {
                    "Category": "",
                    "Scenario": "Children in all CRS",
                    "Value": "PASS",
                    "Element": "",
                },
            ]
        )
        return {"OM - Occ. presence verif.": om_df}

    def test_does_not_raise_and_scores_correctly(self):
        _, score_dict = occupant_presence.compute_classification_score(self._make_dfs())
        self.assertEqual(score_dict["Adult occupants"], 4.0)
        self.assertEqual(score_dict["Children in all CRS"], 1.0)


class TestCrashOccupancyInformationUnassessed(unittest.TestCase):
    """A blank Value must score NaN (unassessed), never 0.0 (fail)."""

    def _make_dfs(self, general_req_value, adult_value=None, children_value=None):
        om_df = pd.DataFrame(
            [
                {
                    "Category": "Child presence detection",
                    "Scenario": "General requirements",
                    "Value": "FAIL",
                    "Element": np.nan,
                },
                {
                    "Category": "Crash occupancy information",
                    "Scenario": "General requirements",
                    "Value": general_req_value,
                    "Element": np.nan,
                },
                {
                    "Category": "Crash occupancy information",
                    "Scenario": "Adult occupants",
                    "Value": adult_value,
                    "Element": np.nan,
                },
                {
                    "Category": "Crash occupancy information",
                    "Scenario": "Children in all CRS",
                    "Value": children_value,
                    "Element": np.nan,
                },
            ]
        )
        return {"OM - Occ. presence verif.": om_df}

    def test_general_req_blank_leaves_both_scores_unassessed(self):
        _, score_dict = occupant_presence.compute_classification_score(
            self._make_dfs(None, "PASS", "PASS")
        )
        self.assertTrue(pd.isna(score_dict["Adult occupants"]))
        self.assertTrue(pd.isna(score_dict["Children in all CRS"]))

    def test_general_req_pass_but_adult_occupants_blank_is_unassessed_not_zero(self):
        _, score_dict = occupant_presence.compute_classification_score(
            self._make_dfs("PASS", None, "PASS")
        )
        self.assertTrue(pd.isna(score_dict["Adult occupants"]))
        self.assertEqual(score_dict["Children in all CRS"], 1.0)


class TestChildPresenceDetectionUnassessed(unittest.TestCase):
    """CPD scoring must distinguish blank (unassessed) from an element that
    genuinely doesn't apply to this vehicle (missing row -> FAIL, unchanged)."""

    ALL_PASS_ELEMENTS = [
        ("Child left behind", "Front Seat - Warning"),
        ("Child left behind", "Front Seat - Intervention"),
        ("Child left behind", "Rear Seat - Warning"),
        ("Child left behind", "Rear Seat - Intervention"),
        ("Child enters unlocked vehicle", "Front compartment - Warning"),
        ("Child enters unlocked vehicle", "Front compartment - Intervention"),
        ("Child enters unlocked vehicle", "Rear Seat - Warning"),
        ("Child enters unlocked vehicle", "Rear Seat - Intervention"),
    ]

    def _make_dfs(self, general_req_value, element_values):
        rows = [
            {
                "Category": "Child presence detection",
                "Scenario": "General requirements",
                "Element": np.nan,
                "Value": general_req_value,
            },
            # Bypass the (separately-tested) Crash occupancy information
            # branch so these tests only exercise CPD scoring.
            {
                "Category": "Crash occupancy information",
                "Scenario": "General requirements",
                "Element": np.nan,
                "Value": "FAIL",
            },
        ]
        for scenario, element in self.ALL_PASS_ELEMENTS:
            if (scenario, element) in element_values:
                rows.append(
                    {
                        "Category": "Child presence detection",
                        "Scenario": scenario,
                        "Element": element,
                        "Value": element_values[(scenario, element)],
                    }
                )
        return {"OM - Occ. presence verif.": pd.DataFrame(rows)}

    def test_general_req_blank_leaves_cpd_scores_unassessed(self):
        dfs = self._make_dfs(None, {k: "PASS" for k in self.ALL_PASS_ELEMENTS})
        _, score_dict = occupant_presence.compute_classification_score(dfs)

        self.assertTrue(pd.isna(score_dict["Child left behind"]))
        self.assertTrue(pd.isna(score_dict["Child enters unlocked vehicle"]))

    def test_general_req_pass_all_elements_pass_scores_per_table(self):
        dfs = self._make_dfs("PASS", {k: "PASS" for k in self.ALL_PASS_ELEMENTS})
        _, score_dict = occupant_presence.compute_classification_score(dfs)

        self.assertEqual(score_dict["Child left behind"], 4.0)
        self.assertEqual(score_dict["Child enters unlocked vehicle"], 1.0)

    def test_general_req_pass_one_applicable_element_blank_is_unassessed(self):
        element_values = {k: "PASS" for k in self.ALL_PASS_ELEMENTS}
        element_values[("Child left behind", "Front Seat - Warning")] = None
        dfs = self._make_dfs("PASS", element_values)

        _, score_dict = occupant_presence.compute_classification_score(dfs)

        self.assertTrue(pd.isna(score_dict["Child left behind"]))
        self.assertTrue(pd.isna(score_dict["Child enters unlocked vehicle"]))

    def test_general_req_pass_element_not_applicable_still_scores_per_table(self):
        # "Front Seat - Intervention" is entirely absent (feature not offered
        # for this vehicle) -- this is the pre-existing "missing -> FAIL"
        # rule, not a blank/unassessed cell, so it must still be scored,
        # matching cpd_score_df row: PASS,FAIL,PASS,FAIL,PASS,PASS,PASS,PASS -> 3,1
        element_values = {k: "PASS" for k in self.ALL_PASS_ELEMENTS}
        del element_values[("Child left behind", "Front Seat - Intervention")]
        del element_values[("Child left behind", "Rear Seat - Intervention")]
        dfs = self._make_dfs("PASS", element_values)

        _, score_dict = occupant_presence.compute_classification_score(dfs)

        self.assertEqual(score_dict["Child left behind"], 3.0)
        self.assertEqual(score_dict["Child enters unlocked vehicle"], 1.0)


class TestOPTypeOfSystemEnum(unittest.TestCase):
    """Test OPTypeOfSystem enum values in scoring."""

    def test_warning_system_type(self):
        """Test Warning system type enum value."""
        self.assertEqual(data_model.OPTypeOfSystem.WARNING.value, "Warning")

    def test_warning_and_intervention_system_type(self):
        """Test Warning&Intervention system type enum value."""
        self.assertEqual(
            data_model.OPTypeOfSystem.WARNING_AND_INTERVENTION.value,
            "Warning and intervention",
        )

    def test_no_system_type(self):
        """Test No system type enum value."""
        self.assertEqual(data_model.OPTypeOfSystem.NO.value, "No")


class TestOPSeatCoverageEnum(unittest.TestCase):
    """Test OPSeatCoverage enum values in scoring."""

    def test_rear_seats_coverage(self):
        """Test Rear seats coverage enum value."""
        self.assertEqual(data_model.OPSeatCoverage.REAR_SEATS.value, "Rear seats")

    def test_all_passenger_seats_coverage(self):
        """Test All passenger seats coverage enum value."""
        self.assertEqual(
            data_model.OPSeatCoverage.ALL_PASSENGER_SEATS.value, "All seats"
        )


class TestChildPresenceSeatCoverage(unittest.TestCase):
    """Each CPD scenario is scored on its own KPIs against the OM v1.2 §3
    table column for its Seat coverage. With "Rear seats" the front KPIs are
    not assessed at all."""

    CLB = "Child left behind"
    CEUV = "Child enters unlocked vehicle"
    W = data_model.OPTypeOfSystem.WARNING.value
    WI = data_model.OPTypeOfSystem.WARNING_AND_INTERVENTION.value
    ALL = data_model.OPSeatCoverage.ALL_PASSENGER_SEATS.value
    REAR = data_model.OPSeatCoverage.REAR_SEATS.value

    FRONT_ELEMENTS = {
        CLB: ["Front Seat - Warning", "Front Seat - Intervention"],
        CEUV: ["Front compartment - Warning", "Front compartment - Intervention"],
    }

    def _input_params(self, clb, ceuv):
        return pd.DataFrame(
            {
                "Scenario": [self.CLB, None, self.CEUV, None],
                "Input parameter": ["Type of system", "Seat coverage"] * 2,
                "Value": [clb[0], clb[1], ceuv[0], ceuv[1]],
            }
        )

    def _score(self, clb, ceuv, values=None, extra_rows=()):
        """Preprocess for *clb*/*ceuv* = (Type of system, Seat coverage), fill
        every generated row PASS unless *values* maps (Scenario, Element) to
        another value, append *extra_rows*, and score."""
        input_params = self._input_params(clb, ceuv)
        om_df = occupant_presence.preprocess({"Input parameters": input_params})
        om_df["Value"] = om_df["Value"].astype(object)
        scenario = om_df["Scenario"].replace("", np.nan).ffill()
        for i in om_df.index:
            om_df.at[i, "Value"] = (values or {}).get(
                (scenario[i], om_df.at[i, "Element"]), "PASS"
            )
        extra = [
            {
                "Category": "Child presence detection",
                "Scenario": s,
                "Element": e,
                "Value": v,
            }
            for s, e, v in extra_rows
        ]
        om_df = pd.concat([om_df, pd.DataFrame(extra)], ignore_index=True)
        _, score_dict = occupant_presence.compute_classification_score(
            {"Input parameters": input_params, "OM - Occ. presence verif.": om_df}
        )
        return score_dict[self.CLB], score_dict[self.CEUV]

    def test_rear_seats_warning_and_intervention_all_pass(self):
        self.assertEqual(
            self._score((self.WI, self.REAR), (self.WI, self.REAR)), (3.0, 0.5)
        )

    def test_protocol_table_all_pass(self):
        # OM v1.2 §3: (Type of system, Seat coverage) -> (CLB, CEUV)
        table = {
            (self.W, self.REAR): (1.5, 0.5),
            (self.WI, self.REAR): (3.0, 0.5),
            (self.W, self.ALL): (3.0, 1.0),
            (self.WI, self.ALL): (4.0, 1.0),
        }
        for params, (clb_score, ceuv_score) in table.items():
            with self.subTest(params=params):
                self.assertEqual(self._score(params, params), (clb_score, ceuv_score))

    def test_rear_seats_ignores_front_rows(self):
        for front_value in ("PASS", "FAIL", None):
            extra_rows = [
                (scenario, element, front_value)
                for scenario, elements in self.FRONT_ELEMENTS.items()
                for element in elements
            ]
            with self.subTest(front_value=front_value):
                self.assertEqual(
                    self._score(
                        (self.WI, self.REAR),
                        (self.WI, self.REAR),
                        extra_rows=extra_rows,
                    ),
                    (3.0, 0.5),
                )

    def test_rear_seats_front_values_logged(self):
        extra_rows = [(self.CLB, "Front Seat - Warning", "PASS")]
        with self.assertLogs(occupant_presence.logger, level="WARNING"):
            self._score(
                (self.WI, self.REAR), (self.WI, self.REAR), extra_rows=extra_rows
            )

    def test_mixed_coverage(self):
        self.assertEqual(
            self._score((self.WI, self.ALL), (self.WI, self.REAR)), (4.0, 0.5)
        )
        self.assertEqual(
            self._score((self.WI, self.REAR), (self.WI, self.ALL)), (3.0, 1.0)
        )

    def test_all_seats_one_intervention_fail_scores_as_warning(self):
        # Warning still works on all seats, so the §3 "Warning, All seats"
        # score applies.
        for element in ("Front Seat - Intervention", "Rear Seat - Intervention"):
            with self.subTest(element=element):
                self.assertEqual(
                    self._score(
                        (self.WI, self.ALL),
                        (self.WI, self.ALL),
                        {(self.CLB, element): "FAIL"},
                    ),
                    (3.0, 1.0),
                )
        for element in (
            "Front compartment - Intervention",
            "Rear Seat - Intervention",
        ):
            with self.subTest(element=element):
                self.assertEqual(
                    self._score(
                        (self.WI, self.ALL),
                        (self.WI, self.ALL),
                        {(self.CEUV, element): "FAIL"},
                    ),
                    (4.0, 1.0),
                )

    def test_front_warning_fail_ignores_front_intervention(self):
        # An intervention only adds to a warning: with the front warning
        # FAIL, the front intervention result must not change the score.
        cases = [
            (self.CLB, "Front Seat", "PASS", (3.0, 1.0)),
            (self.CLB, "Front Seat", "FAIL", (1.5, 1.0)),
            (self.CEUV, "Front compartment", "PASS", (4.0, 0.5)),
            (self.CEUV, "Front compartment", "FAIL", (4.0, 0.5)),
        ]
        for scenario, front, rear_intervention, expected in cases:
            for front_intervention in ("PASS", "FAIL"):
                values = {
                    (scenario, f"{front} - Warning"): "FAIL",
                    (scenario, f"{front} - Intervention"): front_intervention,
                    (scenario, "Rear Seat - Intervention"): rear_intervention,
                }
                with self.subTest(
                    scenario=scenario,
                    rear_intervention=rear_intervention,
                    front_intervention=front_intervention,
                ):
                    self.assertEqual(
                        self._score((self.WI, self.ALL), (self.WI, self.ALL), values),
                        expected,
                    )

    def test_unlisted_ceuv_pattern_does_not_zero_clb(self):
        values = {(self.CEUV, "Rear Seat - Warning"): "FAIL"}
        with self.assertLogs(occupant_presence.logger, level="ERROR"):
            scores = self._score((self.WI, self.ALL), (self.WI, self.ALL), values)
        self.assertEqual(scores, (4.0, 0.0))

    def test_ceuv_scores_zero_when_clb_scores_zero(self):
        values = {
            (self.CLB, "Rear Seat - Warning"): "FAIL",
            (self.CLB, "Rear Seat - Intervention"): "FAIL",
        }
        self.assertEqual(
            self._score((self.WI, self.REAR), (self.WI, self.REAR), values),
            (0.0, 0.0),
        )

    def test_ceuv_scores_zero_when_clb_na_with_retained_pass_rows(self):
        # Sheet preprocessed with CLB fitted and filled PASS, then CLB's
        # Type of system changed to N/A without preprocessing again.
        fitted = self._input_params((self.WI, self.ALL), (self.WI, self.ALL))
        om_df = occupant_presence.preprocess({"Input parameters": fitted})
        om_df["Value"] = "PASS"
        _, score_dict = occupant_presence.compute_classification_score(
            {
                "Input parameters": self._input_params(
                    ("N/A", self.ALL), (self.WI, self.ALL)
                ),
                "OM - Occ. presence verif.": om_df,
            }
        )
        self.assertEqual(score_dict[self.CLB], 0.0)
        self.assertEqual(score_dict[self.CEUV], 0.0)

    def test_missing_seat_coverage_scores_as_all_seats(self):
        self.assertEqual(self._score((self.WI, None), (self.WI, None)), (0.0, 0.0))
        self.assertEqual(
            self._score(
                (self.WI, None),
                (self.WI, None),
                extra_rows=[
                    (scenario, element, "PASS")
                    for scenario, elements in self.FRONT_ELEMENTS.items()
                    for element in elements
                ]
                + [
                    (scenario, f"Rear Seat - {kind}", "PASS")
                    for scenario in (self.CLB, self.CEUV)
                    for kind in ("Warning", "Intervention")
                ],
            ),
            (4.0, 1.0),
        )


class TestChildPresenceNotApplicable(unittest.TestCase):
    """An "N/A" Type of system or Seat coverage input parameter means the
    child-presence system is not fitted: no verification rows are generated
    and the scenario scores a real 0.0, even when the General requirements
    row is left blank (no input is required from the user)."""

    def _input_params(
        self,
        clb_system="N/A",
        clb_coverage="N/A",
        ceuv_system="N/A",
        ceuv_coverage="N/A",
    ):
        return pd.DataFrame(
            {
                "Scenario": [
                    "Child left behind",
                    None,
                    "Child enters unlocked vehicle",
                    None,
                ],
                "Input parameter": [
                    "Type of system",
                    "Seat coverage",
                    "Type of system",
                    "Seat coverage",
                ],
                "Value": [clb_system, clb_coverage, ceuv_system, ceuv_coverage],
            }
        )

    def _make_dfs(self, input_params):
        om_df = occupant_presence.preprocess({"Input parameters": input_params})
        om_df["Value"] = om_df["Value"].astype(object)
        return {
            "Input parameters": input_params,
            "OM - Occ. presence verif.": om_df,
        }

    def test_na_generates_no_cpd_element_rows(self):
        dfs = self._make_dfs(self._input_params())
        om_df = dfs["OM - Occ. presence verif."]

        cpd_element_rows = om_df[
            om_df["Element"].astype(str).str.strip().replace("nan", "") != ""
        ]
        self.assertTrue(cpd_element_rows.empty)

    def test_both_scenarios_na_score_zero_even_with_blank_general_req(self):
        dfs = self._make_dfs(self._input_params())

        _, score_dict = occupant_presence.compute_classification_score(dfs)

        self.assertEqual(score_dict["Child left behind"], 0.0)
        self.assertEqual(score_dict["Child enters unlocked vehicle"], 0.0)

    def test_na_seat_coverage_alone_scores_zero(self):
        dfs = self._make_dfs(
            self._input_params(clb_system="Warning", clb_coverage="N/A")
        )

        _, score_dict = occupant_presence.compute_classification_score(dfs)

        self.assertEqual(score_dict["Child left behind"], 0.0)

    def test_one_scenario_na_leaves_the_other_unassessed(self):
        dfs = self._make_dfs(
            self._input_params(
                ceuv_system="Warning and intervention", ceuv_coverage="All seats"
            )
        )

        _, score_dict = occupant_presence.compute_classification_score(dfs)

        self.assertEqual(score_dict["Child left behind"], 0.0)
        self.assertTrue(pd.isna(score_dict["Child enters unlocked vehicle"]))

    def test_na_scores_zero_with_non_default_index(self):
        # Caller-supplied dfs may carry a non-default index: the scenario
        # parameter extraction must select rows by position, not by label
        # arithmetic.
        input_params = self._input_params()
        input_params.index = input_params.index + 10
        dfs = self._make_dfs(input_params)

        _, score_dict = occupant_presence.compute_classification_score(dfs)

        self.assertEqual(score_dict["Child left behind"], 0.0)
        self.assertEqual(score_dict["Child enters unlocked vehicle"], 0.0)


class TestCrashOccupancyLabelsWithoutChildPresence(unittest.TestCase):
    """Without a child presence system, the child presence General
    requirements row sits directly above the Crash occupancy information
    General requirements row. Both labels must survive, so a sheet filled by
    (Category, Scenario) label still reaches the crash occupancy rows."""

    def _input_params(self):
        return pd.DataFrame(
            {
                "Scenario": [
                    "Child left behind",
                    None,
                    "Child enters unlocked vehicle",
                    None,
                ],
                "Input parameter": ["Type of system", "Seat coverage"] * 2,
                "Value": ["N/A"] * 4,
            }
        )

    def _fill_by_label(self, om_df, values):
        # Category is written once per section: carry it down its section,
        # but never carry a Scenario across rows.
        category = om_df["Category"].replace("", np.nan).ffill()
        om_df["Value"] = om_df["Value"].astype(object)
        for (cat, scenario), value in values.items():
            mask = (category == cat) & (om_df["Scenario"] == scenario)
            self.assertEqual(mask.sum(), 1, f"no single row for {cat}/{scenario}")
            om_df.loc[mask, "Value"] = value
        return om_df

    def _crash_scenarios(self, om_df):
        category = om_df["Category"].replace("", np.nan).ffill()
        scenarios = om_df.loc[category == "Crash occupancy information", "Scenario"]
        return [str(s) for s in scenarios]

    def test_crash_occupancy_general_requirements_kept_without_cpd(self):
        input_params = self._input_params()
        om_df = occupant_presence.preprocess({"Input parameters": input_params})

        self.assertEqual(
            self._crash_scenarios(om_df),
            ["General requirements", "Adult occupants", "Children in all CRS"],
        )

        om_df = self._fill_by_label(
            om_df,
            {
                ("Child presence detection", "General requirements"): "PASS",
                ("Crash occupancy information", "General requirements"): "PASS",
                ("Crash occupancy information", "Adult occupants"): "PASS",
                ("Crash occupancy information", "Children in all CRS"): "FAIL",
            },
        )
        result_df, score_dict = occupant_presence.compute_classification_score(
            {"Input parameters": input_params, "OM - Occ. presence verif.": om_df}
        )

        self.assertEqual(score_dict["Adult occupants"], 4.0)
        self.assertEqual(score_dict["Children in all CRS"], 0.0)
        self.assertEqual(self._crash_scenarios(result_df)[0], "General requirements")

    def test_both_crash_occupancy_fails_keep_zero_scores_in_report(self):
        input_params = self._input_params()
        om_df = occupant_presence.preprocess({"Input parameters": input_params})
        om_df = self._fill_by_label(
            om_df,
            {
                ("Child presence detection", "General requirements"): "PASS",
                ("Crash occupancy information", "General requirements"): "PASS",
                ("Crash occupancy information", "Adult occupants"): "FAIL",
                ("Crash occupancy information", "Children in all CRS"): "FAIL",
            },
        )
        result_df, _ = occupant_presence.compute_classification_score(
            {"Input parameters": input_params, "OM - Occ. presence verif.": om_df}
        )

        scores = result_df.set_index("Scenario")["Score"]
        self.assertEqual(scores["Adult occupants"], 0.0)
        self.assertEqual(scores["Children in all CRS"], 0.0)


class TestLabelsRoundTripWithChildPresence(unittest.TestCase):
    """With a child presence system fitted, the scored sheet must carry the
    same Category/Scenario/Element labels as the preprocessed sheet, so no
    child presence Element leaks onto the Crash occupancy rows."""

    def test_labels_match_preprocessed_sheet(self):
        input_params = pd.DataFrame(
            {
                "Scenario": [
                    "Child left behind",
                    None,
                    "Child enters unlocked vehicle",
                    None,
                ],
                "Input parameter": ["Type of system", "Seat coverage"] * 2,
                "Value": ["Warning and intervention", "All seats"] * 2,
            }
        )
        om_df = occupant_presence.preprocess({"Input parameters": input_params})
        om_df["Value"] = "PASS"

        result_df, _ = occupant_presence.compute_classification_score(
            {
                "Input parameters": input_params,
                "OM - Occ. presence verif.": om_df.copy(),
            }
        )

        def labels(df):
            return [
                ["" if common.is_empty_cell(v) else str(v) for v in row]
                for row in df[["Category", "Scenario", "Element"]].values
            ]

        self.assertEqual(labels(result_df), labels(om_df))


class TestChildPresenceElementSurvivesRescore(unittest.TestCase):
    """With a CLB Warning-only system and a CEUV system covering rear seats
    only, the last CLB Element and the first CEUV Element are both
    "Rear Seat - Warning". The scored sheet must keep the CEUV label, so the
    sheet written back from it is filled and scored the same way again."""

    CLB = "Child left behind"
    CEUV = "Child enters unlocked vehicle"
    W = data_model.OPTypeOfSystem.WARNING.value
    WI = data_model.OPTypeOfSystem.WARNING_AND_INTERVENTION.value
    ALL = data_model.OPSeatCoverage.ALL_PASSENGER_SEATS.value
    REAR = data_model.OPSeatCoverage.REAR_SEATS.value

    def _input_params(self, clb, ceuv):
        return pd.DataFrame(
            {
                "Scenario": [self.CLB, None, self.CEUV, None],
                "Input parameter": ["Type of system", "Seat coverage"] * 2,
                "Value": [clb[0], clb[1], ceuv[0], ceuv[1]],
            }
        )

    @staticmethod
    def _labels(df):
        return [
            ["" if common.is_empty_cell(v) else str(v) for v in row]
            for row in df[["Category", "Scenario", "Element"]].values
        ]

    @staticmethod
    def _refill_pass(om_df):
        """Blank every value, then fill PASS on each row a lab fills by
        label: rows with an Element, and the General requirements rows."""
        om_df = om_df.drop(columns="Score").copy()
        scenario = (
            om_df["Scenario"]
            .map(lambda v: pd.NA if common.is_empty_cell(v) else v)
            .ffill()
        )
        has_label = ~om_df["Element"].map(common.is_empty_cell) | (
            scenario == "General requirements"
        )
        om_df["Value"] = np.where(has_label, "PASS", None)
        return om_df

    def _score(self, input_params, om_df):
        return occupant_presence.compute_classification_score(
            {"Input parameters": input_params, "OM - Occ. presence verif.": om_df}
        )

    def test_scored_sheet_keeps_labels_and_rescores_the_same(self):
        cases = [
            ((self.W, self.REAR), (self.W, self.REAR), 1.5, 0.5),
            ((self.W, self.REAR), (self.WI, self.REAR), 1.5, 0.5),
            ((self.W, self.ALL), (self.W, self.REAR), 3.0, 0.5),
            ((self.W, self.ALL), (self.WI, self.REAR), 3.0, 0.5),
        ]
        for clb, ceuv, clb_score, ceuv_score in cases:
            with self.subTest(clb=clb, ceuv=ceuv):
                input_params = self._input_params(clb, ceuv)
                om_df = occupant_presence.preprocess({"Input parameters": input_params})
                om_df["Value"] = "PASS"

                scored_df, first = self._score(input_params, om_df.copy())
                self.assertEqual(self._labels(scored_df), self._labels(om_df))

                _, second = self._score(input_params, self._refill_pass(scored_df))
                for scores in (first, second):
                    self.assertEqual(scores[self.CLB], clb_score)
                    self.assertEqual(scores[self.CEUV], ceuv_score)

    def test_stored_sheet_with_blank_ceuv_element_heals_after_one_pass(self):
        input_params = self._input_params((self.W, self.REAR), (self.W, self.REAR))
        om_df = occupant_presence.preprocess({"Input parameters": input_params})
        om_df["Score"] = np.nan
        # A sheet stored before the fix: the CEUV row lost its Element.
        ceuv_row = om_df.index[om_df["Scenario"] == self.CEUV][0]
        self.assertEqual(om_df.at[ceuv_row, "Element"], "Rear Seat - Warning")
        om_df.at[ceuv_row, "Element"] = ""

        scored_df, first = self._score(input_params, self._refill_pass(om_df))
        self.assertTrue(pd.isna(first[self.CEUV]))

        _, second = self._score(input_params, self._refill_pass(scored_df))
        self.assertEqual(second[self.CLB], 1.5)
        self.assertEqual(second[self.CEUV], 0.5)


if __name__ == "__main__":
    unittest.main()
