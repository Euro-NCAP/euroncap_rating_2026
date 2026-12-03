# Copyright 2025-2026, Euro NCAP IVZW
# Created by IVEX NV (https://ivex.ai)
#
# Licensed under the Apache License 2.0.
# See http://www.apache.org/licenses/LICENSE-2.0 for details.

"""Report-only prediction collector for crash_protection
(consistency.find_prediction_inconsistencies) and its integration into
integrity.find_consistency_findings. Asymmetric legform patterns are
accepted; the two aPLI rows must still match each other
(apli_rows_mismatch)."""

import unittest

import openpyxl
import openpyxl.utils

from euroncap_rating_2026 import common
from euroncap_rating_2026.crash_protection import consistency, integrity


# Worksheet geometry of the legform matrix (see consistency._legform_row):
# matrix rows 0..2 are worksheet rows 27..29, matrix column j is worksheet
# column 5+j (E..Y, 21 positions).
LEGFORM_WS_ROWS = (27, 28, 29)


class TestLegformPredictionFindings(unittest.TestCase):
    def setUp(self):
        from importlib.resources import files

        self.pristine_path = str(files("data").joinpath("cp_template.xlsx"))
        self.wb = openpyxl.load_workbook(self.pristine_path, data_only=True)
        self.ws = self.wb["CP - VRU Prediction"]

    def test_pristine_template_has_no_findings(self):
        # An untouched template trips no_prediction_provided for every
        # section the missing-input check does not cover: Headforms,
        # Pelvis Impact (Upper legform), and Leg Impact (both aPLI rows).
        findings = consistency.find_prediction_inconsistencies(self.wb)

        self.assertEqual(
            {f.check for f in findings}, {common.CHECK_NO_PREDICTION_PROVIDED}
        )
        self.assertEqual(
            {f.row_identity.get("Section") for f in findings},
            {
                "Headforms",
                "Upper legform (Pelvis Impact)",
                "aPLI - Femur / aPLI - Knee & Tibia (Leg Impact)",
            },
        )
        self.assertEqual({f.cell for f in findings}, {"A1", "A27", "A28"})

    def test_symmetric_pattern_is_clean(self):
        self.ws["E27"] = "T"
        self.ws["Y27"] = "ST"

        findings = consistency.find_prediction_inconsistencies(self.wb)

        # Pelvis Impact now has a prediction, so only Leg Impact and
        # Headforms (still untouched) trip no_prediction_provided.
        self.assertEqual(
            {f.check for f in findings}, {common.CHECK_NO_PREDICTION_PROVIDED}
        )
        self.assertEqual(
            {f.row_identity.get("Section") for f in findings},
            {"Headforms", "aPLI - Femur / aPLI - Knee & Tibia (Leg Impact)"},
        )

    def test_asymmetric_sa_st_is_accepted(self):
        # SA at G mirrored by ST at W: the retired symmetry rule flagged
        # both cells; Euro NCAP accepts the pattern, so nothing may
        # be reported for them. Both aPLI rows carry it (apli_rows_mismatch).
        for row in (28, 29):
            self.ws[f"G{row}"] = "SA"
            self.ws[f"W{row}"] = "ST"

        findings = consistency.find_prediction_inconsistencies(self.wb)

        self.assertEqual(
            {f.check for f in findings}, {common.CHECK_NO_PREDICTION_PROVIDED}
        )
        # Leg Impact now has a prediction (G/W), so only Pelvis Impact
        # (still untouched) and Headforms trip no_prediction_provided.
        self.assertEqual(
            {f.row_identity.get("Section") for f in findings},
            {"Headforms", "Upper legform (Pelvis Impact)"},
        )

    def test_scope_attribution_per_legform_row(self):
        # Upper legform (worksheet row 27) belongs to Pelvis Impact; the two
        # aPLI rows (28/29) to Leg Impact. Consuming applications query the
        # two scopes separately and merge them -- attribution must not overlap.
        # Fill only the Pelvis row (asymmetric, mirror left grey, accepted) and
        # leave both aPLI rows empty so the two scopes differ.
        self.ws["E27"] = "T"

        pelvis = consistency.find_prediction_inconsistencies(
            self.wb, "VRU Impact", "Pelvis Impact"
        )
        leg = consistency.find_prediction_inconsistencies(
            self.wb, "VRU Impact", "Leg Impact"
        )
        head = consistency.find_prediction_inconsistencies(
            self.wb, "VRU Impact", "Head Impact"
        )
        combined = consistency.find_prediction_inconsistencies(
            self.wb, "VRU Impact", "Pelvis & Leg Impact"
        )

        leg_section = "aPLI - Femur / aPLI - Knee & Tibia (Leg Impact)"
        # Pelvis has a prediction, so its scope is clean; the empty aPLI rows
        # are reported under Leg Impact only, and the combined alias sees the
        # same single finding. Headforms is its own scope and stays untouched.
        self.assertEqual(pelvis, [])
        self.assertEqual({f.check for f in leg}, {common.CHECK_NO_PREDICTION_PROVIDED})
        self.assertEqual({f.row_identity.get("Section") for f in leg}, {leg_section})
        self.assertEqual(
            {f.row_identity.get("Section") for f in combined}, {leg_section}
        )
        self.assertEqual({f.check for f in head}, {common.CHECK_NO_PREDICTION_PROVIDED})
        self.assertEqual({f.row_identity.get("Section") for f in head}, {"Headforms"})

    def test_find_consistency_findings_accepts_asymmetric_grid(self):
        # A partially filled legform grid is a legitimate submission: no
        # missing_input finding for the empty cells, and no finding for the
        # asymmetric SA either.
        self.ws["G28"] = "SA"
        self.ws["G29"] = "SA"

        findings = integrity.find_consistency_findings(
            self.wb, "VRU Impact", "Leg Impact"
        )

        grid = [f for f in findings if f.sheet == "CP - VRU Prediction"]
        self.assertEqual(grid, [])


class TestNoPredictionProvidedFindings(unittest.TestCase):
    """CP - VRU Prediction's Headforms/Pelvis Impact/Leg Impact sections
    have no per-cell required-input check -- this is what still guarantees
    the OEM entered at least one prediction in each."""

    def setUp(self):
        from importlib.resources import files

        self.pristine_path = str(files("data").joinpath("cp_template.xlsx"))
        self.wb = openpyxl.load_workbook(self.pristine_path, data_only=True)
        self.ws = self.wb["CP - VRU Prediction"]

    def test_headform_prediction_clears_the_finding(self):
        self.ws["E5"] = "Green"

        findings = consistency.find_prediction_inconsistencies(
            self.wb, "VRU Impact", "Head Impact"
        )

        self.assertEqual(findings, [])

    def test_either_apli_row_clears_leg_impact(self):
        # aPLI - Knee & Tibia (row 29) alone is enough to satisfy the
        # combined Leg Impact element -- aPLI - Femur (row 28) can stay
        # untouched.
        self.ws["E29"] = "T"

        findings = consistency.find_prediction_inconsistencies(
            self.wb, "VRU Impact", "Leg Impact"
        )

        self.assertEqual(
            [f for f in findings if f.check == common.CHECK_NO_PREDICTION_PROVIDED],
            [],
        )

    def test_message_and_anchor_cell(self):
        findings = consistency.find_prediction_inconsistencies(
            self.wb, "VRU Impact", "Head Impact"
        )

        self.assertEqual(len(findings), 1)
        finding = findings[0]
        self.assertEqual(finding.check, common.CHECK_NO_PREDICTION_PROVIDED)
        self.assertEqual(finding.sheet, "CP - VRU Prediction")
        self.assertEqual(finding.cell, "A1")
        self.assertIn("Headforms", finding.description)
        self.assertIn("no prediction provided", finding.description)


class TestApliRowsMismatchFindings(unittest.TestCase):
    """aPLI - Femur (row 28) and aPLI - Knee & Tibia (row 29) must carry the
    same prediction at every grid point; each differing point is reported
    with both cells."""

    # Worksheet column of grid point L+n: L+10 is E, L+0 is O, L-10 is Y.
    @staticmethod
    def _col(point):
        return openpyxl.utils.get_column_letter(15 - point)

    def setUp(self):
        from importlib.resources import files

        self.pristine_path = str(files("data").joinpath("cp_template.xlsx"))
        self.wb = openpyxl.load_workbook(self.pristine_path, data_only=True)
        self.ws = self.wb["CP - VRU Prediction"]

    def _mismatches(self, *scope):
        return [
            f
            for f in consistency.find_prediction_inconsistencies(self.wb, *scope)
            if f.check == common.CHECK_APLI_ROWS_MISMATCH
        ]

    def test_identical_rows_are_clean(self):
        for point in range(7, -8, -1):
            mark = "ST" if point % 2 else "SA"
            self.ws[f"{self._col(point)}28"] = mark
            self.ws[f"{self._col(point)}29"] = mark
        self.ws[f"{self._col(0)}28"] = "T"
        self.ws[f"{self._col(0)}29"] = "T"

        self.assertEqual(self._mismatches(), [])

    def test_femur_sa_over_tested_knee_tibia_is_reported(self):
        # Femur ST at odd points, SA at even ones; Knee & Tibia T at 0, SA at
        # +-4, ST elsewhere. The rows differ at 0, +-2 and +-6.
        for point in range(7, -8, -1):
            col = self._col(point)
            self.ws[f"{col}28"] = "ST" if point % 2 else "SA"
            if point == 0:
                self.ws[f"{col}29"] = "T"
            elif abs(point) == 4:
                self.ws[f"{col}29"] = "SA"
            else:
                self.ws[f"{col}29"] = "ST"

        findings = self._mismatches()

        self.assertEqual(
            [f.row_identity["Grid point"] for f in findings],
            ["L+6", "L+2", "L+0", "L-2", "L-6"],
        )
        at_zero = findings[2]
        self.assertEqual(at_zero.sheet, "CP - VRU Prediction")
        self.assertEqual(at_zero.cell, "O28")
        self.assertEqual(at_zero.column, "O")
        self.assertIn("aPLI - Femur (O28) is SA", at_zero.description)
        self.assertIn("aPLI - Knee & Tibia (O29) is T", at_zero.description)

    def test_one_row_filled_other_empty_is_reported(self):
        self.ws["E29"] = "T"

        findings = self._mismatches()

        self.assertEqual(len(findings), 1)
        self.assertEqual(findings[0].cell, "E28")
        self.assertIn("aPLI - Femur (E28) is empty", findings[0].description)
        self.assertIn("aPLI - Knee & Tibia (E29) is T", findings[0].description)

    def test_reported_under_leg_impact_scopes_only(self):
        self.ws["E29"] = "T"

        self.assertEqual(len(self._mismatches("VRU Impact", "Leg Impact")), 1)
        self.assertEqual(len(self._mismatches("VRU Impact", "Pelvis & Leg Impact")), 1)
        self.assertEqual(self._mismatches("VRU Impact", "Pelvis Impact"), [])
        self.assertEqual(self._mismatches("VRU Impact", "Head Impact"), [])

    def test_surfaced_by_find_consistency_findings(self):
        self.ws["E28"] = "ST"
        self.ws["E29"] = "T"

        findings = integrity.find_consistency_findings(
            self.wb, "VRU Impact", "Leg Impact"
        )

        self.assertEqual(
            [f.cell for f in findings if f.check == common.CHECK_APLI_ROWS_MISMATCH],
            ["E28"],
        )


if __name__ == "__main__":
    unittest.main()
