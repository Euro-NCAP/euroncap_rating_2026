# Copyright 2025-2026, Euro NCAP IVZW
# Created by IVEX NV (https://ivex.ai)
#
# Licensed under the Apache License 2.0.
# See http://www.apache.org/licenses/LICENSE-2.0 for details.

"""Driver monitoring General requirements vs the OEM claim.

The four "inform of non functional system" requirements in "DE - DM verif."
must agree with the Functional / Non functional claim of the matching noise
variable in "DE - DM pred.": a Functional element has nothing to inform about
(N/A), a Non functional one must be tested (PASS or FAIL)."""

import unittest
from importlib.resources import files

import openpyxl

from euroncap_rating_2026 import common
from euroncap_rating_2026.safe_driving import consistency, driver_monitoring

# Noise variable row of each claimed element in "DE - DM pred." (Performance
# in column D) and the General requirement it claims.
CLAIMS = {
    "Hand on wheel at 12 o'clock position": 7,
    "Cap": 9,
    "Hat": 10,
    "Dark sunglasses": 4,
}
_INFORM = (
    "Inform with visual and/or auditory cues of non functional system within "
    "10 seconds "
)
REQUIREMENTS = {
    "Hand on wheel at 12 o'clock position": _INFORM
    + "after the driver obstructs the sensor by gripping the upper portion of "
    "the steering wheel",
    "Cap": _INFORM + "after the driver wears a cap",
    "Hat": _INFORM + "after the driver wears a hat",
    "Dark sunglasses": _INFORM + "after the driver wears dark sunglasses",
}


class TestDmClaimPairs(unittest.TestCase):
    def test_each_element_claims_its_own_requirement(self):
        self.assertEqual(consistency.DM_CLAIM_REQUIREMENTS, REQUIREMENTS)

    def test_claimed_requirements_accept_na(self):
        self.assertLessEqual(
            set(REQUIREMENTS.values()),
            set(driver_monitoring.GENERAL_REQUIREMENTS_PASS_FAIL_NA),
        )

    def test_impairment_speed_activation_accepts_na_without_claim(self):
        requirement = (
            "Speed activation condition for the impairment driver states, when "
            "the vehicle is moving forward at a speed of at least 50 km/h"
        )
        self.assertIn(requirement, driver_monitoring.GENERAL_REQUIREMENTS_PASS_FAIL_NA)
        self.assertNotIn(requirement, REQUIREMENTS.values())


class TestDmClaimConsistency(unittest.TestCase):
    def setUp(self):
        self.wb = openpyxl.load_workbook(
            str(files("data").joinpath("sd_template.xlsx")), data_only=True
        )
        self.pred = self.wb["DE - DM pred."]
        verif = self.wb.create_sheet("DE - DM verif.")
        verif.append(["Category", "Scenario", "Value"])
        requirements = driver_monitoring.GENERAL_REQUIREMENTS
        for requirement in requirements:
            verif.append([None, requirement, "PASS"])
        self.verif = verif
        self.value_row = {
            requirement: row for row, requirement in enumerate(requirements, start=2)
        }

    def tearDown(self):
        self.wb.close()

    def _set(self, claim, value, element="Cap"):
        self.pred.cell(CLAIMS[element], 4).value = claim
        self.verif.cell(self.value_row[REQUIREMENTS[element]], 3).value = value
        for other in CLAIMS:
            if other != element:
                # Consistent filler for the other three rows.
                self.pred.cell(CLAIMS[other], 4).value = "Non functional"

    def _findings(self, stage_element=None, stage_subelement=None):
        return consistency.find_prediction_inconsistencies(
            self.wb, stage_element, stage_subelement
        )

    def test_functional_and_na_reports_nothing(self):
        self._set("Functional", "N/A")
        self.assertEqual(self._findings(), [])

    def test_functional_and_pass_or_fail_is_a_mismatch(self):
        for value in ("PASS", "FAIL"):
            with self.subTest(value=value):
                self._set("Functional", value)
                findings = self._findings()
                self.assertEqual(len(findings), 1)
                finding = findings[0]
                self.assertEqual(finding.check, common.CHECK_DM_CLAIM_MISMATCH)
                self.assertEqual(finding.sheet, "DE - DM verif.")
                self.assertEqual(finding.row_identity["Scenario"], REQUIREMENTS["Cap"])
                self.assertIn("Cap", finding.message)
                self.assertIn("Functional", finding.message)
                self.assertIn(value, finding.message)

    def test_non_functional_and_na_is_a_mismatch(self):
        self._set("Non functional", "N/A")
        findings = self._findings()
        self.assertEqual([f.check for f in findings], [common.CHECK_DM_CLAIM_MISMATCH])
        self.assertIn("PASS or FAIL", findings[0].message)

    def test_non_functional_and_pass_or_fail_reports_nothing(self):
        for value in ("PASS", "FAIL"):
            with self.subTest(value=value):
                self._set("Non functional", value)
                self.assertEqual(self._findings(), [])

    def test_every_claimed_element_is_checked(self):
        for element in CLAIMS:
            with self.subTest(element=element):
                self._set("Functional", "PASS", element=element)
                findings = self._findings()
                self.assertEqual(
                    [f.row_identity["Scenario"] for f in findings],
                    [REQUIREMENTS[element]],
                )
                self.verif.cell(self.value_row[REQUIREMENTS[element]], 3).value = "PASS"

    def test_blank_claim_is_not_checkable(self):
        self._set(None, "N/A")
        findings = self._findings()
        self.assertEqual(
            [f.check for f in findings], [common.CHECK_DM_CLAIM_NOT_CHECKABLE]
        )

    def test_missing_prediction_sheet_is_not_checkable(self):
        self._set("Functional", "N/A")
        del self.wb["DE - DM pred."]
        findings = self._findings()
        self.assertEqual(len(findings), len(CLAIMS))
        self.assertTrue(
            all(f.check == common.CHECK_DM_CLAIM_NOT_CHECKABLE for f in findings)
        )

    def test_blank_lab_value_reports_nothing(self):
        self._set(None, None)
        self.assertEqual(self._findings(), [])

    def test_no_verification_sheet_reports_nothing(self):
        self._set("Functional", "PASS")
        del self.wb["DE - DM verif."]
        self.assertEqual(self._findings(), [])

    def test_out_of_scope_reports_nothing(self):
        self._set("Functional", "PASS")
        self.assertEqual(self._findings("Vehicle Assistance", "Speed assistance"), [])
        self.assertEqual(
            len(self._findings("Driver Engagement", "Driver monitoring")), 1
        )

    def test_reads_lab_sheet_with_title_row_and_second_table(self):
        """A lab sheet may carry rows above its first table and a test-point
        table below; the requirements are found under their own header."""
        self._set("Functional", "PASS")
        self.verif.insert_rows(1)
        self.verif["A1"] = "Driver Monitoring - Lab Assessment Sheet"
        self.verif.append([])
        self.verif.append(["Category", "Glance target type", "Value"])
        self.verif.append(["Long distraction", "Non-driving task", "PASS"])

        findings = self._findings()
        self.assertEqual([f.check for f in findings], [common.CHECK_DM_CLAIM_MISMATCH])
        self.assertEqual(
            findings[0].cell, f"C{self.value_row[REQUIREMENTS['Cap']] + 1}"
        )


class TestCheckDmClaims(unittest.TestCase):
    """check_dm_claims on plain values: the OEM claims and the lab's answers
    come from different uploads, so neither needs a workbook."""

    def _claims(self, **overrides):
        claims = {element: "Non functional" for element in CLAIMS}
        claims.update(overrides)
        return claims

    def test_mismatch_from_plain_values(self):
        findings = consistency.check_dm_claims(
            self._claims(Cap="Functional"), {REQUIREMENTS["Cap"]: "pass"}
        )
        self.assertEqual([f.check for f in findings], [common.CHECK_DM_CLAIM_MISMATCH])
        self.assertEqual(findings[0].cell, "")
        self.assertIn("but PASS was entered", findings[0].message)

    def test_na_in_any_case_is_read_as_na(self):
        answers = {REQUIREMENTS["Hat"]: "n/a"}
        self.assertEqual(
            consistency.check_dm_claims(self._claims(Hat="Functional"), answers), []
        )
        self.assertEqual(
            [f.check for f in consistency.check_dm_claims(self._claims(), answers)],
            [common.CHECK_DM_CLAIM_MISMATCH],
        )

    def test_unsupported_or_missing_answer_is_not_checked(self):
        answers = {REQUIREMENTS["Cap"]: "maybe"}
        self.assertEqual(
            consistency.check_dm_claims(self._claims(Cap="Functional"), answers), []
        )
        self.assertEqual(consistency.check_dm_claims(None, {}), [])

    def test_no_prediction_is_not_checkable(self):
        answers = {requirement: "N/A" for requirement in REQUIREMENTS.values()}
        findings = consistency.check_dm_claims(None, answers)
        self.assertEqual(
            [f.check for f in findings],
            [common.CHECK_DM_CLAIM_NOT_CHECKABLE] * len(CLAIMS),
        )
        self.assertIn("DE - DM pred. is missing", findings[0].message)

    def test_read_dm_claims_from_template(self):
        wb = openpyxl.load_workbook(str(files("data").joinpath("sd_template.xlsx")))
        ws = wb["DE - DM pred."]
        ws["D9"] = "Functional"
        claims = consistency.read_dm_claims(ws)
        wb.close()
        self.assertEqual(claims["Cap"], "Functional")
        self.assertEqual(claims["Hat"], "")
        self.assertLessEqual(set(CLAIMS), set(claims))


if __name__ == "__main__":
    unittest.main()
