# Copyright 2025-2026, Euro NCAP IVZW
# Created by IVEX NV (https://ivex.ai)
#
# Licensed under the Apache License 2.0.
# See http://www.apache.org/licenses/LICENSE-2.0 for details.

"""Report-only prediction-consistency rules for the safe_driving domain.

- stale_acc_cut_out: the "VA - ACC pred." cut-out matrices carry speeds from a
  superseded template layout. A consuming application matches a test run to a
  prediction row by those very speeds, so a superseded sheet matches nothing,
  its Value cells stay blank, and a blank Value inherits the OEM's prediction
  at full credit (acc_performance.compute_score). Nothing else in the pipeline
  notices -- the version stamp cannot, since every layout stamped 5.4.5.
- dm_claim_mismatch / dm_claim_not_checkable: the four "inform of non
  functional system" Driver monitoring General requirements must agree with
  the OEM's claim for the matching noise variable in "DE - DM pred.": N/A when
  the element is claimed Functional, PASS or FAIL when it is claimed Non
  functional. A missing prediction sheet or a blank claim cannot be checked.
"""

import logging

import openpyxl

from euroncap_rating_2026 import common

logger = logging.getLogger(__name__)

ACC_PREDICTION_SHEET = "VA - ACC pred."
# (VUT speed, Target speed) of each cut-out test point, in matrix row order --
# Safe Driving - Vehicle Assistance v1.2, pp. 17 (Car-to-Car) and 21
# (Car-to-Motorcyclist). "Target speed" is the lead vehicle (SOV) that cuts out
# to reveal the standstill GVT/EMT; see
# acc_performance.get_green_v_reduction_threshold.
_EXPECTED_CUT_OUT_ROWS = (("70 km/h", "50 km/h"), ("90 km/h", "70 km/h"))
_CUT_OUT_MATRICES = ("CCR cut-out", "CMR cut-out")


def _cell_text(value) -> str:
    """A label cell as a comparable string: None becomes "", and internal
    whitespace is collapsed so a stray double space in "70  km/h" doesn't read
    as a superseded template."""
    if value is None:
        return ""
    return " ".join(str(value).strip().split())


def _find_stale_acc_cut_out_rows(wb, stage_element, stage_subelement) -> list:
    """One finding per cut-out matrix whose (VUT speed, Target speed) pairs are
    not the protocol's. Locates each matrix by its label in column A rather
    than by a fixed row, so inserting rows elsewhere in the sheet can't
    silently disable the check."""
    if not common.stage_elements_in_scope(
        [("Vehicle Assistance", "ACC performance")], stage_element, stage_subelement
    ):
        return []
    if ACC_PREDICTION_SHEET not in wb.sheetnames:
        return []

    ws = wb[ACC_PREDICTION_SHEET]
    findings = []
    for label in _CUT_OUT_MATRICES:
        header_row = next(
            (
                row
                for row in range(1, ws.max_row + 1)
                if _cell_text(ws.cell(row=row, column=1).value) == label
            ),
            None,
        )
        if header_row is None:
            # A missing matrix is a structural problem the integrity layer
            # reports; not this rule's finding.
            continue

        # The header row carries the column labels, the row after it the
        # impact locations, then one row per test point.
        first_point_row = header_row + 2
        found = tuple(
            (
                _cell_text(ws.cell(row=row, column=1).value),
                _cell_text(ws.cell(row=row, column=2).value),
            )
            for row in range(
                first_point_row, first_point_row + len(_EXPECTED_CUT_OUT_ROWS)
            )
        )
        if found == _EXPECTED_CUT_OUT_ROWS:
            continue

        expected_desc = ", ".join(
            f"{vut} / {target}" for vut, target in _EXPECTED_CUT_OUT_ROWS
        )
        found_desc = ", ".join(
            f"{vut or '(empty)'} / {target or '(empty)'}" for vut, target in found
        )
        findings.append(
            common.ConsistencyFinding(
                sheet=ACC_PREDICTION_SHEET,
                column=label,
                cell=f"A{first_point_row}",
                row_identity={"Scenario": label},
                check=common.CHECK_STALE_ACC_CUT_OUT,
                message=(
                    f"{ACC_PREDICTION_SHEET} — {label}: the VUT speed / Target "
                    f"speed pairs are {found_desc}, but this protocol version "
                    f"expects {expected_desc}. This prediction sheet comes from "
                    f"a superseded template, so its test results cannot be "
                    f"matched and the predictions would be scored as if no data "
                    f"had been uploaded. Please re-enter the predictions in a "
                    f"freshly generated template."
                ),
            )
        )
    return findings


DM_PREDICTION_SHEET = "DE - DM pred."
DM_VERIFICATION_SHEET = "DE - DM verif."
# "DE - DM pred." noise-variable element -> the General requirement it claims.
_INFORM_PREFIX = (
    "Inform with visual and/or auditory cues of non functional system within "
    "10 seconds "
)
DM_CLAIM_REQUIREMENTS = {
    "Hand on wheel at 12 o'clock position": _INFORM_PREFIX
    + "after the driver obstructs the sensor by gripping the upper portion of "
    "the steering wheel",
    "Cap": _INFORM_PREFIX + "after the driver wears a cap",
    "Hat": _INFORM_PREFIX + "after the driver wears a hat",
    "Dark sunglasses": _INFORM_PREFIX + "after the driver wears dark sunglasses",
}


def read_dm_claims(ws) -> dict:
    """Element -> Performance claim text ("" when blank) of the "Noise
    variables" table of a "DE - DM pred." worksheet, located by its label in
    column A. Element is column C, Performance column D; the table ends at
    its first blank row."""
    header_row = next(
        (
            row
            for row in range(1, ws.max_row + 1)
            if _cell_text(ws.cell(row=row, column=1).value) == "Noise variables"
        ),
        None,
    )
    claims = {}
    if header_row is None:
        return claims
    for row in range(header_row + 1, ws.max_row + 1):
        labels = [_cell_text(ws.cell(row=row, column=col).value) for col in (1, 2, 3)]
        if not any(labels):
            break
        if labels[2]:
            claims[labels[2]] = _cell_text(ws.cell(row=row, column=4).value)
    return claims


def read_dm_claim_answers(ws) -> tuple:
    """(answers, cells) of the claimed General requirements in a "DE - DM
    verif." worksheet: requirement -> Value and requirement -> cell
    coordinate. Every row whose column A reads "Category" is a table header;
    the requirements are read under any header carrying both "Scenario" and
    "Value", so rows above the first table don't matter."""
    answers, cells = {}, {}
    scenario_col = value_col = None
    for row in range(1, ws.max_row + 1):
        if _cell_text(ws.cell(row=row, column=1).value) == "Category":
            header = [_cell_text(cell.value) for cell in ws[row]]
            has_columns = "Scenario" in header and "Value" in header
            scenario_col = header.index("Scenario") + 1 if has_columns else None
            value_col = header.index("Value") + 1 if has_columns else None
            continue
        if scenario_col is None:
            continue
        requirement = _cell_text(ws.cell(row=row, column=scenario_col).value)
        if requirement in DM_CLAIM_REQUIREMENTS.values() and requirement not in answers:
            answers[requirement] = ws.cell(row=row, column=value_col).value
            cells[requirement] = f"{openpyxl.utils.get_column_letter(value_col)}{row}"
    return answers, cells


def check_dm_claims(claims, answers, cells=None) -> list:
    """The OEM claims against the lab's answers on the four "inform of non
    functional system" General requirements, as common.ConsistencyFinding:
    dm_claim_mismatch (a Fail) when a Functional element is answered PASS or
    FAIL, or a Non functional one N/A; dm_claim_not_checkable (Monitoring)
    when the claim cannot be read.

    *claims*: element -> claim text (read_dm_claims), or None when there is
    no prediction. *answers*: requirement -> the lab's Value; a requirement
    that is absent, blank or not PASS/FAIL/N/A is not checked yet. *cells*:
    optional requirement -> cell coordinate, for the finding's ``cell``.
    Takes plain values, so it can run whenever either side changes: on a lab
    sheet upload and on a prediction resubmission."""
    cells = cells or {}
    findings = []
    for element, requirement in DM_CLAIM_REQUIREMENTS.items():
        value = answers.get(requirement)
        if common.is_not_applicable(value):
            answer = "N/A"
        elif _cell_text(value).upper() in ("PASS", "FAIL"):
            answer = _cell_text(value).upper()
        else:
            continue

        location = f"{DM_VERIFICATION_SHEET} — {requirement}"
        claim = _cell_text(claims.get(element)) if claims is not None else ""
        if not claim:
            reason = (
                f"{DM_PREDICTION_SHEET} is missing"
                if claims is None
                else f"the {DM_PREDICTION_SHEET} claim for '{element}' is blank"
            )
            check = common.CHECK_DM_CLAIM_NOT_CHECKABLE
            message = (
                f"{location}: cannot be checked against the OEM claim, "
                f"because {reason}."
            )
        else:
            functional = claim.lower() == "functional"
            if functional == (answer == "N/A"):
                continue
            expected = "N/A" if functional else "PASS or FAIL"
            check = common.CHECK_DM_CLAIM_MISMATCH
            message = (
                f"{location}: the OEM claims '{element}' {claim} in "
                f"{DM_PREDICTION_SHEET}, so this requirement must be "
                f"{expected}, but {answer} was entered."
            )
        findings.append(
            common.ConsistencyFinding(
                sheet=DM_VERIFICATION_SHEET,
                column="Value",
                cell=cells.get(requirement, ""),
                row_identity={"Scenario": requirement},
                check=check,
                message=message,
            )
        )
    return findings


def _find_dm_claim_mismatches(wb, stage_element, stage_subelement) -> list:
    """check_dm_claims on a workbook that carries the lab's "DE - DM verif."
    (the preprocessed file, or a lab sheet with the prediction added). Silent
    without it."""
    if not common.stage_elements_in_scope(
        [("Driver Engagement", "Driver monitoring")], stage_element, stage_subelement
    ):
        return []
    if DM_VERIFICATION_SHEET not in wb.sheetnames:
        return []
    claims = (
        read_dm_claims(wb[DM_PREDICTION_SHEET])
        if DM_PREDICTION_SHEET in wb.sheetnames
        else None
    )
    answers, cells = read_dm_claim_answers(wb[DM_VERIFICATION_SHEET])
    return check_dm_claims(claims, answers, cells)


def find_prediction_inconsistencies(
    wb, stage_element: str = None, stage_subelement: str = None
) -> list:
    """Every prediction-rule violation in *wb* for the safe_driving domain, as
    a list of common.ConsistencyFinding. Each rule applies its own (Stage
    element, Stage subelement) scope guard, so adding one never narrows
    another; scope validity is the caller's concern
    (integrity.find_consistency_findings validates it once).
    """
    return _find_stale_acc_cut_out_rows(
        wb, stage_element, stage_subelement
    ) + _find_dm_claim_mismatches(wb, stage_element, stage_subelement)
