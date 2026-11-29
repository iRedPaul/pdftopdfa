# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""End-to-end PDF/A and PDF/UA validation for representative local documents."""

from pathlib import Path

import pytest

from pdftopdfa.converter import PDFUAStatus, convert_to_pdfa
from pdftopdfa.verapdf import is_verapdf_available

_TEST_DOCS = Path(__file__).resolve().parents[1] / "test_docs"

# PDF/UA-1 rule 7.3-1 requires Alt or ActualText on Figure tags. pdftopdfa
# never invents these texts, so figures without a trustworthy alternative
# fail machine validation and are reported for author review instead.
_FIGURE_ALTERNATIVE_RULE = ("ISO 14289-1:2014", "7.3", "1")


@pytest.mark.skipif(not is_verapdf_available(), reason="veraPDF is not installed")
@pytest.mark.parametrize(
    "filename",
    [
        "180 - R3 - Rechnung.pdf",
        "010 - LS1 - Lieferschein.pdf",
        "120-150 - ALS1-4 - Ausgangslieferscheine.pdf",
    ],
)
def test_representative_document_fails_pdfua_only_on_missing_figure_alt(
    filename: str,
    tmp_path: Path,
) -> None:
    """PDF/A passes; only figures without alternatives keep PDF/UA from passing."""
    source = _TEST_DOCS / filename
    if not source.is_file():
        pytest.skip(f"Real-document regression fixture is missing: {source}")

    result = convert_to_pdfa(
        source,
        tmp_path / "output.pdf",
        level="2a",
        pdfua=True,
    )

    assert result.success is True, result.warnings
    validations = {
        validation.profile: validation for validation in result.validation_results
    }
    assert set(validations) == {"2a", "ua1"}
    assert validations["2a"].compliant is True
    pdfua_result = validations["ua1"].result
    assert pdfua_result is not None, validations["ua1"].error
    assert pdfua_result.compliant is False
    assert {
        (finding.specification, finding.clause, finding.test_number)
        for finding in pdfua_result.rule_findings
    } == {_FIGURE_ALTERNATIVE_RULE}
    assert "missing_alternative_text" in {
        finding.code for finding in result.review_findings
    }
    assert result.validation_failed is True
    assert result.pdfua_status is PDFUAStatus.VALIDATION_FAILED
    assert result.target_produced is False
