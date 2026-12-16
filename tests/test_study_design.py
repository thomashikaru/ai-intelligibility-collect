"""docs/study_design.md is exactly what the packaged files produce."""
from pathlib import Path

from ai_intelligibility_collect.study_design import render

DOC = Path(__file__).resolve().parents[1] / "docs" / "study_design.md"


def test_the_committed_study_design_is_current():
    assert DOC.read_text() == render(), (
        "regenerate: python -m ai_intelligibility_collect.study_design > docs/study_design.md")
