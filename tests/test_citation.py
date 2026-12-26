"""CITATION.cff feeds GitHub's "Cite this repository" box and Zenodo, so it
must parse and name the version the package reports. The release workflow
(.github/workflows/publish-pypi.yml) bumps both together."""

from pathlib import Path

import yaml

import simulusion

CITATION = Path(__file__).resolve().parents[1] / "CITATION.cff"


def test_citation_names_the_package_version():
    cff = yaml.safe_load(CITATION.read_text(encoding="utf-8"))
    assert cff["cff-version"] == "1.2.0"
    assert cff["version"] == simulusion.__version__
    assert str(cff["date-released"])
    assert cff["preferred-citation"]["title"] == cff["title"]
