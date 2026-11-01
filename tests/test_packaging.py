"""Packaging metadata stays consistent (runs only from a source checkout)."""

from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
tomllib = pytest.importorskip("tomllib")  # Python 3.11+

if not (ROOT / "pyproject.toml").exists() or not (ROOT / "requirements.txt").exists():
    pytest.skip("needs a source checkout with pyproject.toml and requirements.txt",
                allow_module_level=True)

PROJECT = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]


def _requirements(lines):
    return {line.split("#")[0].strip() for line in lines
            if line.split("#")[0].strip()}


def test_requirements_txt_matches_pyproject():
    listed = _requirements((ROOT / "requirements.txt").read_text(encoding="utf-8").splitlines())
    extras = PROJECT["optional-dependencies"]
    expected = set(PROJECT["dependencies"]) | set(extras["graph"]) | set(extras["viz"]) | set(extras["test"])
    assert listed == expected


def test_license_is_declared_and_shipped():
    assert PROJECT["license"] == "PolyForm-Noncommercial-1.0.0"
    assert PROJECT["license-files"] == ["LICENSE.md"]
    text = (ROOT / "LICENSE.md").read_text(encoding="utf-8")
    assert text.startswith("Required Notice: Copyright")
    assert "# PolyForm Noncommercial License 1.0.0" in text
    # PEP 639: a license expression must not be combined with license classifiers.
    assert not any(c.startswith("License ::") for c in PROJECT["classifiers"])


def test_version_is_single_sourced_from_the_package():
    import abc_framework

    assert "version" in PROJECT["dynamic"]
    assert "version" not in PROJECT
    text = (ROOT / "abc_framework" / "__init__.py").read_text(encoding="utf-8")
    assert f'__version__ = "{abc_framework.__version__}"' in text


def test_declared_python_versions_match_the_ci_matrix():
    path = ROOT / ".github" / "workflows" / "tests.yml"
    if not path.exists():
        pytest.skip("the CI workflow is not part of the source archive")
    workflow = path.read_text(encoding="utf-8")
    classifiers = [c.rsplit(" :: ", 1)[1] for c in PROJECT["classifiers"]
                   if c.startswith("Programming Language :: Python :: 3.")]
    matrix = workflow.split("python-version: [", 1)[1].split("]", 1)[0]
    assert [v.strip().strip('"') for v in matrix.split(",")] == classifiers
    assert PROJECT["requires-python"] == f">={classifiers[0]}"
