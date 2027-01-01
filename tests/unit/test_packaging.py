import tomllib
from pathlib import Path

from packaging.requirements import Requirement
from packaging.version import Version


def test_numpy_dependency_excludes_incompatible_2_6():
    pyproject_path = Path(__file__).parents[2] / "pyproject.toml"
    with pyproject_path.open("rb") as file:
        dependencies = tomllib.load(file)["project"]["dependencies"]

    numpy_requirements = [
        Requirement(dependency)
        for dependency in dependencies
        if Requirement(dependency).name == "numpy"
    ]

    assert len(numpy_requirements) == 1
    specifier = numpy_requirements[0].specifier
    assert any(
        item.operator == "<" and Version(item.version) <= Version("2.6")
        for item in specifier
    )
    assert specifier.contains("2.4.4")
    assert not specifier.contains("2.6.0")
