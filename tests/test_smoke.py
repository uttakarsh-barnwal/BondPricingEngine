"""Scaffold smoke tests verifying package importability."""

import importlib


def test_package_modules_importable() -> None:
    """Verify all scaffolded bondengine modules can be imported."""
    modules = [
        "bondengine",
        "bondengine.daycount",
        "bondengine.calendar",
        "bondengine.schedule",
        "bondengine.bond",
        "bondengine.termsheet",
        "bondengine.curve",
        "bondengine.pricing",
        "bondengine.solver",
        "bondengine.risk",
        "bondengine.elasticity",
        "bondengine.batch",
        "bondengine.api",
        "bondengine.cli",
    ]
    for name in modules:
        mod = importlib.import_module(name)
        assert mod.__doc__
