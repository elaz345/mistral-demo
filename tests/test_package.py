"""Smoke test: the package installs and imports."""

import support_assistant


def test_package_has_version() -> None:
    assert support_assistant.__version__ == "0.1.0"
