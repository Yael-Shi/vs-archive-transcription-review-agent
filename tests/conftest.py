"""Synthetic desktop containment for protocol tests.

Production ``containment_available`` stays false. Protocol tests replace only
``dispatch_containment_probe`` so they can exercise a scripted transport.
That replacement does not establish Windows input isolation.

Tests marked ``closed_desktop_containment`` keep the production probe.
"""

from __future__ import annotations

import pytest


def pytest_configure(config: pytest.Config) -> None:
    config.addinivalue_line(
        "markers",
        "closed_desktop_containment: keep the production desktop containment probe",
    )


@pytest.fixture(autouse=True)
def _synthetic_desktop_containment(
    monkeypatch: pytest.MonkeyPatch, request: pytest.FixtureRequest
) -> None:
    if request.node.get_closest_marker("closed_desktop_containment"):
        return
    monkeypatch.setattr(
        "transcription_review_agent.codex_desktop.execution_boundary"
        ".dispatch_containment_probe",
        lambda: True,
    )
