"""Fail-closed gate for automated review-workspace browser checks.

The human-review host serves local HTML. It does not launch a browser.
Any automated check that does launch one has to pass this gate first.

A missing context, a visible browser, the operator's existing profile, an
attach to a running browser, Computer Use, or global input is unsafe.
"""

from __future__ import annotations

from dataclasses import dataclass

from transcription_review_agent.codex_desktop.execution_boundary import (
    DesktopContainmentBlocked,
)

_OPERATOR_PROFILE_MARKERS = (
    "google\\chrome\\user data",
    "google\\chrome\\default",
    "microsoft\\edge\\user data",
    "appdata\\local\\google\\chrome",
    "appdata\\local\\microsoft\\edge",
)


@dataclass(frozen=True, slots=True)
class BrowserQaContext:
    """Declared execution context. Defaults are unsafe on purpose."""

    headless: bool = False
    isolated_user_data_dir: str = ""
    attach_to_existing_browser: bool = False
    uses_computer_use: bool = False
    uses_global_input: bool = False


def require_isolated_browser_qa(
    context: BrowserQaContext | None = None,
) -> None:
    """Allow only a headless browser with its own user-data directory."""

    spec = BrowserQaContext() if context is None else context
    problems: list[str] = []
    if spec.uses_computer_use:
        problems.append("computer_use")
    if spec.uses_global_input:
        problems.append("global_input")
    if spec.attach_to_existing_browser:
        problems.append("existing_browser")
    if not spec.headless:
        problems.append("not_headless")
    directory = spec.isolated_user_data_dir.strip()
    folded = directory.replace("/", "\\").casefold()
    if not directory or any(marker in folded for marker in _OPERATOR_PROFILE_MARKERS):
        problems.append("profile_not_isolated")
    if problems:
        raise DesktopContainmentBlocked(
            "unavailable", "browser_qa:" + ",".join(problems)
        )
