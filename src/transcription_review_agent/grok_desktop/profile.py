"""Checks that a launch can only use the isolated Grok profile."""

from __future__ import annotations

import os
import re
from pathlib import Path

from transcription_review_agent.windows_powershell import (
    powershell_file_path as powershell_file_path,
)

ISOLATED_MARKER = "grok-bot-isolated-pilot"
_PERMISSION = re.compile(r'"localToolPermission"\s*:\s*"(always|ask|never)"')


class ProfileError(Exception):
    """The isolated profile is missing, or a path belongs to the normal install."""


def read_permission(text: str) -> str:
    found = _PERMISSION.findall(text)
    if len(found) != 1:
        return "unreadable"
    return found[0]


def assert_isolated_profile(
    profile_dir: Path,
    *,
    marker_text: str,
    pilot_settings: str,
    live_settings: str,
) -> None:
    """Refuse the normal profile, a bad marker, or a permission other than never."""

    normalized = str(profile_dir).replace("/", "\\").lower()
    if "\\appdata\\roaming\\grok bot" in normalized or "\\.grokbot" in normalized:
        raise ProfileError("refusing the normal Grok profile")
    if "grok bot isolated pilot" not in normalized:
        raise ProfileError("profile is not the isolated pilot")
    if marker_text.strip() != ISOLATED_MARKER:
        raise ProfileError("isolated marker mismatch")
    if read_permission(pilot_settings) != "never":
        raise ProfileError("isolated local execution is not never")
    if read_permission(live_settings) != "ask":
        raise ProfileError("normal local execution permission changed")


def local_read_path(path: Path) -> Path:
    """Map a Windows path so a WSL caller can read the same profile files.

    ``windows_host_path`` is the opposite direction and is what the host receives.
    """

    raw = str(path)
    if os.name == "nt":
        return path
    match = re.fullmatch(r"([A-Za-z]):[\\/](.*)", raw)
    if match is None:
        return path
    tail = match.group(2).replace("\\", "/")
    return Path("/mnt") / match.group(1).lower() / tail


def load_profile_text(path: Path) -> str:
    return local_read_path(path).read_text(encoding="utf-8")


_DRIVE = re.compile(r"^[A-Za-z]:[\\/]")
_MNT = re.compile(r"/mnt/([A-Za-z])(?:/(.*))?\Z")
_FORBIDDEN = re.compile(r'[<>:"|?*]')


def windows_host_path(path: Path) -> str:
    """Return a path Windows PowerShell can open.

    ``/mnt/<drive>/...`` becomes ``<drive>:\\...``. Drive paths and UNC paths
    stay on their Windows form, with slashes normalized. A Linux path, a
    relative path, or a path that climbs with ``..`` is refused. This does
    not call ``wslpath``; the script file uses ``powershell_file_path``.
    """

    raw = str(path)
    if raw == "" or any(mark in raw for mark in "\x00\n\r"):
        raise OSError(f"unusable Windows path for {path.name or 'host path'}")
    try:
        mounted = _MNT.fullmatch(raw)
        if mounted:
            return _join_drive(
                mounted.group(1).upper(), (mounted.group(2) or "").split("/")
            )
        if raw.startswith("\\\\") or raw.startswith("//"):
            return _unc_path(raw)
        if _DRIVE.match(raw):
            return _join_drive(raw[0], raw[2:].replace("/", "\\").split("\\"))
    except OSError as exc:
        raise OSError(f"unusable Windows path for {path.name or 'host path'}") from exc
    raise OSError(f"unusable Windows path for {path.name or 'host path'}")


def _join_drive(letter: str, parts: list[str]) -> str:
    while parts and parts[0] == "":
        parts = parts[1:]
    _check_parts(parts)
    tail = "\\".join(part for part in parts if part)
    if not tail:
        return f"{letter}:\\"
    return f"{letter}:\\{tail}"


def _unc_path(raw: str) -> str:
    text = raw.replace("/", "\\")
    parts = text[2:].split("\\")
    if len(parts) < 2 or not parts[0] or not parts[1]:
        raise OSError("unusable Windows path")
    _check_parts(parts)
    return "\\\\" + "\\".join(part for part in parts if part)


def _check_parts(parts: list[str]) -> None:
    body = parts[:-1] if parts and parts[-1] == "" else parts
    if any(part in {"", ".", ".."} for part in body):
        raise OSError("unusable Windows path")
    if any(_FORBIDDEN.search(part) for part in body):
        raise OSError("unusable Windows path")
