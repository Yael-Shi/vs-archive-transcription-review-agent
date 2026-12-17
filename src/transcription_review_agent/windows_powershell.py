"""Windows PowerShell path conversion shared by desktop transports.

This is the path string ``powershell.exe -File`` receives. It is not a
provider adapter and it does not launch a process except ``wslpath`` when
the caller is already under WSL.
"""

from __future__ import annotations

import os
import subprocess
from pathlib import Path


def powershell_file_path(path: Path) -> str:
    """Return a path ``powershell.exe -File`` can open.

    On Windows the path is unchanged. Under WSL, ``wslpath -w`` produces the
    UNC path of a Linux file. A failed conversion is not replaced with the
    original POSIX path, which Windows PowerShell cannot open.
    """

    if os.name == "nt":
        return str(path)
    completed = subprocess.run(
        ["wslpath", "-w", str(path)],
        check=False,
        capture_output=True,
        text=True,
    )
    if completed.returncode != 0:
        raise OSError(f"could not convert {path.name} for Windows PowerShell")
    converted = completed.stdout.strip()
    if not converted or any(mark in converted for mark in "\n\r"):
        raise OSError(f"unusable Windows path for {path.name}")
    return converted
