from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

_CANCELLED = "__CRAFT_AGENT_PICKER_CANCELLED__"


def choose_directory(initial_directory: str | Path) -> Path | None:
    initial = Path(initial_directory).expanduser().resolve()
    if sys.platform == "darwin":
        selected = _choose_macos_directory(initial)
    elif sys.platform == "win32":
        selected = _choose_windows_directory(initial)
    else:
        selected = _choose_linux_directory(initial)
    if selected is None:
        return None
    path = Path(selected).expanduser().resolve()
    if not path.is_dir():
        raise RuntimeError(f"System folder picker returned an invalid directory: {path}")
    return path


def _choose_macos_directory(initial: Path) -> str | None:
    executable = shutil.which("osascript")
    if executable is None:
        raise RuntimeError("macOS folder picker requires osascript")
    script = f"""
on run argv
    try
        set selectedFolder to choose folder with prompt "选择 CraftAgent 工作区" ¬
            default location POSIX file (item 1 of argv)
        return POSIX path of selectedFolder
    on error number -128
        return "{_CANCELLED}"
    end try
end run
"""
    return _run_picker([executable, "-e", script, str(initial)])


def _choose_windows_directory(initial: Path) -> str | None:
    executable = shutil.which("powershell") or shutil.which("pwsh")
    if executable is None:
        raise RuntimeError("Windows folder picker requires PowerShell")
    escaped_initial = str(initial).replace("'", "''")
    script = (
        "Add-Type -AssemblyName System.Windows.Forms; "
        "$dialog = New-Object System.Windows.Forms.FolderBrowserDialog; "
        "$dialog.Description = '选择 CraftAgent 工作区'; "
        f"$dialog.SelectedPath = '{escaped_initial}'; "
        "if ($dialog.ShowDialog() -eq 'OK') { $dialog.SelectedPath } "
        f"else {{ '{_CANCELLED}' }}"
    )
    return _run_picker([executable, "-NoProfile", "-Command", script])


def _choose_linux_directory(initial: Path) -> str | None:
    if executable := shutil.which("zenity"):
        return _run_picker(
            [
                executable,
                "--file-selection",
                "--directory",
                "--title=选择 CraftAgent 工作区",
                f"--filename={initial}/",
            ],
            cancelled_codes={1},
        )
    if executable := shutil.which("kdialog"):
        return _run_picker(
            [
                executable,
                "--getexistingdirectory",
                str(initial),
                "--title",
                "选择 CraftAgent 工作区",
            ],
            cancelled_codes={1},
        )
    raise RuntimeError("No native folder picker found; install zenity or kdialog")


def _run_picker(command: list[str], *, cancelled_codes: set[int] | None = None) -> str | None:
    completed = subprocess.run(command, capture_output=True, text=True, check=False)
    output = completed.stdout.strip()
    if output == _CANCELLED or completed.returncode in (cancelled_codes or set()):
        return None
    if completed.returncode != 0:
        detail = completed.stderr.strip() or "unknown system error"
        raise RuntimeError(f"Unable to open the system folder picker: {detail}")
    return output or None
