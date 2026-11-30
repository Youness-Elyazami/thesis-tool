"""Install a desktop shortcut that starts STAT without a terminal.

Run it with the project's own Python: `uv run python scripts/install_desktop_entry.py`.
"""

import os
import plistlib
import shlex
import subprocess
import sys
from collections.abc import Mapping
from pathlib import Path

import thesis_tool

PROJECT_DIR = Path(__file__).resolve().parents[1]
ICON = Path(thesis_tool.__file__).resolve().parent / "static" / "stat-icon.svg"
# Paths arrive in environment variables, so no character in them needs quoting.
# SpecialFolders also finds a Desktop that OneDrive has moved.
# Windows cannot draw an SVG or PNG there: the icon has to be the .ico.
SHORTCUT_SCRIPT = """
$ErrorActionPreference = 'Stop'
[Console]::OutputEncoding = [System.Text.Encoding]::UTF8
$shell = New-Object -ComObject WScript.Shell
foreach ($folder in 'Programs', 'Desktop') {
    $path = Join-Path $shell.SpecialFolders($folder) 'STAT.lnk'
    $link = $shell.CreateShortcut($path)
    $link.TargetPath = $env:STAT_TARGET
    $link.WorkingDirectory = $env:STAT_DIRECTORY
    $link.Description = 'Smart Text Adaptation Tool'
    $link.IconLocation = "$env:STAT_ICON,0"
    $link.Save()
}
Write-Output $path
"""


def _exec_argument(path: Path) -> str:
    """Quote a path for the Exec key of a desktop entry."""
    text = str(path)
    for char in ("\\", '"', "`", "$"):
        text = text.replace(char, "\\" + char)
    # The entry's string syntax consumes one level of backslashes; % starts a field.
    return '"' + text.replace("\\", "\\\\").replace("%", "%%") + '"'


def _write(path: Path, content: str, encoding: str = "utf-8") -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding=encoding)
    return path


def _linux(home: Path, environ: Mapping[str, str], python: Path) -> Path:
    data = Path(environ.get("XDG_DATA_HOME") or home / ".local" / "share")
    return _write(
        data / "applications" / "stat.desktop",
        "[Desktop Entry]\n"
        "Type=Application\n"
        "Name=STAT — Smart Text Adaptation Tool\n"
        "Comment=Smart Text Adaptation Tool\n"
        f"Exec={_exec_argument(python)} -m thesis_tool.launcher\n"
        f"Icon={ICON}\n"
        "Terminal=false\n"
        "Categories=Education;\n",
    )


def _windows(home: Path, environ: Mapping[str, str], python: Path) -> Path:
    target = python.with_name("stat-gui.exe")  # starts without a console window
    try:
        result = subprocess.run(
            ["powershell", "-NoProfile", "-NonInteractive", "-Command", SHORTCUT_SCRIPT],
            env={
                **environ,
                "STAT_TARGET": str(target),
                "STAT_DIRECTORY": str(PROJECT_DIR),
                "STAT_ICON": str(ICON.with_name("stat.ico")),
            },
            capture_output=True,
            encoding="utf-8",
            check=True,
            timeout=60,
        )
        return Path(result.stdout.strip())
    except (OSError, subprocess.SubprocessError) as error:
        print(f"No .lnk shortcut ({error}); writing STAT.vbs.", file=sys.stderr)
    desktop = home / "Desktop"
    # Window style 1 is the normal one; stat-gui opens no console of its own.
    return _write(
        (desktop if desktop.is_dir() else PROJECT_DIR) / "STAT.vbs",
        'Set shell = CreateObject("WScript.Shell")\n'
        f'shell.CurrentDirectory = "{PROJECT_DIR}"\n'
        f'shell.Run """{target}""", 1, False\n',
        "utf-16",  # Windows Script Host cannot read UTF-8 paths
    )


def _macos(home: Path, python: Path) -> Path:
    bundle = home / "Applications" / "STAT.app"
    contents = bundle / "Contents"
    script = _write(
        contents / "MacOS" / "STAT",
        "#!/bin/sh\n"
        f"cd {shlex.quote(str(PROJECT_DIR))} || exit 1\n"
        f"exec {shlex.quote(str(python))} -m thesis_tool.launcher\n",
    )
    script.chmod(0o755)
    info = {
        "CFBundleName": "STAT",
        "CFBundleDisplayName": "Smart Text Adaptation Tool",
        "CFBundleIdentifier": "org.stat.desktop",
        "CFBundleExecutable": "STAT",
        "CFBundlePackageType": "APPL",
    }
    (contents / "Info.plist").write_bytes(plistlib.dumps(info))
    return bundle


def install(
    platform: str, home: Path, environ: Mapping[str, str], python: Path
) -> Path:
    """Create or replace the shortcut for this platform and return its path."""
    if platform.startswith("linux"):
        return _linux(home, environ, python)
    if platform == "win32":
        return _windows(home, environ, python)
    if platform == "darwin":
        return _macos(home, python)
    raise SystemExit(
        "Desktop shortcuts are supported on Linux, Windows and macOS; "
        "start STAT with `uv run stat-app`."
    )


if __name__ == "__main__":
    # sys.executable is not resolved: the symlink is what selects the virtualenv.
    print(install(sys.platform, Path.home(), os.environ, Path(sys.executable)))
