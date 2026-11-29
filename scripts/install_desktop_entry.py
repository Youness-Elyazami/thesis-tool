"""Install a desktop shortcut that starts STAT without a terminal.

Run it with the project's own Python: `uv run python scripts/install_desktop_entry.py`.
"""

import os
import sys
from collections.abc import Mapping
from pathlib import Path

import thesis_tool

PROJECT_DIR = Path(__file__).resolve().parents[1]
ICON = Path(thesis_tool.__file__).resolve().parent / "static" / "stat-icon.svg"


def _exec_argument(path: Path) -> str:
    """Quote a path for the Exec key of a desktop entry."""
    text = str(path)
    for char in ("\\", '"', "`", "$"):
        text = text.replace(char, "\\" + char)
    # The entry's string syntax consumes one level of backslashes; % starts a field.
    return '"' + text.replace("\\", "\\\\").replace("%", "%%") + '"'


def install(
    platform: str, home: Path, environ: Mapping[str, str], python: Path
) -> Path:
    """Write the shortcut for this platform and return its path."""
    if platform.startswith("linux"):
        data = Path(environ.get("XDG_DATA_HOME") or home / ".local" / "share")
        path = data / "applications" / "stat.desktop"
        content = (
            "[Desktop Entry]\n"
            "Type=Application\n"
            "Name=STAT\n"
            "Comment=Smart Test Adaptation Tool\n"
            f"Exec={_exec_argument(python)} -m thesis_tool.launcher\n"
            f"Icon={ICON}\n"
            "Terminal=false\n"
            "Categories=Education;\n"
        )
        encoding = "utf-8"
    elif platform == "win32":
        desktop = home / "Desktop"
        path = (desktop if desktop.is_dir() else PROJECT_DIR) / "STAT.vbs"
        pythonw = python.with_name("pythonw.exe")
        # Window style 1: a hidden style would also hide STAT's own window.
        content = (
            'Set shell = CreateObject("WScript.Shell")\n'
            f'shell.CurrentDirectory = "{PROJECT_DIR}"\n'
            f'shell.Run """{pythonw}"" -m thesis_tool.launcher", 1, False\n'
        )
        encoding = "utf-16"  # Windows Script Host cannot read UTF-8 paths
    else:
        raise SystemExit(
            "Desktop shortcuts are supported on Linux and Windows; "
            "start STAT with `uv run stat-app`."
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding=encoding)
    return path


if __name__ == "__main__":
    # sys.executable is not resolved: the symlink is what selects the virtualenv.
    print(install(sys.platform, Path.home(), os.environ, Path(sys.executable)))
