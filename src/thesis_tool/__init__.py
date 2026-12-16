"""STAT — Smart Text Adaptation Tool."""

import os
import stat
from pathlib import Path

import nltk

# WordNet and the first-name list ship with STAT, so every computer measures alike.
NLTK_DATA = Path(__file__).resolve().parent / "data" / "nltk_data"

SHARED_WRITE = stat.S_IWGRP | stat.S_IWOTH


def _make_private(folder: Path) -> None:
    """Clear the group/world write bits that NLTK refuses on POSIX (umask 002 sets them)."""
    for path in (folder, *folder.rglob("*")):
        try:
            info = path.stat()
            if info.st_mode & SHARED_WRITE and info.st_uid == os.geteuid():
                path.chmod(stat.S_IMODE(info.st_mode) & ~SHARED_WRITE)
        except OSError:  # a read-only install is left as it is
            return


def use_bundled_nltk_data() -> None:
    """Search STAT's bundled NLTK corpora before ~/nltk_data or any other folder."""
    folder = str(NLTK_DATA)
    if nltk.data.path[:1] != [folder]:
        if folder in nltk.data.path:
            nltk.data.path.remove(folder)
        nltk.data.path.insert(0, folder)


if os.name == "posix":
    _make_private(NLTK_DATA)
use_bundled_nltk_data()


def main() -> None:
    print("Hello from thesis-tool!")
