"""Reject unexpected data files, local paths and links in release archives."""

import sys
import tarfile
import zipfile
from pathlib import Path


def inspect(items):
    names = set()
    for filename, data in items:
        p = Path(filename)
        names.add(p.name)
        if p.is_absolute() or any(
            t in p.parts for t in ("private", "runs", "data", ".venv", ".git", "..")
        ):
            raise ValueError(filename)
        if not (
            p.suffix.lower() in {".py", ".md", ".toml", ".cfg", ".txt"}
            or p.name
            in {
                "MANIFEST.in",
                "PKG-INFO",
                "METADATA",
                "LICENSE",
                "WHEEL",
                "RECORD",
                "editor.html",
                "report.html",
            }
        ):
            raise ValueError(filename)
        text = data.decode("utf8")
        if (
            str(Path.home()) + "/" in text
            or str(Path.cwd()) + "/" in text
            or any(len(line) > 10000 and "data:image/" in line for line in text.splitlines())
        ):
            raise ValueError(f"local path or embedded image in {filename}")
    if not {"editor.html", "report.html", "cli.py"}.issubset(names):
        raise ValueError("missing required files")


def check(path):
    if zipfile.is_zipfile(path):
        with zipfile.ZipFile(path) as z:
            inspect((name, z.read(name)) for name in z.namelist() if not name.endswith("/"))
    else:
        with tarfile.open(path) as t:
            if any(not (m.isfile() or m.isdir()) for m in t):
                raise ValueError("unexpected archive member")
            inspect((m.name, t.extractfile(m).read()) for m in t if m.isfile())
    print("OK", path)


if __name__ == "__main__":
    if not sys.argv[1:]:
        raise SystemExit("Usage: python scripts/check_dist.py dist/*")
    for name in sys.argv[1:]:
        check(name)
