"""Install a pinned PyPI pip wheel in the project venv when ensurepip is absent."""

import hashlib
import os
from pathlib import Path
import runpy
import sys
import tempfile
import urllib.request

WHEEL = "pip-25.3-py3-none-any.whl"
URL = (
    "https://files.pythonhosted.org/packages/44/3c/"
    "d717024885424591d5376220b5e836c2d5293ce2011523c9de23ff7bf068/" + WHEEL
)
SHA256 = "9655943313a94722b7774661c21049070f6bbb0a1516bf02f7c8d5d9201514cd"


def main():
    root = Path(__file__).resolve().parents[1]
    venv = root / ".venv"
    if (
        Path.cwd() != root
        or os.environ.get("SERVICE_ROOT") != str(root)
        or Path(sys.prefix).resolve() != venv
        or sys.prefix == sys.base_prefix
        or (root / ".tmp").resolve() != root / ".tmp"
        or (venv / "lib/python3.10/site-packages").resolve() != venv / "lib/python3.10/site-packages"
    ):
        raise SystemExit("Run bash scripts/setup.sh in this checkout")

    # Debian and Ubuntu may ship venv without ensurepip. The wheel can run its
    # own installer from the zip, including normal .venv/bin/pip entry points.
    with tempfile.TemporaryDirectory(dir=root / ".tmp") as scratch:
        wheel = Path(scratch) / WHEEL
        with urllib.request.urlopen(URL, timeout=60) as response:
            data = response.read()
        if hashlib.sha256(data).hexdigest() != SHA256:
            raise SystemExit("Unexpected pip wheel checksum")
        wheel.write_bytes(data)
        sys.path.insert(0, str(wheel))
        sys.argv = ["pip", "install", "--no-index", "--no-deps", str(wheel)]
        runpy.run_module("pip", run_name="__main__")


if __name__ == "__main__":
    main()
