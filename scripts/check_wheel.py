"""Verify the distribution contents and run the public tests on the installed wheel."""

import argparse
import subprocess
import sys
from email.parser import BytesParser
from pathlib import Path
from zipfile import ZipFile


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("wheel_directory", type=Path)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    wheels = list(args.wheel_directory.glob("tensorflow_rs-*.whl"))
    if len(wheels) != 1:
        raise SystemExit(f"Expected exactly one wheel, found {wheels}")
    with ZipFile(wheels[0]) as wheel:
        names = wheel.namelist()
        required = {
            "tensorflow_rs/__init__.py",
            "tensorflow_rs/_tensorflow_rs.pyi",
            "tensorflow_rs/py.typed",
        }
        missing = required.difference(names)
        junk = [p for p in names if "__pycache__" in p or p.endswith((".pyc", ".pdb"))]
        licenses = [p for p in names if ".dist-info/" in p and p.endswith("/LICENSE")]
        if missing or junk or not licenses:
            raise SystemExit(
                f"Bad wheel contents: missing={missing}, junk={junk}, licenses={licenses}"
            )
        if (
            wheel.read(licenses[0]).decode().splitlines()
            != (root / "LICENSE").read_text(encoding="utf-8").splitlines()
        ):
            raise SystemExit("Wheel license differs from the repository license")
        metadata = BytesParser().parsebytes(
            wheel.read(next(n for n in names if n.endswith("/METADATA")))
        )
        if metadata["Name"] != "tensorflow-rs" or not metadata["Version"]:
            raise SystemExit("Unexpected distribution name or missing version")
        if metadata["License-Expression"] != "Apache-2.0":
            raise SystemExit("Expected an Apache-2.0 license expression")
        if not metadata["Project-URL"] or not metadata.get_payload():
            raise SystemExit("Missing project links or package description")
    if sys.prefix == sys.base_prefix:
        raise SystemExit("Use a virtual environment for wheel installation")
    python = [sys.executable, "-I"]
    subprocess.run(
        [
            *python,
            "-m",
            "pip",
            "install",
            "--no-index",
            "--no-deps",
            "--force-reinstall",
            str(wheels[0]),
        ],
        check=True,
    )
    subprocess.run(
        [
            *python,
            "-c",
            """
import sys
from importlib.metadata import version
from pathlib import Path

import tensorflow_rs as tf

assert version("tensorflow-rs") == sys.argv[1]
assert Path(tf.__file__).resolve().is_relative_to(Path(sys.prefix).resolve())
print("Testing", tf.__file__)
""",
            metadata["Version"],
        ],
        check=True,
    )
    for test in ("test_tensorflow_rs.py", "test_contracts.py"):
        subprocess.run(
            [*python, str(root / "crates" / "tf-python" / "tests" / test)], check=True
        )


if __name__ == "__main__":
    main()
