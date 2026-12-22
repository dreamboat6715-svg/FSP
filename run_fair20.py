"""Self-contained launcher for the audited 20-seed comparison. See README.md."""
from __future__ import annotations

import argparse
from datetime import datetime
import os
from pathlib import Path
import subprocess
import sys
import venv

ROOT = Path(__file__).resolve().parent
EXPERIMENT = ROOT / "FSP-fair20"
ENV = EXPERIMENT / ".venv"
PY = ENV / ("Scripts/python.exe" if os.name == "nt" else "bin/python")


def run(*cmd, cwd=EXPERIMENT):
    print(">", *cmd, flush=True)
    subprocess.run([str(PY), "-B", "-u", "-X", "utf8", *map(str, cmd)], check=True, cwd=cwd)


def setup():
    if not PY.is_file():
        print("Creating", ENV, flush=True)
        venv.EnvBuilder(with_pip=True).create(ENV)
    requirements = EXPERIMENT / "requirements20.txt"
    check = """from importlib.metadata import version
from pathlib import Path
for line in Path('requirements20.txt').read_text(encoding='utf-8').splitlines():
    package, pinned = line.split('==')
    if version(package) != pinned: raise SystemExit(1)
"""
    if subprocess.run([str(PY), "-c", check], cwd=EXPERIMENT, stderr=subprocess.DEVNULL).returncode:
        run("-m", "pip", "install", "--disable-pip-version-check", "--no-cache-dir", "--only-binary=:all:",
            "--timeout", "60", "--retries", "3", "-r", requirements)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("verify", "tables", "sample", "tests", "full"),
                        nargs="?", default="verify")
    parser.add_argument("--workers", type=int, default=8, help="Concurrent full-run workers.")
    parser.add_argument("--out", type=Path, help="New full-run directory, outside FSP-fair20.")
    args = parser.parse_args()
    if args.workers < 1 or (args.out is not None and args.mode != "full"):
        parser.error("--workers must be positive and --out is only for full")
    for name in ("PYTHONPATH", "PYTHONHOME"):
        os.environ.pop(name, None)
    os.environ.update(PYTHONUTF8="1", PYTHONNOUSERSITE="1", OMP_NUM_THREADS="1",
                      MKL_NUM_THREADS="1", NUMBA_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
    setup()
    if args.mode == "full":
        dest = (args.out or ROOT / "fair20_runs" / datetime.now().strftime("%Y%m%d-%H%M%S")).resolve()
        print("Fresh 20-seed run:", dest, flush=True)
        run("reproduce_fair.py", "--fresh", dest, "--workers", args.workers)
    elif args.mode == "sample":
        run(ROOT / "sample_fair20.py")
    else:
        run("reproduce_fair.py", "--" + args.mode)


if __name__ == "__main__":
    main()
