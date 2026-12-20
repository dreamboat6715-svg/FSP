"""Portable entry point. Every run uses an independent working copy of its inputs."""
import argparse
import csv
import hashlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parent
BASE = ROOT / "cert_full_1218"
REF = BASE / "robust_revision"
ENV = ROOT / ".venv"
PYTHON = ENV / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
REQ = ROOT / "requirements.txt"
MODES = ("archive", "check", "full", "original", "legacy")
TABLE_FILES = ("raw.csv", "common.csv", "rounds.csv", "reference.csv", "worst.csv")


def launch(cmd, cwd):
    print(">>", *map(str, cmd), flush=True)
    subprocess.run(cmd, cwd=cwd, check=True)


def run_py(folder, script, *args):
    launch([sys.executable, "-B", "-X", "utf8", script, *args], folder)


def missing():
    for line in REQ.read_text(encoding="utf-8").splitlines():
        if not line.strip() or line.startswith("#"):
            continue
        package, wanted = line.split("==")
        try:
            if importlib.metadata.version(package) != wanted:
                yield line
        except importlib.metadata.PackageNotFoundError:
            yield line


def prepare_env(mode):
    if sys.version_info[:2] != (3, 12) or sys.maxsize < 2**32:
        raise SystemExit("For automatic setup use 64-bit Python 3.12 (py -3.12 on Windows).")
    if not PYTHON.is_file():
        launch([sys.executable, "-m", "venv", str(ENV)], ROOT)
    test = [str(PYTHON), "-B", "-X", "utf8", str(ROOT / "reproduce.py"), "--probe"]
    if subprocess.run(test, cwd=ROOT).returncode:
        launch([str(PYTHON), "-m", "pip", "install", "--disable-pip-version-check",
                "--only-binary=:all:", "--no-cache-dir", "--timeout", "60", "--retries", "3",
                "-r", str(REQ)], ROOT)
        launch(test, ROOT)
    launch([str(PYTHON), "-B", "-X", "utf8", str(ROOT / "reproduce.py"), mode], ROOT)


def digest(file):
    return hashlib.sha256(file.read_bytes()).hexdigest()


def load(file):
    return json.loads(file.read_text(encoding="utf-8-sig"))


def validate_inputs():
    expected = {}
    for doc, key in [(REF/"results/protocol.json", "source"),
                     (REF/"tier_a/verified.json", "input_hashes"),
                     (REF/"archive/verification.json", "source_sha256")]:
        expected.update(load(doc)[key])
    for path, sha in expected.items():
        if digest(BASE/path) != sha:
            raise ValueError(f"Changed input {path}. Restore the recorded bytes, including line endings.")
    print(f"Checked {len(expected)} reference inputs and source files.", flush=True)
    return expected


def copy_one(dest, rel):
    src = BASE / rel
    dst = dest / rel
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(src, dst)


def working_copy(mode, inputs):
    work = ROOT / "runs"
    work.mkdir(exist_ok=True)
    dest = Path(tempfile.mkdtemp(prefix=mode+"-", dir=work)) / BASE.name
    print("Workspace:", dest, flush=True)
    if mode in ("original", "legacy"):
        def ignore(path, names):
            ignored = {"build", "__pycache__", "robust_revision"}
            if mode == "original" and Path(path) == BASE:
                ignored.update(["results", "figures", "single_fsp", "defense_revision"])
            return ignored
        shutil.copytree(BASE, dest, ignore=ignore)
        return dest
    for name in inputs:
        copy_one(dest, name)
    for name in ("src/tierA_sim.cpp", "src/test_invariants.cpp"):
        copy_one(dest, name)
    # Do not copy any derived result tables or figures. Full mode receives no Tier B outputs.
    for folder in [REF, REF/"tier_a", REF/"archive"]:
        for file in folder.iterdir():
            if file.suffix in {".py", ".hpp", ".cpp", ".md"}:
                copy_one(dest, file.relative_to(BASE))
    if mode != "full":
        shutil.copytree(REF/"results", dest/REF.name/"results")
    if mode == "archive":
        copy_one(dest, "robust_revision/observer_check.json")
    return dest


def compare_csv(actual, expected, *, seed=None):
    with actual.open(encoding="utf-8-sig", newline="") as a, expected.open(encoding="utf-8-sig", newline="") as b:
        left, right = csv.DictReader(a), csv.DictReader(b)
        if left.fieldnames != right.fieldnames:
            raise ValueError(f"Columns differ in {actual}")
        a_rows = list(left)
        b_rows = [r for r in right if seed is None or r["seed"] == str(seed)]
    if not b_rows or len(a_rows) != len(b_rows):
        raise ValueError(f"Different record counts in {actual}: {len(a_rows)} vs {len(b_rows)}")
    for idx, (x, y) in enumerate(zip(a_rows, b_rows), start=2):
        for k, val in x.items():
            if val == y[k]:
                continue
            try:
                equivalent = math.isclose(float(val), float(y[k]), abs_tol=1e-8, rel_tol=1e-12)
            except (ValueError, TypeError):
                equivalent = False
            if not equivalent:
                raise ValueError(f"Reference mismatch in {actual}, row {idx}, {k}: {val} vs {y[k]}")
    return len(a_rows)


def native_tests(dest):
    rr = dest / REF.name
    folder = dest / "build"
    folder.mkdir()
    launch(["g++", "-std=c++17", "-O3", "-pipe", "-ffp-contract=off", "-c",
            "src/test_invariants.cpp", "-o", "build/test.o"], dest)
    launch(["g++", "-pipe", "build/test.o", "-o", "build/test.exe"], dest)
    launch([str(folder/"test.exe")], dest)
    run_py(rr, "validate_observer.py")
    if load(rr/"observer_check.json") != load(REF/"observer_check.json"):
        raise ValueError("Observer replay totals differ from the archived reference.")


def check_one_seed(rr):
    # Use the same executable and every formal budget for a single validation seed.
    sys.path.insert(0, str(rr))
    original_cwd = Path.cwd()
    try:
        import experiment as exp
        plan = load(rr/"results/protocol.json")
        panel, t, levels, first = plan["panels"][0]
        out = rr / "one_seed"
        out.mkdir()
        with tempfile.TemporaryDirectory(dir=rr, prefix="build_") as tmp:
            exe = exp.compile_local(Path(tmp), exp.sources())
            launch([exe, str(first), str(plan["M"]), str(levels), "--T", str(t),
                    "--seeds", "1", "--threads", "6", "--out", out.name, "--budget", str(plan["train"]),
                    "--eval-hi", str(plan["high"]), "--eval-lo", str(plan["lower"]), "--ref", str(plan["reference"])], rr)
        count = sum(compare_csv(out/f, REF/"results"/panel/f, seed=first) for f in TABLE_FILES)
        print(f"Validation seed {first} matched: {count} rows, five raw tables.", flush=True)
        return count
    finally:
        os.chdir(original_cwd)
        sys.path.pop(0)


def report(rr, mode, native_rows):
    for path in ("archive/recompute.py", "tier_a/tier_a.py", "tier_a/plot_tier_a.py",
                 "summarize.py", "figures.py", "verify.py"):
        run_py(rr, path)
    checked = {}
    for folder in ["tables", "archive", "tier_a"]:
        for file in sorted((REF/folder).glob("*.csv")):
            rel = file.relative_to(REF)
            checked[rel.as_posix()] = compare_csv(rr/rel, file)
    if len(checked) != 33:
        raise ValueError(f"Missing reference tables: {len(checked)} of 33")
    verification = load(rr/"verification.json")
    if verification["status"] != "passed":
        raise ValueError("Final verification failed.")
    result = {"mode":mode, "status":"passed", "native_rows_compared":native_rows,
              "reference_tables":checked, "figures":verification["figures_verified"],
              "training_origin": {"archive":"archived", "check":"one fresh validation seed, archived report",
                                  "full":"all four Tier B panels freshly simulated"}[mode]}
    (rr.parent.parent/"run.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(f"PASS {mode}: {len(checked)} reference tables, {result['figures']} figures.")
    print("Output:", rr)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", nargs="?", choices=MODES, default="archive")
    parser.add_argument("--setup", action="store_true", help="create/check .venv, then run the chosen mode")
    parser.add_argument("--probe", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if not __debug__:
        raise SystemExit("Python -O disables required checks. Run without it.")
    if args.probe:
        return int(bool(list(missing())))
    if args.setup:
        prepare_env(args.mode)
        return 0
    problems = list(missing())
    if problems:
        raise SystemExit("Use python reproduce.py --setup " + args.mode + " for the tested environment. "
                         "Missing or different versions: " + ", ".join(problems))
    for k in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[k] = "1"
    os.environ.update(PYTHONDONTWRITEBYTECODE="1", PYTHONUTF8="1", MPLBACKEND="Agg")
    if args.mode != "archive" and shutil.which("g++") is None:
        raise SystemExit("Install g++ with C++17 and OpenMP, then add its bin directory to PATH.")
    inputs = validate_inputs()
    work = working_copy(args.mode, inputs)
    rr = work / REF.name
    if args.mode == "original":
        run_py(work, "run_all.py", "--threads", "14")
        return 0
    if args.mode == "legacy":
        run_py(work/"defense_revision", "check.py", "--tests")
        run_py(work/"single_fsp", "rebuild.py", "--tests")
        return 0
    native_rows = 0
    if args.mode in ("full", "check"):
        native_tests(work)
    if args.mode == "full":
        if (rr/"results").exists():
            raise RuntimeError("Full mode must start without Tier B results.")
        run_py(rr, "experiment.py")
        for panel, *_ in load(REF/"results/protocol.json")["panels"]:
            for name in TABLE_FILES:
                rel = Path("results")/panel/name
                native_rows += compare_csv(rr/rel, REF/rel)
    elif args.mode == "check":
        native_rows = check_one_seed(rr)
    report(rr, args.mode, native_rows)
    return 0


if __name__ == "__main__":
    sys.exit(main())
