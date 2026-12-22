"""Independently train the first FSP seed at the declared budgets, then rescore.
Only correction settings, heuristic calibration and the other common evaluation
opponents come from the packaged data. No archived FSP fit or score is reused.
"""
import json
from pathlib import Path
import shutil
import sys
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / "FSP-fair20"


def sample(dst):
    # Load the original standalone workspace constructor, then use only the
    # clean workspace for imports of the simulation and score implementations.
    sys.path.insert(0, str(SOURCE))
    from reproduce_fair import fresh
    sys.path.pop(0)
    fresh(dst)
    sys.path[:0] = [str(dst / "scripts"), str(dst)]
    from train_fair import fit
    from score_run_fair import COMMON, check_seal, evaluate, fitted, path, read
    from audit20 import check_log
    from cbtc_fsp.score_fair import BUDGET, HOME, test_seeds
    if HOME != dst:
        raise RuntimeError("Unexpected module search path")
    for part in ("dev", "refined"):
        rel = Path("results/fair") / part
        shutil.copytree(SOURCE / rel, dst / rel)
    cal = Path("results/run20/calibration.json")
    (dst / cal).parent.mkdir(parents=True)
    shutil.copyfile(SOURCE / cal, dst / cal)
    version = check_seal()
    for g, base, calibrated in (("E2", "FSP", "Tuned_FSP"), ("E4", "Full", "Gate_Full")):
        print("Retraining", g, "seed 0 with", BUDGET[g][0], "episodes", flush=True)
        trained = fit(g, 0, base)
        if trained[0] != "done":
            raise RuntimeError("Expected a new fit")
        print(trained, flush=True)
        for name in COMMON[g]:
            if name == base:
                continue
            model = fitted(g, 0, name)
            for file in (model, model.with_suffix(".json")):
                shutil.copyfile(SOURCE / file.relative_to(dst), file)
        for name in (base, calibrated):
            print(evaluate(g, 0, name, version), flush=True)
            f = path("records", g, 0, name)
            row = read(f)
            ref = read(SOURCE / f.relative_to(dst))
            check_log(f.with_suffix(".npz"), row, g, 0, test_seeds(g, 0, BUDGET[g][2]))
            keys = ("L_max", "FPR", "DR", "false_switches", "braking_prob", "W_holdout",
                    "orlc_used", "train_used", "counts", "actions", "candidate_means")
            bad = [k for k in keys if row[k] != ref[k]]
            if bad:
                raise RuntimeError(f"{g} {name} differs from the archive in {bad}")
            print("MATCH", g, name, json.dumps({k: row[k] for k in keys[:5]}), flush=True)


if __name__ == "__main__":
    with TemporaryDirectory(prefix="check-fair20-", dir=ROOT) as temp:
        sample(Path(temp).resolve() / "run")
