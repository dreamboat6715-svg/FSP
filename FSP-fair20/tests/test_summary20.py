"""Small synthetic fixtures. No experiment data, runner or model is needed."""
import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pytest

from scripts import summarize20 as s


def fixture_tree(root):
    for exp, labels in s.METHODS.items():
        directory = root / exp
        directory.mkdir(parents=True, exist_ok=True)
        for k in s.SEEDS:
            rows = {}
            for j, name in enumerate(labels):
                # A common shift cancels in paired differences.
                gap = (j % 3)*2
                row = dict(L_max=21+gap+k*.25, L_mean=11+gap+k*.25, FPR=.01*j+k*.001,
                           DR=.45-.03*j+k*.005, false_switches=.13, idle_false_switches=0.,
                           braking_prob=.93, idle_loss=0., W_lo=25., self_eval_dJ=23., delta_under=2.)
                if name == "B0_Passive":
                    row.update(DR=0., FPR=0., false_switches=0., self_eval_dJ=None, delta_under=None)
                rows[name] = row
            payload = dict(version="synthetic-test", seed=k, reports=rows)
            (directory / f"seed_{k:02d}.json").write_text(json.dumps(payload), encoding="utf-8")


@pytest.fixture
def tree():
    scratch = Path(__file__).resolve().parents[1] / "tmp_summary20"
    scratch.mkdir(exist_ok=True)
    with TemporaryDirectory(dir=scratch) as tmp:
        root = Path(tmp)
        fixture_tree(root)
        yield root


def test_sign_holm_and_ties():
    assert s.sign_test(0, 0) == 1
    assert s.sign_test(6, 0) == s.sign_test(0, 6) == .03125
    assert s.sign_test(3, 2) == 1
    rows = [{"p_sign":p, "p_holm":None} for p in [.01,None,.003,.004]]
    s.adjust_holm(rows)
    assert [r["p_holm"] for r in rows] == [.02,None,.012,.012]


def test_seed_summary(tree, monkeypatch):
    monkeypatch.setattr(s, "BOOTSTRAPS", 500)
    monkeypatch.setattr(s, "plot", lambda *args: None)
    summary = s.build(tree)
    out = tree / "summary"
    assert len(summary["inputs_sha256"]) == 40
    assert json.loads((out/"summary20.json").read_text("utf-8")) == summary
    assert summary["experiments"]["E4"]["family_size"] == 18
    e2 = summary["experiments"]["E2"]
    assert e2["family_size"] == 27
    first = e2["methods"]["Certified_FSP"]
    assert first["L_max"]["sd"] == pytest.approx(np.std(np.arange(20)*.25, ddof=1))
    assert first["DR"]["rank"] == 1
    assert first["FPR"]["rank"] == 2
    assert first["delta_under"]["mean"] == 2
    assert e2["methods"]["B0_Passive"]["delta_under"]["mean"] is None
    gap = e2["paired"][0]
    assert gap["other"] == "B0_Passive" and gap["metric"] == "L_max"
    assert gap["wins"] == 20 and gap["ties"] == 0
    assert gap["mean_diff"] == gap["ci95_lo"] == gap["ci95_hi"] == -2.
    assert gap["p_sign"] == 2**-19 and gap["p_holm"] == 27*2**-19
    assert e2["paired"][2]["ties"] == 20 and e2["paired"][2]["p_holm"] == 1
    for name, rows in [("seeds",340), ("primary",17), ("paired",45),
                       ("methods",17*(len(s.REQUIRED)+len(s.AUX)))]:
        with (out/f"{name}.csv").open(encoding="utf-8-sig") as inp:
            assert len(list(csv.DictReader(inp))) == rows


def test_null_not_turned_into_zero(tree):
    tables, _, _ = s.load_runs(tree)
    tables["E4"]["Full_Alg1"][0]["DR"] = None
    result = s.analyze(tables["E4"], np.array([list(s.SEEDS)]))
    assert result["methods"]["Full_Alg1"]["DR"]["mean"] is None
    assert result["methods"]["Full_Alg1"]["DR"]["n_valid"] == 19
    assert result["methods"]["A1_GlobalBound"]["DR"]["rank"] is None
    assert result["paired"][-1]["p_holm"] is None


def test_incomplete_experiment(tree):
    (tree/"E4/seed_19.json").unlink()
    with pytest.raises(ValueError, match="expected 20"):
        s.build(tree)
    assert not (tree/"summary").exists()


@pytest.mark.parametrize("error", ["version","seed","complete","missing_method","missing_field",
                                    "rate","nan","delta_under","scenario"])
def test_wrong_seed_record(tree, error):
    p = tree/"E4/seed_03.json"
    doc = json.loads(p.read_text())
    row = doc["reports"]["Full_Alg1"]
    if error in ("version","seed","complete"):
        doc[error] = False
    elif error == "missing_method":
        del doc["reports"]["OrigRange_0_1"]
    elif error == "missing_field":
        del row["FPR"]
    elif error == "rate":
        row["DR"] = 82
    elif error == "nan":
        row["L_max"] = float("nan")
    elif error == "delta_under":
        row["delta_under"] = -5.2
    else:
        row["scenarios"] = {"Idle":{}}
    p.write_text(json.dumps(doc), encoding="utf-8")
    with pytest.raises(ValueError):
        s.load_runs(tree)


def test_scenario_budget_and_denominators():
    counts = dict(tp=5000,fn=30000,fp=1000,tn=324000,events=24000,detected_events=5000,
                  false_switches=700,braked_any=24000,episodes=60000)
    scenarios = {f"S{i}":dict(counts={"episodes":10000},loss=i) for i in range(1,7)}
    scenarios["Idle"] = dict(counts={"episodes":10000},loss=-.01)
    row = dict(L_max=6,L_mean=3.5,idle_loss=-.01,counts=counts,scenarios=scenarios,FPR=1/325,
               DR=5/24,braking_prob=.4,false_switches=7/600)
    s.check_totals(row,"E2","test")
    with pytest.raises(ValueError, match="episode count"):
        s.check_totals(row,"E4","test")
    row["FPR"] = 0.
    with pytest.raises(ValueError, match="FPR"):
        s.check_totals(row,"E2","test")
