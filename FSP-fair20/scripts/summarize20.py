"""Summarize E2 and E4 only after all 20 seed files for both are complete.

Run: python scripts/summarize20.py --root results/run20
All numeric rates in machine-readable output are fractions. Plot axes use percent.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

SEEDS = range(20)
BOOTSTRAPS = 20_000
RNG_SEED = 20261221
# The first entry in each group is the reference for all signed differences.
METHODS = {
    "E2": {
        "Certified_FSP": "FSP", "B0_Passive": "Passive", "B1_AFS": "AFS", "B2_PLG": "PLG",
        "B3_IUI": "IUI", "B3_Rand": "IUI-Rand", "B4a_NomRL": "NomRL",
        "B4b_DR_RL": "DR-RL", "B5_VanFSP": "Vanilla FSP", "B6_OSMCCFR": "OS-MCCFR",
    },
    "E4": {
        "Full_Alg1": "Full FSP", "A1_GlobalBound": "Global bound",
        "A2_DefaultSupport": "Default support", "A3_BiasedAveraging": "Biased averaging",
        "A4a_LastRound": "Last round", "A4b_NoRoundCap": "No round cap",
        "OrigRange_0_1": "Original range",
    },
}
PRIMARY = ("L_max", "FPR", "DR")
AXES = {
    "L_max": "Worst-case Operational Loss (task·s)",
    "FPR": "System False Positive Rate (%)",
    "DR": "Event Detection Rate (%)",
}
REQUIRED = (*PRIMARY, "L_mean", "false_switches", "braking_prob", "idle_false_switches", "idle_loss")
EXTRA_RATES = ("slot_recall", "coverage", "conditional_event_detection", "event_opportunity_rate",
               "full_period_slot_recall", "accepted_event_rate", "benign_fpr", "decoy_fpr",
               "idle_fpr", "braking_prob_tr2", "braking_prob_tr3", "false_switch_prob",
               "incomplete_follower_fraction", "fallback_rate")
AUX = ("W_lo", "W_mean", "W_hi", "self_eval_dJ", "delta_under", *EXTRA_RATES,
       "first_delay_mean", "first_delay_p50", "first_delay_p90", "delay_tr2", "delay_tr3",
       "propagation_ratio", "cooldown_rejections")
FRACTIONS = {"FPR", "DR", "braking_prob", *EXTRA_RATES}
DIRECTION = {"L_max": "lower", "L_mean": "lower", "FPR": "lower", "DR": "higher",
             "braking_prob": "lower", "false_switches": "lower", "idle_false_switches": "lower"}


def unique_keys(items):
    data = {}
    for key, value in items:
        if key in data:
            raise ValueError(f"duplicate JSON key {key}")
        data[key] = value
    return data


def numeric_row(row, source):
    if not isinstance(row, dict):
        raise ValueError(f"{source} must be a method record")
    missing = set(REQUIRED) - row.keys()
    if missing:
        raise ValueError(f"{source} missing {sorted(missing)}")
    values = {}
    for key in (*REQUIRED, *AUX):
        value = row.get(key)
        if value is None and (key in AUX or key in ("FPR", "DR")):
            values[key] = None
        elif type(value) not in (int, float) or not math.isfinite(value):
            raise ValueError(f"{source} invalid {key}={value!r}")
        else:
            if key in FRACTIONS and not 0 <= value <= 1:
                raise ValueError(f"{source} invalid proportion {key}={value}")
            if key in ("false_switches", "idle_false_switches") and value < 0:
                raise ValueError(f"{source} negative count {key}={value}")
            values[key] = float(value)
    if values["L_max"] < values["L_mean"] - 1e-10:
        raise ValueError(f"{source} L_max smaller than L_mean")
    # Use only one definition across methods and artifacts.
    lo, self_eval = values["W_lo"], values["self_eval_dJ"]
    diff = None if lo is None or self_eval is None else lo - self_eval
    if values["delta_under"] is not None and (
        diff is None or not math.isclose(values["delta_under"], diff, abs_tol=1e-9)
    ):
        raise ValueError(f"{source} inconsistent delta_under")
    values["delta_under"] = diff
    return values


def check_totals(row, exp, source):
    """When supplied, verify denominators against the canonical E2/E4 episode count."""
    n = {"E2": 10_000, "E4": 8_000}[exp]
    if "counts" in row:
        c = row["counts"]
        keys = ("tp", "fp", "tn", "fn", "episodes", "events", "detected_events",
                "false_switches", "braked_any")
        if not isinstance(c, dict) or any(type(c.get(k)) is not int or c[k] < 0 for k in keys):
            raise ValueError(f"{source} malformed counts")
        if c["episodes"] != 6*n or sum(c[k] for k in keys[:4]) != 36*n:
            raise ValueError(f"{source} wrong episode count or confusion matrix size")
        for key, num, den in (("DR", c["detected_events"], c["events"]),
                              ("FPR", c["fp"], c["tn"]+c["fp"]),
                              ("false_switches", c["false_switches"], 6*n),
                              ("braking_prob", c["braked_any"], 6*n)):
            if (not den and (num or row[key] is not None)) or (
                den and (row[key] is None or not math.isclose(row[key], num/den, abs_tol=1e-12))
            ):
                raise ValueError(f"{source} inconsistent {key} and counts")
    if "scenarios" in row:
        scenarios = row["scenarios"]
        if not isinstance(scenarios, dict) or set(scenarios) != {"Idle","S1","S2","S3","S4","S5","S6"}:
            raise ValueError(f"{source} missing or extra scenarios")
        for r in scenarios.values():
            if (not isinstance(r, dict) or not isinstance(r.get("counts"), dict)
                    or r["counts"].get("episodes") != n
                    or type(r.get("loss")) not in (int, float) or not math.isfinite(r["loss"])):
                raise ValueError(f"{source} incomplete scenario or incorrect episode budget")
        losses = [v["loss"] for k,v in scenarios.items() if k != "Idle"]
        for key, value in (("L_max", max(losses)), ("L_mean", sum(losses)/6),
                           ("idle_loss", scenarios["Idle"]["loss"])):
            if not math.isclose(row[key], value, abs_tol=1e-10):
                raise ValueError(f"{source} inconsistent {key} and scenario losses")


def load_runs(root: Path):
    version = None
    fingerprints = {}
    tables = {}
    for exp, names in METHODS.items():
        folder = root / exp
        expected = {f"seed_{s:02d}.json" for s in SEEDS}
        actual = {p.name for p in folder.glob("seed_*.json")}
        if actual != expected:
            raise ValueError(f"{exp} expected 20 seeds, missing {sorted(expected-actual)}, "
                             f"unexpected {sorted(actual-expected)}")
        tables[exp] = {method: [] for method in names}
        for seed in SEEDS:
            path = folder / f"seed_{seed:02d}.json"
            raw = path.read_bytes()
            doc = json.loads(raw.decode("utf-8-sig"), object_pairs_hook=unique_keys)
            if not isinstance(doc, dict) or type(doc.get("seed")) is not int or doc["seed"] != seed:
                raise ValueError(f"{path} wrong seed")
            current = doc.get("version")
            if not isinstance(current, str) or not current.strip() or version not in (None, current):
                raise ValueError(f"{path} missing or mismatched version")
            version = current
            if doc.get("complete", True) is not True:
                raise ValueError(f"{path} marked incomplete")
            reports = doc.get("reports")
            if not isinstance(reports, dict) or set(reports) != set(names):
                raise ValueError(f"{path} unexpected or incomplete set of methods, expected {list(names)}")
            for method, row in reports.items():
                source = f"{path} {method}"
                tables[exp][method].append(numeric_row(row, source))
                check_totals(row, exp, source)
            fingerprints[path.relative_to(root).as_posix()] = hashlib.sha256(raw).hexdigest()
    return tables, version, fingerprints


def sign_test(wins, losses):
    """Exact two-sided binomial sign test on nonzero paired differences."""
    n = wins + losses
    if n == 0:
        return 1.0
    tail = sum(math.comb(n, i) for i in range(min(wins, losses)+1))
    return min(1.0, 2 * tail / 2**n)


def adjust_holm(rows):
    """Keep the prespecified family size, including any unavailable comparisons."""
    running = 0.0
    valid = [r for r in rows if r["p_sign"] is not None]
    for i, row in enumerate(sorted(valid, key=lambda r: r["p_sign"])):
        running = max(running, (len(rows)-i) * row["p_sign"])
        row["p_holm"] = min(running, 1.0)


def describe(values, draws):
    """No partial-seed estimates. Explicit null is never replaced with a zero."""
    n = int(np.isfinite(values).sum())
    if n != len(SEEDS):
        return dict(n_valid=n, mean=None, sd=None, ci95_lo=None, ci95_hi=None)
    if np.all(values == values[0]):
        avg = float(values[0])
        return dict(n_valid=n, mean=avg, sd=0.0, ci95_lo=avg, ci95_hi=avg)
    lo, hi = np.quantile(values[draws].mean(axis=1), [.025, .975])
    return dict(n_valid=n, mean=float(values.mean()), sd=float(values.std(ddof=1)),
                ci95_lo=float(lo), ci95_hi=float(hi))


def analyze(table, draws):
    ref = next(iter(table))
    methods = {m: {} for m in table}
    pairs = []
    for metric in (*REQUIRED, *AUX):
        series = {m: np.asarray([r[metric] for r in rows], dtype=float)
                  for m, rows in table.items()}
        for m, x in series.items():
            methods[m][metric] = describe(x, draws)
        if metric in DIRECTION:
            direction = 1 if DIRECTION[metric] == "lower" else -1
            means = {m: methods[m][metric]["mean"] for m in methods}
            for m, value in means.items():
                # No complete ranking when any competitor lacks this metric.
                methods[m][metric]["rank"] = None if None in means.values() else (
                    1 + sum(direction * (v - value) < 0 for v in means.values()))
        if metric not in PRIMARY:
            continue
        for m, values in series.items():
            if m == ref:
                continue
            d = series[ref] - values
            desc = describe(d, draws)
            wins = losses = ties = p = None
            if desc["mean"] is not None:
                wins = int(np.sum(direction*d < 0))
                losses = int(np.sum(direction*d > 0))
                ties = len(SEEDS) - wins - losses
                p = sign_test(wins, losses)
            pairs.append(dict(reference=ref, other=m, metric=metric, better=DIRECTION[metric],
                              n_valid=desc["n_valid"], mean_diff=desc["mean"], sd_diff=desc["sd"],
                              ci95_lo=desc["ci95_lo"], ci95_hi=desc["ci95_hi"],
                              wins=wins, ties=ties, losses=losses, p_sign=p, p_holm=None))
    adjust_holm(pairs)
    return {"methods": methods, "paired": pairs, "family_size": len(pairs)}


def write_csv(path, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def save_tables(dest, tables, result):
    raw, method_rows, primary, pairs = [], [], [], []
    for exp, table in tables.items():
        analysis = result["experiments"][exp]
        for method, rows in table.items():
            raw.extend(dict(experiment=exp, method=method, seed=s, **row) for s, row in enumerate(rows))
            stats = analysis["methods"][method]
            summary = dict(experiment=exp, method=method)
            for metric, desc in stats.items():
                method_rows.append(dict(experiment=exp, method=method, metric=metric,
                                        better=DIRECTION.get(metric), **({"rank": None} | desc)))
                if metric in REQUIRED:
                    summary[metric] = desc["mean"]
                    summary[metric+"_sd"] = desc["sd"]
                    if metric in PRIMARY:
                        summary[metric+"_rank"] = desc.get("rank")
            primary.append(summary)
        pairs.extend(dict(experiment=exp, **r) for r in analysis["paired"])
    for name, data in (("seeds", raw), ("methods", method_rows), ("paired", pairs),
                       ("primary", primary)):
        write_csv(dest / f"{name}.csv", data)
    (dest / "summary20.json").write_text(json.dumps(result, ensure_ascii=False, indent=2,
                                                     allow_nan=False)+"\n", encoding="utf-8")

def plot(exp, stats, path, dpi=300, reference=None):
    """One three-panel figure per experiment. Only axes and a common legend."""
    import matplotlib as mpl
    from matplotlib.figure import Figure
    from matplotlib.patches import Patch
    from matplotlib.ticker import MaxNLocator

    names = METHODS[exp]
    accent, other, ink = "#10857D", "#A7BDD8", "#172D44"
    with mpl.rc_context({
        "font.family": "DejaVu Sans", "font.size": 10, "text.color": ink,
        "axes.edgecolor": "#7490A7", "axes.labelcolor": ink, "axes.linewidth": .7,
        "axes.spines.right": False, "axes.spines.top": False, "axes.labelsize": 11,
        "xtick.color": ink, "ytick.color": ink, "pdf.fonttype": 42,
    }):
        fig = Figure(figsize=(max(16.7,len(names)*1.85), 5.85), facecolor="white")
        axes = fig.subplots(1, 3)
        fig.subplots_adjust(left=.053, right=.988, top=.856,
                            bottom=.335, wspace=.245)
        for ax, key in zip(axes, PRIMARY):
            scale = 1 if key == "L_max" else 100
            fields = [stats[m][key] for m in names]
            x = np.arange(len(names), dtype=float)
            x[1:] += .16
            labels = [label if d["mean"] is not None else label+" (N/A)"
                      for label, d in zip(names.values(), fields)]
            low, high = 0., 0.
            for i, d in enumerate(fields):
                if d["mean"] is None:
                    continue
                y, y0, y1 = [scale*d[k] for k in ("mean","ci95_lo","ci95_hi")]
                low, high = min(low, y0, y), max(high, y1, y)
                ax.bar(x[i], y, width=.68, color=accent if i == 0 else other, zorder=2)
                # Draw percentile endpoints directly, including degenerate CIs.
                ax.vlines(x[i], y0, y1, color=ink, lw=1, zorder=3)
                ax.hlines([y0,y1], x[i]-.125, x[i]+.125, color=ink, lw=1,
                          zorder=3, clip_on=False)
            ax.set_axisbelow(True)
            ax.grid(axis="y", lw=.72, color="#DCE5EE")
            ax.set_xlim(-.65, x[-1]+.65)
            ax.set_ylim(low*1.08, max(1., high*1.09) if scale == 1 else
                        min(102., max(1., high*1.10)))
            ax.yaxis.set_major_locator(MaxNLocator(nbins=7, steps=[1,2,2.5,5,10]))
            ax.set_xticks(x, labels, rotation=38, rotation_mode="anchor", ha="right",
                          fontsize=9.5)
            ax.tick_params(axis="both", length=0, pad=6)
            ax.get_xticklabels()[0].set_color(accent)
            ax.get_xticklabels()[0].set_fontweight("bold")
            ax.set_ylabel(AXES[key], labelpad=8)
            ax.set_xlabel("Method" if exp == "E2" else "Variant", labelpad=7)
        fig.align_xlabels(axes)
        legend = [Patch(facecolor=accent, label=reference or ("Calibrated FSP" if exp == "E2" else "Full FSP")),
                  Patch(facecolor=other, label="Baselines" if exp == "E2" else "Ablations"),
                  axes[0].errorbar([np.nan], [np.nan], yerr=[0.], color=ink, fmt="none", capsize=3,
                                   elinewidth=1, label="95% CI")]
        fig.legend(handles=legend, loc="upper center", bbox_to_anchor=(.5,.985),
                   ncols=3, frameon=False, fontsize=10.5, columnspacing=2.6, handlelength=1.5)
        fig.savefig(path.with_suffix(".png"), dpi=dpi)
        fig.savefig(path.with_suffix(".pdf"), metadata={"CreationDate": None})


def build(root: Path):
    tables, version, hashes = load_runs(root)
    rng = np.random.default_rng(RNG_SEED)
    draws = rng.integers(0, len(SEEDS), (BOOTSTRAPS,len(SEEDS)))
    result = dict(
        version=version, seeds=list(SEEDS), inputs_sha256=hashes,
        metadata={
            "bootstrap": {"resamples": BOOTSTRAPS, "rng_seed": RNG_SEED,
                          "unit": "training seed", "interval": "percentile 95%, marginal",
                          "paired": True},
            "units": "Rates are fractions in tables and percentages in plots. Losses use task seconds.",
            "sd": "Sample SD across training seeds (ddof=1).",
            "difference": "Reference minus other. Wins and losses use the stated better direction.",
            "inference": "Exact two-sided sign test conditional on non-ties. All ties give p=1. "
                         "Holm correction spans all three primary metrics and all baselines per experiment.",
            "nulls": "Unavailable or partial seed series have no estimate. No ranks if any mean is missing.",
            "primary": list(PRIMARY), "direction": DIRECTION, "method_labels": METHODS,
        },
        experiments={exp: analyze(rows, draws) for exp,rows in tables.items()},
    )
    dest = root / "summary"
    with TemporaryDirectory(prefix=".summary20-", dir=root) as tmp:
        work = Path(tmp)
        save_tables(work,tables,result)
        for exp, name in (("E2","comparison"),("E4","ablation")):
            plot(exp, result["experiments"][exp]["methods"], work/name)
        if load_runs(root)[2] != hashes:
            raise ValueError("seed files changed during summarization")
        dest.mkdir(exist_ok=True)
        # Publish only after successful validation, plotting and a second input check.
        for path in sorted(work.iterdir(), key=lambda p:p.name == "summary20.json"):
            path.replace(dest/path.name)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",type=Path,default=Path("results/run20"))
    args = parser.parse_args()
    try:
        result = build(args.root)
    except (ValueError, OSError) as exc:
        parser.exit(1, f"Summary not generated. {exc}\n")
    print(f"20 seeds each for E2 and E4, version {result['version']}. Saved to {args.root/'summary'}")
