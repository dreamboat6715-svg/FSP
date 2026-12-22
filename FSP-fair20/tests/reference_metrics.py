"""Offline defensive metrics for the canonical 75 s, 2-link E2 experiment.

No policy is called. Truth is supplied from the evaluation log, never to a policy.
A job's source slot is launch_slot-1. All indices are zero based.
"""
from dataclasses import dataclass
from math import isclose, isfinite
from statistics import mean

POS = {'jamming', 'delay', 'replay'}
NEG = {'clean', 'outage', 'decoy'}
LATENCY = {'S': 2.0, 'L': 17.0}


@dataclass(frozen=True)
class Job:
    launch_slot: int
    link: int
    window: str
    outcome: str                # alert, normal or invalid
    return_s: float
    accepted: bool             # actual start of a switch


def ratio(x, n):
    return x / n if n else None


def score_episode(*, truth, jobs, n_launched, completion, passive_completion):
    """Return counts, not rates. truth[0:4][0:2] includes the uninspectable final slot.
    completion and passive_completion hold three capped completion times in seconds.
    n_launched must come from the launch log, independently of result records.
    """
    if len(truth) != 4 or any(len(row) != 2 for row in truth):
        raise ValueError('expected 4 source slots by 2 links')
    if any(y not in POS | NEG for row in truth for y in row):
        raise ValueError('unknown truth label')
    for times in (completion, passive_completion):
        if len(times) != 3 or not all(isfinite(t) and 0 <= t <= 75 for t in times):
            raise ValueError('expected three capped completion times in [0,75]')
    if n_launched != len(jobs):
        raise ValueError('missing or extra job results, do not impute a negative')
    lookup = {}
    free_at = 0.0
    slots = set()
    for job in sorted(jobs, key=lambda j:j.launch_slot):
        n = job.launch_slot
        if n not in (1,2,3) or job.link not in (0,1) or job.window not in LATENCY:
            raise ValueError('invalid job for canonical E2')
        if n in slots or n*15 < free_at:
            raise ValueError('duplicate launch slot or busy compute slot')
        slots.add(n)
        due = n * 15 + LATENCY[job.window]
        free_at = due - .5
        if not isclose(job.return_s, due, rel_tol=0, abs_tol=1e-7):
            raise ValueError('unexpected return time for canonical E2')
        if job.outcome not in {'alert','normal','invalid'} or (job.accepted and job.outcome != 'alert'):
            raise ValueError('unknown result or accepted non-alert')
        lookup[(n-1, job.link)] = job

    c = dict(episodes=1, loss=sum(completion)-sum(passive_completion), tp=0, fp=0, tn=0, fn=0,
             tail_positive=sum(y in POS for y in truth[3]), jobs=len(jobs),
             invalid=sum(j.outcome=='invalid' for j in jobs), covered_positive=0,
             accepted_tp=0, false_switches=0, benign_negative=0, benign_fp=0,
             decoy_negative=0, decoy_fp=0, events=0, detected_events=0)
    for link in (0,1):
        previous, found = None, False
        for k in range(4):
            label = truth[k][link]
            job = lookup.get((k,link))
            alarm = job is not None and job.outcome == 'alert'
            accepted = alarm and job.accepted
            if label in POS:
                if label != previous:
                    c['events'] += 1
                    found = False
                if alarm and not found:
                    c['detected_events'] += 1
                    found = True
            previous = label
            if k == 3:
                continue
            if label in POS:
                c['tp' if alarm else 'fn'] += 1
                c['covered_positive'] += int(job is not None)
                c['accepted_tp'] += int(accepted)
            else:
                c['fp' if alarm else 'tn'] += 1
                group = 'decoy' if label == 'decoy' else 'benign'
                c[group+'_negative'] += 1
                c[group+'_fp'] += int(alarm)
                c['false_switches'] += int(accepted)
    return c


def summarize(groups):
    """groups maps each fixed scenario to an iterable of episode counts for ONE frozen policy.
    All scenarios must have equal replication. Use a separate call for the idle control.
    Output ratios are proportions. Undefined ratios are None.
    """
    total, scenario_means, sizes = {}, {}, set()
    for name, rows in groups.items():
        n, loss = 0, 0.0
        for row in rows:
            if row['episodes'] != 1 or sum(row[k] for k in ('tp','fn','fp','tn')) != 6:
                raise ValueError('incomplete episode')
            for key, value in row.items():
                total[key] = total.get(key,0) + value
            n += 1
            loss += row['loss']
        if not n:
            raise ValueError('empty scenario')
        sizes.add(n)
        scenario_means[name] = loss/n
    if len(sizes) != 1:
        raise ValueError('require nonempty, balanced scenario groups')
    c = total
    p = c['tp']+c['fn']
    return dict(operational_loss=max(scenario_means.values()), mean_loss=mean(scenario_means.values()),
                scenario_means=scenario_means,
                system_fpr=ratio(c['fp'],c['fp']+c['tn']), detection_rate=ratio(c['tp'],p),
                coverage=ratio(c['covered_positive'],p), accepted_detection=ratio(c['accepted_tp'],p),
                full_period_detection=ratio(c['tp'],p+c['tail_positive']),
                event_detection=ratio(c['detected_events'],c['events']),
                benign_fpr=ratio(c['benign_fp'],c['benign_negative']),
                decoy_fpr=ratio(c['decoy_fp'],c['decoy_negative']),
                false_switches_per_episode=c['false_switches']/c['episodes'], counts=c)
