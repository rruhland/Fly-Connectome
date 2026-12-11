"""Test pre-contact impulse stability on the saved expanded TT573 acquisitions."""
import csv
from dataclasses import dataclass
import gzip
from hashlib import sha256
from itertools import combinations
import json
from pathlib import Path
from statistics import fmean

import numpy as np

from . import tt602_motion as motion
from .tt395_optical_board import BodyMap

OUT = Path("artifacts/tt617_impact_stability")
PROTOCOL_SHA256 = "8d606f788fbf8b0ec02c9e0c85724ac47156debdfb4a1b9a98c7a1043fb1d67c"
GAP = .24
WINDOW = 36
SPEED_CALIPER = .50
NORMAL_CALIPER_DEG = 7.5
WIDTHS = ("compact", "lateral")
PARENTS = 64
STROKES = 13


@dataclass(frozen=True)
class Stroke:
    tick: int
    score: float
    closing_speed: float
    normal: tuple[float, float, float]


def crossing(samples, previous, mapper):
    """Estimate motion at the first incoming crossing with the ball frozen there."""
    samples = samples[:WINDOW]
    encoders = np.asarray([previous, *(s["q"] for s in samples)])
    poses = mapper.predict(encoders)
    for i, s in enumerate(samples):
        if s["x"] is None or s["x"][4] >= -.85:
            continue
        x = np.asarray(s["x"])

        def geometry(j):
            gap, _, relative = motion.feature(
                x, encoders[j + 1, :5], np.asarray(samples[j]["ref"][:5]),
                encoders[j, :5], poses[j + 1], poses[j],
            )
            # TT602 places the face normal at 6:9, closing speed at 16 and impulse at 17:20.
            return gap, relative[16], relative[6:9], relative[17:20]

        gap, closing_speed, normal, impulse = geometry(i)
        if gap > GAP:
            continue
        history = samples[max(0, i - 3):i + 1]
        if i < 2 or [item["t"] for item in history] != list(range(s["t"] - len(history) + 1, s["t"] + 1)):
            raise ValueError(f"Incomplete paddle history at tick {s['t']}")
        impulses = np.array([geometry(i - 2)[3], geometry(i - 1)[3], impulse])
        changes = np.diff(impulses, axis=0)
        score = float(np.sqrt(np.mean(np.sum(changes ** 2, axis=1))))
        if not np.isfinite(impulses).all() or not np.isfinite(score):
            raise ValueError(f"Nonfinite impulse proxy at tick {s['t']}")
        return Stroke(s["t"], score, float(closing_speed), tuple(map(float, normal)))
    raise ValueError(f"No incoming crossing at {GAP} m")


def match(strokes):
    """Admit pairs using crossing geometry alone."""
    min_dot = np.cos(np.deg2rad(NORMAL_CALIPER_DEG))
    return [(i, j) for i, j in combinations(range(len(strokes)), 2)
            if abs(strokes[i].closing_speed - strokes[j].closing_speed) <= SPEED_CALIPER
            and np.dot(strokes[i].normal, strokes[j].normal) >= min_dot]


def compare(strokes, eligible, legal):
    wins, losses, ties = 0, 0, 0
    paired_faults = set()
    for i, j in eligible:
        if legal[i] == legal[j]:
            continue
        good, bad = (i, j) if legal[i] else (j, i)
        paired_faults.add(bad)
        wins += strokes[good].score < strokes[bad].score
        losses += strokes[good].score > strokes[bad].score
        ties += strokes[good].score == strokes[bad].score
    n = wins + losses + ties
    counts = dict(eligible_pairs=len(eligible), mixed_pairs=n, wins=wins, losses=losses, ties=ties,
                  paired_faults=len(paired_faults), concordance=(wins + .5 * ties) / n if n else None)
    return counts, paired_faults


def summarize(parents):
    values = [p["concordance"] for p in parents if p["concordance"] is not None]
    counts = ("trials", "legal", "faults", "missing_exits", "missing_exit_faults", "contactless_faults",
              "eligible_pairs", "mixed_pairs", "wins", "losses", "ties", "paired_faults",
              "paired_missing_exit_faults", "paired_contactless_faults")
    return dict(parents=len(parents), mixed_parents=sum(bool(p["legal"] and p["faults"]) for p in parents),
                informative_parents=len(values), concordance=fmean(values) if values else None,
                **{key: sum(p[key] for p in parents) for key in counts})


def gate(all_parents, by_width, ordinary):
    def above_chance(group):
        return group["concordance"] is not None and group["concordance"] > .50

    checks = dict(informative_parents=all_parents["informative_parents"] >= 20,
                  overall=all_parents["concordance"] is not None and all_parents["concordance"] >= .65,
                  ordinary=above_chance(ordinary),
                  **{width: above_chance(by_width[width]) for width in WIDTHS})
    return dict(decision="advance" if all(checks.values()) else "stop", checks=checks)


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def load_parent(root, index, parent, plan_digest, mapper, acquisitions):
    paths = [root / f"acq-{index:03}-{j:02}.json.gz" for j in range(STROKES)]
    records = []
    strokes = []
    for j, path in enumerate(paths):
        blob = path.read_bytes()
        acquisitions.update(f"{path.name} {sha256(blob).hexdigest()}\n".encode())
        z = json.loads(gzip.decompress(blob))
        if (z["protocol"], z["case"], z["intent_index"]) != (plan_digest, parent["id"], j):
            raise ValueError(f"Unexpected acquisition identity in {path.name}")
        if records and z["cut"] != records[0]["cut"]:
            raise ValueError(f"Different public cut in {path.name}")
        try:
            stroke = crossing(z["public_suffix"], z["cut"]["prev"], mapper)
        except ValueError as error:
            raise ValueError(f"{path.name}: {error}") from error
        records.append(z)
        strokes.append(stroke)
    return records, strokes


def audit_trial(z, stroke, mapper):
    observed, exit_velocity = motion.extract(z["public_suffix"][:WINDOW], z["cut"]["prev"], mapper)
    if GAP not in observed or observed[GAP][0] != stroke.tick:
        raise ValueError(f"TT602 crossing mismatch for {z['case']}/{z['intent_index']}")
    contact = next((60 * event["time"] for event in z["events"] if event["kind"] == "contact"
                    and event.get("side") == 1 and 60 * event["time"] >= z["cut"]["t"]), None)
    lead = None if contact is None else contact - stroke.tick
    if lead is not None and lead <= 1e-8:
        raise ValueError(f"Crossing at or after contact for {z['case']}/{z['intent_index']}")
    return exit_velocity is not None, lead


def analyze():
    if digest(OUT / "protocol.md") != PROTOCOL_SHA256:
        raise ValueError("The TT617 protocol has changed")
    manifest_path = motion.DATA / "independent-coverage.json"
    plan_path = motion.DATA.parent / "expanded-protocol.json"
    manifest = json.loads(manifest_path.read_text())
    plan_digest = digest(plan_path)
    parents = manifest["rows"]
    if (plan_digest != manifest["protocol"] or len(parents) != PARENTS
            or len({p["parent"] for p in parents}) != PARENTS or len({p["id"] for p in parents}) != PARENTS
            or {p["width"] for p in parents} != set(WIDTHS)
            or len(list(motion.DATA.glob("acq-*.json.gz"))) != PARENTS * STROKES):
        raise ValueError("Unexpected TT573 inventory")

    mapper = BodyMap(motion.BODY)
    acquisitions = sha256()
    trials, summaries, leads = [], [], []
    for index, parent in enumerate(parents):
        records, strokes = load_parent(motion.DATA, index, parent, plan_digest, mapper, acquisitions)
        eligible = match(strokes)
        sorted_scores = sorted(s.score for s in strokes)
        meta = {key: parent[key] for key in ("id", "parent", "width", "group")}
        choices = parent["choices"]
        arrivals = [record["target"]["incoming"] for record in records]
        if any(arrival != arrivals[0] for arrival in arrivals[1:]):
            raise ValueError(f"Different incoming release for case {parent['id']}")
        labels = []
        trial_rows = []
        for j, (z, stroke, choice) in enumerate(zip(records, strokes, choices, strict=True)):
            legal = z["target"]["legal"]
            if type(legal) is not bool or legal != choice["paid"] or not z["scorable"] or not choice["scorable"]:
                raise ValueError(f"Unverified target for {z['case']}/{j}")
            labels.append(legal)
            visible_exit, lead = audit_trial(z, stroke, mapper)
            normal_x, normal_y, normal_z = stroke.normal
            trial_rows.append(dict(**meta, action=j, action_name=z["intent_name"],
                                   crossing_tick=stroke.tick, stability_rank=sorted_scores.index(stroke.score) + 1,
                                   rms_impulse_change=stroke.score, closing_speed=stroke.closing_speed,
                                   normal_x=normal_x, normal_y=normal_y, normal_z=normal_z, legal=legal,
                                   visible_exit=visible_exit, contact_lead_ticks=lead))
            if lead is not None:
                leads.append(lead)
        counts, paired_faults = compare(strokes, eligible, labels)
        for j, trial in enumerate(trial_rows):
            trial["fault_has_legal_match"] = j in paired_faults if not trial["legal"] else None
        trials.extend(trial_rows)
        summaries.append(dict(**meta, trials=len(labels), legal=sum(labels), faults=len(labels) - sum(labels),
                              missing_exits=sum(not t["visible_exit"] for t in trial_rows),
                              missing_exit_faults=sum(not t["legal"] and not t["visible_exit"] for t in trial_rows),
                              contactless_faults=sum(not t["legal"] and t["contact_lead_ticks"] is None
                                                     for t in trial_rows),
                              paired_missing_exit_faults=sum(not trial_rows[j]["visible_exit"] for j in paired_faults),
                              paired_contactless_faults=sum(trial_rows[j]["contact_lead_ticks"] is None
                                                            for j in paired_faults), **counts))
    overall = summarize(summaries)
    by_width = {width: summarize([p for p in summaries if p["width"] == width]) for width in WIDTHS}
    by_group = {group: summarize([p for p in summaries if p["group"] == group])
                for group in sorted({p["group"] for p in summaries})}
    provenance = dict(protocol=PROTOCOL_SHA256, body_map=digest(motion.BODY), manifest=digest(manifest_path),
                      tt573_plan=plan_digest, tt602_source=digest(Path(motion.__file__)),
                      acquisitions=acquisitions.hexdigest())
    contact = dict(touched=len(leads), minimum_ticks=min(leads) if leads else None,
                   median_ticks=float(np.median(leads)) if leads else None,
                   maximum_ticks=max(leads) if leads else None)
    result = dict(gate=gate(overall, by_width, by_group["ordinary"]), all=overall, by_width=by_width,
                  by_group=by_group, contact=contact, sha256=provenance, parents=summaries)
    return result, trials


def main():
    result, trials = analyze()
    (OUT / "results.json").write_text(json.dumps(result, indent=2) + "\n")
    with (OUT / "strokes.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(trials[0]))
        writer.writeheader()
        writer.writerows(trials)
    print(json.dumps({key: result[key] for key in ("gate", "all", "by_width", "by_group", "contact")}, indent=2))


if __name__ == "__main__":
    main()
