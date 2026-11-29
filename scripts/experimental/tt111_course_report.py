"""Report all received balls, held retention and independent record replays for the centered court."""

import argparse
from collections import Counter
from pathlib import Path

import numpy as np

from . import tt111_continual_retention as season
from .tt4_transfer_trial import _read, _write, _hash
from .tt19_view_full_game import digest_json
from .tt29_endurance import audit
from .tt37_opponent import draw
from .tt39_rally_witness import witness
from .tt66_memory_report import compare
from .tt68_clamp_transfer import describe
from .tt68_clamp_transfer import projected_height
from .tt80_course_report import matched_subset

ROOT = season.ROOT


def validate(card, row):
    if card["profile"] != "reach" or card["opening"] != "random":
        raise ValueError("Expected the original ordinary receive region")
    if audit(row["events"], opening_side=1) != row["score"]:
        raise ValueError("Referee recount differs from saved score")
    requests = row["placements"]["requested"]
    for i, item in enumerate(requests):
        goal, mode = draw(card, i, "random", None)
        if item["draw"] != mode or item["leg"] != i or item["target"] != list(goal):
            raise ValueError("A requested aim differs from the independent draw")
    return row["score"]


def summarize(cards, rows):
    out = describe(rows)
    sides = [validate(c, r) for c, r in zip(cards, rows, strict=True)]
    scores = np.array([r["learner"] for r in sides])
    control_steps = sum(len(r["actions"]) for r in rows)
    cpu_seconds = sum(r["runtime_cpu_s"] for r in rows)
    simulated_seconds = sum(r["events"][-1]["time"] for r in rows)
    out.update(
        opponent=sum(r["opponent"] for r in sides),
        control_loop=dict(
            cpu_seconds=cpu_seconds,
            simulated_seconds=simulated_seconds,
            control_steps=control_steps,
            cpu_ms_per_control=1000 * cpu_seconds / control_steps,
            simulated_seconds_per_cpu_second=simulated_seconds / cpu_seconds,
        ),
        thresholds={str(k): int(sum(scores >= k)) for k in (1, 5, 15, 25, 50, 67, 100)},
        rows_sha256=digest_json(
            [
                [c, r["actions"], r["events"], r["memory"]]
                for c, r in zip(cards, rows, strict=True)
            ]
        ),
    )
    return out


def retention():
    files = {k: ROOT / (k + ".json.gz") for k in ("before", "after", "live")}
    ans = compare(files, 24)
    docs = {k: _read(p) for k, p in files.items()}
    plan = _read(season.PLAN)["practice"][:24]
    for name, d in docs.items():
        if d["cards"][:24] != plan:
            raise ValueError("Assessment assignments differ")
        ans["groups"][name].update(summarize(plan, d["rows"][:24]))
    ans["matched"] = {
        k: matched_subset(docs[u]["rows"][:24], docs[v]["rows"][:24])
        for k, u, v in (
            ("carried_learning", "before", "after"),
            ("online_updates", "after", "live"),
        )
    }
    _write(ROOT / "held-retention.json", ans)


def survey():
    d = _read(ROOT / "live.json.gz")
    plan = _read(season.PLAN)["practice"]
    if d["cards"] != plan or len(d["rows"]) != len(plan):
        raise ValueError("Entire course required")
    previous = d["rows"][0]["memory"]["before"]
    for r in d["rows"]:
        if r["memory"]["before"] != previous:
            raise ValueError("Learning did not carry across game boundary")
        previous = r["memory"]["after"]
    _write(
        ROOT / "full-results.json",
        dict(
            total=summarize(plan, d["rows"]),
            blocks=[
                summarize(plan[i : i + 24], d["rows"][i : i + 24])
                for i in range(0, len(plan), 24)
            ],
            bank=_hash(ROOT / "live.npz"),
            source=_hash(ROOT / "live.json.gz"),
        ),
    )


def paired_delta(values):
    values = np.asarray(values)
    sample = np.random.default_rng(669116).choice(values, (10000, len(values))).mean(1)
    return dict(
        sum=int(values.sum()),
        mean=float(values.mean()),
        mean_interval=np.quantile(sample, [0.025, 0.975]).tolist(),
        better=int(sum(values > 0)),
        worse=int(sum(values < 0)),
        ties=int(sum(values == 0)),
    )


def plasticity():
    paths = {
        name: ROOT / (name + ".json.gz")
        for name in ("before", "after", "before-live", "live")
    }
    ans = compare(paths, 24)
    cards = _read(season.PLAN)["practice"][:24]
    if len({c["id"] for c in cards}) != 24:
        raise ValueError("Need unique release pairs for the interval")
    groups = {}
    for name, path in paths.items():
        d = _read(path)
        if d["cards"][:24] != cards:
            raise ValueError("Changed schedule")
        groups[name] = d["rows"][:24]
        ans["groups"][name].update(summarize(cards, groups[name]))
    scores = {
        k: np.array([row["score"]["learner"] for row in rows])
        for k, rows in groups.items()
    }
    interaction = (scores["live"] - scores["after"]) - (
        scores["before-live"] - scores["before"]
    )
    ans.update(
        interaction_post_minus_pre_online_gain=paired_delta(interaction),
        matched={
            key: matched_subset(groups[a], groups[b])
            for key, a, b in [
                ("pre_online", "before", "before-live"),
                ("post_online", "after", "live"),
                ("practice_given_active", "before-live", "live"),
            ]
        },
        releases=[
            dict(id=c["id"], scores={k: int(v[i]) for k, v in scores.items()})
            for i, c in enumerate(cards)
        ],
    )
    _write(ROOT / "plasticity.json", ans)


def physical_coverage(row):
    offers = row["placements"]["delivered"]
    measured = [o["receive_line"] for o in offers if o.get("receive_line")]
    if not measured:
        return dict(measured=0)
    x = np.array([line["xyz"][0] for line in measured])
    ranges = {
        "receive_x_m": x,
        "receive_z_m": [line["xyz"][2] for line in measured],
        "projected_deep_z_m": [projected_height(line) for line in measured],
        "received_speed_mps": [np.linalg.norm(line["velocity"]) for line in measured],
        "near_table_bounce_y_m": [
            o["near_bounce"]["ball"][1] for o in offers if o.get("near_bounce")
        ],
    }
    return dict(
        measured=len(x),
        low_and_width=describe([row])["coverage"],
        left=int(sum(x < -0.10)),
        middle=int(sum(abs(x) <= 0.10)),
        right=int(sum(x > 0.10)),
        consecutive_x_change_over_20cm=int(sum(abs(np.diff(x)) > 0.20)),
        quantiles=[0, 0.10, 0.50, 0.90, 1],
        observed={
            k: np.quantile(v, [0, 0.1, 0.5, 0.9, 1]).tolist()
            for k, v in ranges.items()
            if len(v)
        },
    )


def replay_coverage(row, proof):
    coverage = physical_coverage(row)
    contacts = proof["contacts"]
    coverage["actual_paddle_contact_face"] = dict(Counter(c["face"] for c in contacts))
    coverage["legal_paddle_contact_face"] = dict(
        Counter(c["face"] for c in contacts if c["landed"])
    )
    return coverage


def records(source, design, deck="practice"):
    d = _read(source)
    plan = _read(design)[deck]
    for i, r in enumerate(d["rows"]):
        sc = r["score"]["learner"]
        if sc <= 67:
            continue
        card = d["cards"][i]
        if card != plan[i]:
            raise ValueError("Unassigned release")
        out = source.parent / f"{source.name.split('.')[0]}-game-{i + 1:03}-{sc}.json"
        if out.exists():
            verified = _read(out)
            if (
                verified["event_sha256"] == digest_json(r["events"])
                and verified["own"] == sc
                and verified["opponent"] == r["score"]["opponent"]
                and verified["launches"] == 1
                and verified["clearance"]["penetration_samples"] == 0
            ):
                if "actual_paddle_contact_face" not in verified.get(
                    "actual_shot_coverage", {}
                ):
                    verified["actual_shot_coverage"] = replay_coverage(r, verified)
                    _write(out, verified)
                continue
            raise ValueError("Existing replay refers to a different point")
        validate(card, r)
        # The live course can atomically advance during replay.
        issue = out.with_name(out.stem + "-source.json.gz")
        _write(
            issue,
            dict(
                ready=d["ready"],
                cards=[card],
                rows=[r],
                source_index=i,
                initial=r["memory"]["before"],
                assignment=_hash(design),
            ),
        )
        witness(issue, card["id"], out, False, 0)
        proof = _read(out)
        if proof["launches"] != 1 or proof["clearance"]["penetration_samples"]:
            raise ValueError("Record did not reproduce a single clear physical point")
        proof["actual_shot_coverage"] = replay_coverage(r, proof)
        _write(out, proof)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "stage", choices=("retention", "survey", "records", "plasticity")
    )
    parser.add_argument("--source", type=Path, default=ROOT / "live.json.gz")
    parser.add_argument("--design", type=Path, default=season.PLAN)
    parser.add_argument(
        "--deck", choices=("practice", "assessment"), default="practice"
    )
    a = parser.parse_args()
    if a.stage == "records":
        records(a.source, a.design, a.deck)
    else:
        {"retention": retention, "survey": survey, "plasticity": plasticity}[a.stage]()
