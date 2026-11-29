"""Measure both retained ability and ongoing learning with high-rate forward optics on a new deck."""

import argparse
from pathlib import Path

import numpy as np

from . import tt75_forward_install as sensor
from . import tt75_predictor_play as source
from . import tt119_short_experience as basic
from . import tt123_continual_transfer as standard
from .tt4_transfer_trial import _hash, _read, _write
from .tt80_course_report import matched_subset
from .tt111_course_report import paired_delta, summarize

ROOT = Path("artifacts/tt137_forward_plasticity")
PLAN = ROOT / "protocol.json"
PARENT = basic.trial.ROOT / "live.json.gz"


def seal():
    cards = _read(standard.PLAN)["assessment"]
    previous = source.ROOT / "fresh-dense.protocol.json"
    if {c["id"] for c in cards} & {c["id"] for c in _read(previous)["practice"]}:
        raise ValueError("Screen and application games intersect")
    d = dict(
        assessment=cards,
        stock=_hash(standard.PLAN),
        prior=_hash(PARENT),
        prior_weights=_hash(PARENT.with_suffix("").with_suffix(".npz")),
        screening=_hash(previous),
        screen8=_hash(source.ROOT / "fresh-screen8-summary.json"),
        rule="Advance only if the independent last 24 games of the TT75 fresh 32-course produce more actual own returns with dense forward optics than with standard optics, overall whole32 also improves, and on the last24 matched first offers at least as many ordinary misses are rescued as existing successes lost. First confirm native parity of the adapter with the qualified actor. At that point use the identical final motor bank from 288 standard practice games on all 24 distinct TT123 assessment releases. In the two new arms, freeze the motor memory or update normally throughout games in one chronological stream. Compare against the completed ordinary frozen and active counterparts. Separately quantify effects of state estimation, new updates, and their interaction. Count both sides' legal outcomes, all zeroes, matched arrivals and whole-loop cost. No choosing future opponent targets.",
    )
    ROOT.mkdir(exist_ok=True)
    if PLAN.exists() and _read(PLAN) != d:
        raise ValueError("Changed evaluation")
    _write(PLAN, d)


def eligible():
    design = _read(PLAN)
    expected = _read(source.ROOT / "fresh-dense.protocol.json")["practice"]
    rows = []
    for mode in ("stock", "dense"):
        d = _read(source.ROOT / ("fresh-" + mode + ".json.gz"))
        if len(d["rows"]) != 32 or d["cards"] != expected:
            raise ValueError("Screening course has not finished all 32 games")
        rows.append(d["rows"])
    first = matched_subset(
        *[
            [
                dict(
                    r,
                    placements=dict(
                        r["placements"], delivered=r["placements"]["delivered"][:1]
                    ),
                )
                for r in rr[8:]
            ]
            for rr in rows
        ]
    )
    sums = [sum(r["score"]["learner"] for r in rr) for rr in rows]
    last = [sum(r["score"]["learner"] for r in rr[8:]) for rr in rows]
    ok = (
        sums[1] > sums[0]
        and last[1] > last[0]
        and first["outcomes"].get("0_to_1", 0) >= first["outcomes"].get("1_to_0", 0)
    )
    if design["prior"] != _hash(PARENT):
        raise ValueError("Starting policy drift")
    return dict(ok=ok, all32=sums, last24=last, first_offers_last24=first)


def play(a):
    gate = eligible()
    if not gate["ok"]:
        raise ValueError("Independent screen failed")
    dest = ROOT / (a.stage + ".json.gz")
    a.resume = a.resume and dest.exists()
    a.mode = "live" if a.stage == "active" else "frozen"
    with sensor.install(basic.course.mpc, enabled=True):
        basic.evaluate(a, PARENT, PLAN, dest)


def report():
    cards = _read(PLAN)["assessment"]
    paths = dict(
        ordinary_fixed=standard.output("post288"),
        ordinary_active=standard.output("post288-active"),
        dense_fixed=ROOT / "fixed.json.gz",
        dense_active=ROOT / "active.json.gz",
    )
    groups = {}
    for k, p in paths.items():
        d = _read(p)
        if d["cards"] != cards or len(d["rows"]) != 24:
            raise ValueError("Incomplete assessment")
        groups[k] = d["rows"]
    v = {
        k: np.array([r["score"]["learner"] for r in rows]) for k, rows in groups.items()
    }
    change = {}
    for a, b in [
        ("ordinary_fixed", "dense_fixed"),
        ("ordinary_active", "dense_active"),
        ("dense_fixed", "dense_active"),
        ("ordinary_fixed", "ordinary_active"),
    ]:
        change[b + "_vs_" + a] = dict(
            delta=paired_delta(v[b] - v[a]),
            same_offers=matched_subset(groups[a], groups[b]),
        )
    interaction = (v["dense_active"] - v["dense_fixed"]) - (
        v["ordinary_active"] - v["ordinary_fixed"]
    )
    _write(
        ROOT / "results.json",
        dict(
            gate=eligible(),
            groups={k: summarize(cards, r) for k, r in groups.items()},
            comparisons=change,
            interaction=paired_delta(interaction),
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("plan", "fixed", "active", "gate", "report"))
    p.add_argument("--feeds", type=Path, default=Path("/tmp/tt25-rallies.json"))
    p.add_argument("--resume", action="store_true")
    p.set_defaults(deck="assessment", n=24, cap=240)
    a = p.parse_args()
    if a.stage == "plan":
        seal()
    elif a.stage == "gate":
        print(eligible(), flush=True)
    elif a.stage == "report":
        report()
    else:
        play(a)
