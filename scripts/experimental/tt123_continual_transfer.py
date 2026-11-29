"""Measure independent transfer across a chronological practice lineage with identical fresh starts."""

import argparse
from pathlib import Path

from . import tt119_short_experience as probe
from .tt4_transfer_trial import _hash, _read, _write
from .tt66_memory_report import compare
from .tt80_course_report import matched_subset
from .tt111_course_report import summarize

ROOT = Path("artifacts/tt123_continual_transfer")
PLAN = ROOT / "protocol.json"
SOURCES = {
    "pre96": probe.trial.prior.CARRY,
    "post96": probe.trial.LAST,
    "post288": probe.trial.ROOT / "live-192.json.gz",
    "post288-active": probe.trial.ROOT / "live-192.json.gz",
}


def plan():
    cards = _read(probe.PLAN)["assessment"]
    practice = _read(probe.trial.PLAN)
    releases = {c["id"] for c in cards}
    if (
        len(releases) != 24
        or releases & set(practice["exclude"])
        or releases & {c["id"] for c in practice["practice"]}
    ):
        raise ValueError("Release overlap with previous practice")
    ROOT.mkdir(exist_ok=True)
    data = dict(
        assessment=cards,
        source_course=_hash(probe.trial.PLAN),
        short_course=_hash(probe.PLAN),
        rule="Evaluate the original bank, the bank following 96 practice games, and the bank following another 192 games. All three freeze learning for the same 24 previously unused measured releases and independent per-reception draws. Then play the final checkpoint with learning active on those identical games. Include every terminal score and matched incoming. The original control can be shared with the independently fixed short-rally study. This tests transfer on another course from one practice lineage. It does not establish the variance across independent training runs.",
    )
    if PLAN.exists() and data != _read(PLAN):
        raise ValueError("Changed retention course")
    _write(PLAN, data)


def output(name):
    if name == "pre96":
        return probe.ROOT / "assessment-original.json.gz"
    return ROOT / f"{name}.json.gz"


def run(args):
    d = _read(PLAN)
    if d["assessment"] != _read(probe.PLAN)["assessment"]:
        raise ValueError("Shared assessment differs")
    if args.phase == "pre96":
        args.condition = "original"
        probe.run(args)
        return
    path = SOURCES[args.phase]
    meta = _read(path)
    practice = probe.trial.prior.PLAN if args.phase == "post96" else probe.trial.PLAN
    if (
        len(meta["rows"]) != len(_read(practice)["practice"])
        or meta["cards"] != _read(practice)["practice"]
    ):
        raise ValueError("Incomplete practice checkpoint")
    args.mode = "live" if args.phase == "post288-active" else "frozen"
    probe.evaluate(args, path, PLAN, output(args.phase))


def report():
    files = {k: output(k) for k in SOURCES}
    result = compare(files, 24)
    expected = _read(PLAN)["assessment"]
    groups = {}
    for k, path in files.items():
        doc = _read(path)
        if doc["cards"] != expected or len(doc["rows"]) != 24:
            raise ValueError("Incorrect retention assignment")
        groups[k] = doc["rows"]
        result["groups"][k].update(summarize(expected, groups[k]))
        previous = groups[k][0]["memory"]["before"]
        for row in groups[k]:
            if row["memory"]["before"] != previous or (
                k != "post288-active" and row["memory"]["after"] != previous
            ):
                raise ValueError("Unexpected carry or frozen update")
            previous = row["memory"]["after"]
    result["shared_incoming"] = {
        f"{b}_versus_{a}": matched_subset(groups[a], groups[b])
        for a, b in [
            ("pre96", "post96"),
            ("post96", "post288"),
            ("post288", "post288-active"),
        ]
    }
    result["scores"] = [
        dict(
            id=c["id"], scores={k: g[i]["score"]["learner"] for k, g in groups.items()}
        )
        for i, c in enumerate(expected)
    ]
    _write(ROOT / "retention.json", result)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("phase", choices=("plan", "report", *SOURCES))
    p.add_argument("--feeds", type=Path, default=Path("/tmp/tt25-rallies.json"))
    p.add_argument("--resume", action="store_true")
    p.set_defaults(mode="frozen", deck="assessment", n=24, cap=240)
    a = p.parse_args()
    if a.phase == "plan":
        plan()
    elif a.phase == "report":
        report()
    else:
        run(a)
