"""Compare every far ranking byte then time paired entire original broad points."""

import argparse
from pathlib import Path
from time import process_time
from unittest.mock import patch

import numpy as np

from . import tt243_full_table as game, tt253_bounce_screen as fast, tt253_native_bounce as native
from .tt4_transfer_trial import _hash, _read, _write
from .tt19_view_full_game import digest_json

ROOT = Path("artifacts/tt253_bounce_screen_speed")
PLAN = ROOT / "protocol.json"
SOURCE = game.ROOT / "full.json.gz"


def seal():
    d = _read(SOURCE)
    # First launch and first additional launch with real follow-on opponent work.
    i = next(i for i, r in enumerate(d["rows"]) if i and r["score"]["learner"] >= 1)
    p = dict(assessment=[d["cards"][j] for j in (0, i)], parent=_hash(SOURCE),
             method="Validate every ranked float and sorted order in veto mode on two complete native points. "
                    "Then run ordinary / compiled / compiled / ordinary without intrusive comparison. "
                    "Match inputs, every issued near command, physical placements, native events, planner decisions "
                    "and earned motor state. Report loop CPU in both orderings. This is an engineering comparison.")
    if PLAN.exists() and _read(PLAN) != p:
        raise ValueError("Different speed test")
    _write(PLAN, p)


def run(native_mode=False):
    p = _read(PLAN)
    stock = _read(SOURCE)
    if _hash(SOURCE) != p["parent"] or fast.kernel() is None:
        raise ValueError("Need original full-table tapes and compiled candidate")
    original = {c["id"]: r for c, r in zip(stock["cards"], stock["rows"], strict=True)}
    folder = ROOT / "native" if native_mode else ROOT
    folder.mkdir(exist_ok=True)
    reference = native.ORIGINAL if native_mode else fast.ORIGINAL
    accelerated = native.bounce if native_mode else fast.rank
    target = "native_bounce" if native_mode else "_rank"
    if native_mode and native.kernel() is None:
        raise ValueError("Missing compiled MuJoCo adapter")
    rows, summary = {}, {}
    counter = dict(calls=0, scores=0, numpy_cpu=0., compiled_cpu=0.)

    def audit(*args, **kwargs):
        t = process_time()
        x = reference(*args, **kwargs)
        mid = process_time()
        y = accelerated(*args, **kwargs)
        end = process_time()
        if (x is None) != (y is None) or x is not None and x.tobytes() != y.tobytes():
            raise ValueError("Different verification output on an actual opponent candidate")
        counter["calls"] += 1
        counter["scores"] += int(x is not None) if native_mode else len(x)
        counter["numpy_cpu"] += mid - t
        counter["compiled_cpu"] += end - mid
        return y

    for k, comparator in (("parity", audit), ("a1", reference), ("b1", accelerated),
                          ("b2", accelerated), ("a2", reference)):
        path = folder / (k + ".json.gz")
        args = argparse.Namespace(n=2, mode="frozen", deck="assessment", cap=game.CAP, feeds=game.FEEDS, resume=False)
        with patch.object(game.full, target, comparator):
            game.evaluate(args, game.SOURCE, PLAN, path)
        d = _read(path)
        checked = []
        for c, r in zip(d["cards"], d["rows"], strict=True):
            old = original[c["id"]]
            for key in ("actions", "events", "placements", "score", "memory", "searches"):
                if digest_json(r[key]) != digest_json(old[key]):
                    raise ValueError(f"Actual {key} changed on {c['id']}")
            checked.append(dict(id=c["id"], cpu=r["runtime_cpu_s"], actions=len(r["actions"]),
                                own=r["score"]["learner"], far=r["score"]["opponent"]))
        rows[k] = checked
        summary[k] = sum(r["cpu"] for r in checked)
        print(k, counter, checked, flush=True)
        _write(folder / "results.json", dict(complete=k == "a2", audit=counter, loop_cpu=summary, rows=rows,
                                          stock=_hash(SOURCE), assignment=_hash(PLAN)))


def verify_course():
    """Replay all twelve assigned live-learning points against their original action tapes."""
    from . import tt245_bounded_transfer as course

    archived = _read(course.ROOT / "active.json.gz")
    output = ROOT / "native" / "active.json.gz"
    args = argparse.Namespace(n=len(archived["cards"]), mode="live", deck="practice", cap=240,
                              feeds=game.FEEDS, resume=False)
    if native.kernel() is None:
        raise RuntimeError("Compiled MuJoCo adapter unavailable")
    with native.enabled():
        game.evaluate(args, course.SOURCES["active"], course.PLAN, output)
    actual = _read(output)
    if actual["cards"] != archived["cards"] or len(actual["rows"]) != len(actual["cards"]):
        raise ValueError("Incomplete assigned course")
    for a, b in zip(actual["rows"], archived["rows"], strict=True):
        for key in ("actions", "events", "score", "placements", "searches", "memory"):
            if a[key] != b[key]:
                raise ValueError(f"Different {key} on {a['shot']['id']}")
    with (np.load(course.short.weights(output)) as new,
          np.load(course.short.weights(course.ROOT / "active.json.gz")) as old):
        if set(new.files) != set(old.files) or any(
            new[k].dtype != old[k].dtype or new[k].shape != old[k].shape
            or new[k].tobytes() != old[k].tobytes() for k in new.files
        ):
            raise ValueError("Final online learning checkpoint differs")
    _write(output.with_name("course-check.json"), dict(
        identical_games=len(actual["cards"]), identical_controls=sum(len(r["actions"]) for r in actual["rows"]),
        original_cpu=sum(r["runtime_cpu_s"] for r in archived["rows"]),
        compiled_cpu=sum(r["runtime_cpu_s"] for r in actual["rows"]),
        final_bank=actual["rows"][-1]["memory"]["after"],
        original_tape=_hash(course.ROOT / "active.json.gz"), compiled_tape=_hash(output),
    ))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("seal", "run", "native", "course"))
    stage = p.parse_args().stage
    if stage == "seal":
        seal()
    elif stage == "course":
        verify_course()
    else:
        run(stage == "native")
