"""Compare complete games played from competing starting memories on the same launches."""

import argparse

import numpy as np

from . import tt116_validate_memory as trial
from .tt4_transfer_trial import _read, _write
from .tt80_course_report import matched_subset
from .tt111_course_report import paired_delta, summarize


def report(n):
    plan = _read(trial.PLAN)
    cards = plan["practice"][:n]
    inputs = dict(
        rolling=(trial.parent.ROOT / "live.json.gz", 36),
        adaptive=(trial.ROOT / "adaptive.json.gz", 0),
    )
    if n == 24:
        inputs["fixed"] = (trial.ROOT / "fixed.json.gz", 0)
    rows = {}
    for name, (path, offset) in inputs.items():
        d = _read(path)
        rows[name] = d["rows"][offset : offset + n]
        if len(rows[name]) != n or d["cards"][offset : offset + n] != cards:
            raise ValueError(f"{name} has incomplete or mismatched assignments")
    scores = {
        k: np.array([r["score"]["learner"] for r in games]) for k, games in rows.items()
    }
    blocks = []
    for i in range(0, n, trial.BLOCK):
        games = rows["adaptive"][i : i + trial.BLOCK]
        choices = [r["validation"]["selected"] for r in games]
        points = scores["adaptive"][i : i + trial.BLOCK]
        promoted = trial.choose_challenger(points, choices)
        if (
            choices != plan["choices"][i : i + trial.BLOCK]
            or games[-1]["validation"]["promoted"] != bool(promoted)
            or any(r["validation"]["promoted"] is not None for r in games[:-1])
        ):
            raise ValueError("Memory selection differs from the preassigned rule")
        selected = np.asarray(choices)
        blocks.append(
            dict(
                first_game=i + 1,
                incumbent_own=int(points[selected == 0].sum()),
                challenger_own=int(points[selected == 1].sum()),
                promoted=bool(promoted),
            )
        )
    if "fixed" in rows:
        starts = [r["validation"]["start"] for r in rows["fixed"]]
        if any(start != starts[0] for start in starts):
            raise ValueError("Control changed its starting memory")
    comparison = {}
    for name, s in scores.items():
        for previous in list(scores)[: list(scores).index(name)]:
            comparison[f"{name}_minus_{previous}"] = dict(
                change=paired_delta(s - scores[previous]),
                shared_incoming=matched_subset(rows[previous], rows[name]),
            )
    _write(
        trial.ROOT / f"matched-{n}.json",
        dict(
            n=n,
            groups={k: summarize(cards, r) for k, r in rows.items()},
            comparisons=comparison,
            selection=blocks,
            releases=[
                dict(id=c["id"], scores={k: int(s[i]) for k, s in scores.items()})
                for i, c in enumerate(cards)
            ],
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("n", type=int, choices=(24, 48, 72, 96))
    report(p.parse_args().n)
