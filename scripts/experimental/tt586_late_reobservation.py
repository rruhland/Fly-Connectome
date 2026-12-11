"""Measure whether direct correction still has authority after a second optical observation."""
from argparse import ArgumentParser
from pathlib import Path
from unittest.mock import patch

from . import tt583_neighboring_arrivals as intake
from .tt4_transfer_trial import _hash, _read, _write

ROOT = Path("artifacts/tt586_late_reobservation")
PLAN = ROOT / "protocol.json"
DELAY = 6
MODES = (0, 1, 2, 4)


def seal():
    ROOT.mkdir(parents=True, exist_ok=True)
    if PLAN.exists():
        return _read(PLAN)
    rows = intake.check()["families"]
    plan = dict(cases=rows, delay_clocks=DELAY, modes=MODES,
                source=_hash(Path(__file__)), original=_hash(intake.PLAN),
                intent="Repeat all eight earlier repairable misses and four paid controls, allowing six identical TT553 clocks "
                       "after the ordinary cue. Use the same original public body projector in both timing conditions. "
                       "Base joint feedback remains active during the wait. All receive the same offered current ball. "
                       "Advance if delayed action can repair at least three distinct misses across both widths, "
                       "with an opponent physically answering in both widths. This is motor authority only.")
    _write(PLAN, plan)
    return plan


class Delay:
    def __init__(self, motor):
        self.motor = motor
        self.elapsed = 0

    def __call__(self, unused, x, q, ref, stride, lo, hi, u, previous):
        self.elapsed += 1
        if self.elapsed <= DELAY:
            return u
        return self.motor(unused, x, q, ref, stride, lo, hi, u, previous)


def run(core):
    plan = seal()
    if plan["source"] != _hash(Path(__file__)):
        raise ValueError("Sealed method changed")
    arena = intake.A
    training = intake.expanded.T
    old = _read(arena.skill.MODEL)
    arena.S.C.worker([core])
    for i, case in enumerate(plan["cases"]):
        path = ROOT / f"case-{i:02d}.json.gz"
        if path.exists():
            continue
        with patch.object(arena.S.M.C.core, "draw", arena.DRAW), arena.S.C.NEAR.local.partner.enabled([]):
            snap = arena.snapshot(case)
            baseline = arena.branch(case, "zero", None, {}, snap)
            archived = intake.archive(case, 0)
            for key in ("target", "public_suffix", "actual_suffix", "events", "placements"):
                if baseline[key] != archived[key]:
                    raise ValueError(f"Original receive changed on {key}")
            options = {}
            for mode in MODES[1:]:
                law = Delay(training.Motor(snap, training.INTENTS[mode], old))
                with patch.object(arena.skill, "direct", law):
                    trial = arena.branch(case, "paired", None, {"paired": None}, snap)
                if trial["actual_suffix"][:DELAY] != baseline["actual_suffix"][:DELAY]:
                    raise ValueError("Action changed before the second observation")
                if trial["public_suffix"][:DELAY+1] != baseline["public_suffix"][:DELAY+1]:
                    # 'change' describes this step's outgoing action, after acquiring the image.
                    for a,b in zip(trial["public_suffix"][:DELAY+1], baseline["public_suffix"][:DELAY+1], strict=True):
                        if any(a[k] != b[k] for k in ("t", "x", "q", "ref")):
                            raise ValueError("Second observation already depended on the choice")
                if trial["target"]["incoming"] != archived["target"]["incoming"]:
                    raise ValueError("Current incoming flight changed")
                options[mode] = dict(early=intake.archive(case, mode)["target"], late=trial)
            _write(path, dict(id=case["id"], width=case["width"], reference=baseline["target"],
                              public_prefix=baseline["public_suffix"][:DELAY+1], actions=baseline["actual_suffix"][:DELAY],
                              options=options, protocol=_hash(PLAN)))
            print(i, case["id"], baseline["target"]["legal"], [v["late"]["target"]["legal"] for v in options.values()], flush=True)


def report():
    cases = [_read(ROOT / f"case-{i:02d}.json.gz") for i in range(len(seal()["cases"]))]
    result = {}
    for tag in ("early", "late"):
        repaired = []
        for row in cases:
            if row["reference"]["legal"]:
                continue
            targets = [r["early"] if tag == "early" else r["late"]["target"] for r in row["options"].values()]
            if any(t["legal"] for t in targets):
                repaired.append(dict(id=row["id"], width=row["width"], answered=any(t["powered"] for t in targets),
                                     following=any(t["next_legal"] for t in targets)))
        result[tag] = repaired
    out = dict(repairs=result, cases=len(cases), controls=sum(row["reference"]["legal"] for row in cases),
               advance=len(result["late"])>=3 and len({r["width"] for r in result["late"] if r["answered"]})==2)
    _write(ROOT / "authority.json", out)
    print(out)


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("mode", choices=("seal", "run", "report"))
    cli.add_argument("--core", type=int, default=1)
    args = cli.parse_args()
    run(args.core) if args.mode == "run" else globals()[args.mode]()
