"""CL2055. Public streaming control under imposed mistakes on archived arrivals."""
from pathlib import Path
import sys

import numpy as np

from . import rival_restore55_data as source
from . import rival_patch_trial as patch
from .rival_restore55_data import ROOT, body, checked, pins, save

SPEC = ROOT/"ASSAY.md"
PILOT = ROOT/"pilot.json.gz"
LOCK = ROOT/"lock.json"
NEXT = ROOT/"next.json.gz"
ERRORS = ("offset", "timing")
ROLES = ("stock", "clean", *(f"{e}_{r}" for e in ERRORS for r in body.ROLES))


def impulses(panel, index):
    rng = np.random.default_rng([205502, int(panel == "next"), *index])
    direction = rng.uniform(-1., 1., 5)
    direction /= abs(direction).max()
    pulse = np.array([[.5, 1., 1., 1., 1., .5], [.6, 1., .6, -.6, -1., -.6]])
    return (pulse*np.array([.12, .16])[:, None])[:, :, None]*direction


class Stream:
    """The caller provides only the current demonstration read to the controller."""
    def __init__(self, controller, tape, target, meeting, impulse):
        self.controller = controller
        self.tape = tape
        self.target = target
        self.begin = meeting-18
        self.end = min(meeting+2, len(target))
        self.impulse = impulse

    def __call__(self, k, q, ref):
        if k >= 46:
            return np.zeros(5)
        u = self.tape[k]
        if k >= self.end:
            return u
        i = k-self.begin
        if i < 0:
            forced = u
        elif i < 6:
            forced = np.clip(u+self.impulse[i], -.8, .8)
        else:
            forced = None
        if self.controller.role in ("blind", "rates", "open", "catch"):
            return self.controller.step(None, ref, u, applied=forced)
        return self.controller.step(q, ref, u, self.target[k], applied=forced)


class Learners:
    """Independent changes to memory, made only after each physical response."""
    def __init__(self, files):
        paired, direct, prior = source.models(files)
        self.prior = paired
        self.fixed = dict(frozen=paired.read(), prior=prior.read(), direct=direct.read())
        self.current = {(e, "carry"): body.Memory(paired) for e in ERRORS}
        self.game = None

    def begin(self, game):
        if self.game != game:
            for e in ERRORS:
                self.current[e, "reset"] = body.Memory(self.prior)
            self.game = game

    def model(self, e, role):
        if (e, role) in self.current:
            return self.current[e, role].read()
        return self.fixed.get(role, self.fixed["frozen"])

    def learn(self, results, tape, target, meeting, limits, initial):
        for (e, role), memory in self.current.items():
            r = results[f"{e}_{role}"]
            n = min(meeting-2, len(target), len(r["q"]))
            def trajectory(pos, actions):
                ref = source.refs(initial, np.asarray(actions[:n-1]), limits)
                return body.observations(pos[:n], ref, limits[0])
            diff = body.difference(trajectory(target, tape), trajectory(r["q"], r["tape"]))
            memory.update(diff)
            r.update(added=len(diff[0]))


def play(match, court, bank, panel, item):
    row, state, tape, obs = item
    bank.begin(row["index"][0])
    initial = state["ref"][:5]
    target = np.array([o[2][:5] for o in obs])
    t = row["meeting"]
    options = dict(stock=match.env.fixed(tape))
    def actor(role, e, error):
        drive = body.Feedback(bank.model(e, role), court.limits, initial, role)
        return Stream(drive, tape, target, t, error)
    options["clean"] = actor("frozen", None, np.zeros((6, 5)))
    for e, error in zip(ERRORS, impulses(panel, row["index"]), strict=True):
        for role in body.ROLES:
            options[f"{e}_{role}"] = actor(role, e, error)
    assert tuple(options) == ROLES
    heights = (0., -1., 1.) if panel == "next" else (0.,)
    results = court.run(state, options, heights=heights)
    used = source.check(row, results["stock"], obs, tape)
    for role, res in results.items():
        if panel == "next":
            res["guard"] = patch.guard(court, state, res)
        if role != "stock":
            res["count"] = options[role].controller.readout.count
        res["q"] = res["q"][:47]
    bank.learn(results, tape, target, t, court.limits, initial)
    return dict(**row, length=len(target), matched=used, results=results)


def run(panel):
    from . import rival_symmetry_match as match
    sys.setrecursionlimit(7800)
    files = {SPEC, Path(__file__), Path(patch.__file__)}
    if panel == "earlier":
        dest = PILOT
    elif panel == "next":
        dest = NEXT
        assert checked(LOCK, files)["transfer"]
    else:
        raise ValueError(panel)
    bank = Learners(files)
    items = list(source.frames(match, panel, files))
    if panel == "earlier":
        _, remaining = source.choose(items, 16)
        items, _ = source.choose(remaining, 8)
    rows = []
    with match.native(files) as court:
        for item in items:
            rows.append(play(match, court, bank, panel, item))
            if len(rows) in (1, 3) or len(rows)%6 == 0:
                print(panel, len(rows), round(match.env.cpu(), 2), flush=True)
        match.store(dest, files, rows=rows, checks=court.checks)


if __name__ == "__main__":
    run(sys.argv[1])
