"""CL2055. Ordinary withdrawals under actual public revisions without injected errors."""
from pathlib import Path
import sys

import numpy as np

from . import rival_restore55_live as live
from . import rival_restore55_data as source
from . import rival_patch_trial as patch
from .rival_restore55_data import body, ROOT, checked

PROTOCOL = ROOT/"NATURAL.md"
PATHS = {k: ROOT/f"natural-{k}.json.gz" for k in ("earlier", "next")}
PEOPLE = ("carry", "reset")


class Practice:
    def __init__(self, files):
        paired, self.past, prior = source.models(files)
        self.models = dict(paired=paired.read(), prior=prior.read(), direct=self.past.read())
        self.game = None
        self.sequential = {"carry": body.Memory(self.past)}

    def begin(self, i):
        if i != self.game:
            self.sequential["reset"] = body.Memory(self.past)
            self.game = i

    def bank(self, role):
        if role in PEOPLE:
            return dict(self.models, direct=self.sequential[role].read())
        return self.models

    def update(self, results, initial, limits, clock):
        # Only completed, visible reads up to a public deadline. No contact labels.
        for name, memory in self.sequential.items():
            res = results[name]
            n = min(len(res["q"]), clock-2)
            r = source.refs(initial, np.array(res["tape"][:n-1]), limits)
            data = body.observations(res["q"][:n], r, limits[0])
            res["before"] = memory.count
            res["added"] = len(data[0])
            memory.update(data)


class Ordinary:
    def __init__(self, memory, motion, f, role, packet, limits, branch, gain, length):
        self.drive = motion
        kind = branch if role == "stock" else "wait"
        self.plan = patch.player.Return(memory, f, packet[0][3], limits, kind, "stock", gain, length)
        self.packet = packet

    def __call__(self, k, q, ref):
        if k >= 46:
            return np.zeros(5)
        u = self.plan.issue(self.packet[k][1] if k in (0, 4) else None)
        if self.drive is None:
            return u
        return self.drive.command(q, ref, u)


def paths(files):
    model = patch.player
    files.update([Path(__file__), PROTOCOL, Path(model.motor.ramp.__code__.co_filename),
                  *patch.base.TRAIN, *(Path(m.__file__) for m in
                (model, model.motor, model.revision, model.revision.cam, model.revision.flight,
                 patch, patch.base, source, source.archive, body, live))])


def launch(match, court, memory, practice, case):
    (_, _, state), p, cue, meta, _ = case
    index = [meta["i"], meta["p"], meta["j"]]
    trial = meta["trial"] or {}
    branch = trial.get("branch", "wait") if meta["j"] else "opening"
    award = p["placements"]["delivered"][meta["j"]]
    row = dict(index=index, branch=branch, legal=award["near_landed"], hit=bool(award["near_contact"]))
    if not patch.player.eligible(branch, trial.get("trigger")):
        return row
    practice.begin(meta["i"])
    n = match.check_start(p, meta, cue)
    assert n > 4
    obs = p["obs"]
    memory.home = np.array(obs[0][3][:5])
    previous = np.array(obs[cue-1][2][:5])
    np.testing.assert_allclose(state["prev"][:5], previous, rtol=0., atol=1.e-8)
    f = np.array(meta["r"]["choice"]["f"])
    rev = meta["r"]["revision"]
    length = 0
    for read in reversed(obs[:cue+1]):
        if read[1] is None or read[1][4] >= -.85:
            break
        length += 1
    assert rev["length"] == length
    initial = state["ref"][:5]
    actors = {}
    for role in live.ROLES:
        # Opening behavior is retained, with one native reissue common to all arms.
        if branch == "opening" and role != "stock":
            continue
        motor = None if role == "stock" else live.Restore(
            role, practice.bank(role), court.limits, memory.home, previous)
        actors[role] = Ordinary(memory, motor, f, role, obs[cue:cue+5], court.limits,
                                branch, rev["gain"], length)
    results = court.run(state, actors)
    stock = results["stock"]
    g = stock["grades"][0]
    assert (g["hit"], g["win"]) == (row["hit"], row["legal"]), index
    used = min(n, len(stock["q"]))
    np.testing.assert_allclose(stock["q"][:used], [o[2][:5] for o in obs[cue:cue+used]],
                               rtol=0., atol=1.e-7, err_msg=str(index))
    np.testing.assert_allclose(stock["tape"][:used], np.asarray(p["actions"][cue:cue+used])[:, :5],
                               rtol=0., atol=1.e-8, err_msg=str(index))
    for res in results.values():
        res["guard"] = patch.guard(court, state, res)
        res["q"] = res["q"][:47]
    if branch != "opening":
        practice.update(results, initial, court.limits, source.timeline(f))
    return dict(**row, matched=used, results=results, revised=rev["changed"],
                gap=(memory.home-initial).tolist())


def run(panel):
    from . import rival_symmetry_match as match
    sys.setrecursionlimit(7800)
    files = {Path(match.__file__), Path(match.witness.__file__)}
    paths(files)
    if panel == "next":
        checked(PATHS["earlier"], files)
    practice = Practice(files)
    memory = source.archive.Ordinary()
    rows = []
    with match.native(files) as court:
        for case in source.archive.cases(match, source.ARCHIVE, panel, files):
            row = launch(match, court, memory, practice, case)
            rows.append(row)
            if len(rows) in (1, 3) or len(rows)%25 == 0:
                print(panel, len(rows), court.checks, round(match.env.cpu(), 2), flush=True)
        # Include every point with an offer, including replacement serves.
        assert {r["index"][0] for r in rows if r["branch"] == "opening"} == set(range(24))
        match.store(PATHS[panel], files, rows=rows, checks=court.checks)


if __name__ == "__main__":
    run(sys.argv[1])
