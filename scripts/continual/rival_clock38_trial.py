"""CL2038. Reissue unchanged court snapshots with one rotating waiting target."""
from pathlib import Path
from types import SimpleNamespace
import sys

import numpy as np

from . import rival_pressure_aim as aim, rival_floor_live as player
from . import rival_reversal_trial as archive, rival_patch_trial as patch
from .rival_clock38_history import arm, ROOT, SOURCE, LOCK, FINAL, pins, checked, save

PRACTICE = ROOT/"practice.json.gz"
SPEC = ROOT/"PRACTICE.md"
BASE = player.pressure.base


class Preparation(BASE.Turn):
    """Use the same clock for the active and shadow stock preparations."""
    def schedule(self, role, times, change):
        for movement in (self, self.older):
            if movement is None:
                continue
            base = movement.posture
            def target(turn=movement, posture=base):
                return posture()+arm.shift(times, turn.t-1, role, change, turn.step)
            movement.posture = target


class Drive:
    """The original pressure and rim laws, fed only live public joint signals."""
    def __init__(self, models, motion, q, last_q, f, ordinary, obs):
        self.ordinary, self.obs = ordinary, obs
        bank = SimpleNamespace(limits=motion.limits)
        base = SimpleNamespace(player=SimpleNamespace(bank=bank))
        a = self.actor = player.Controller(base, *models)
        a.move, a.current, a.replacement = motion, {}, None
        a.q, a.previous_q = q, last_q
        a.cue(0, motion.ref, f)

    def __call__(self, k, q, ref):
        if k >= 46:
            return np.zeros(5)
        a = self.actor
        a.packet = self.obs[k][1] if k < len(self.obs) and k <= 8 else None
        a.q, a.ref = q, ref
        return a.command(k, self.ordinary[k])


def load(files):
    files.update({Path(__file__), Path(arm.__file__), SPEC, aim.PRACTICE, *patch.base.TRAIN})
    files.update(Path(m.__file__) for m in (aim, aim.policy, aim.policy.motor, aim.policy.motor.motion,
                  patch, patch.base, archive, BASE, BASE.prior.low.wide))
    with np.load(aim.PRACTICE) as z:
        bank = aim.train(z)
    return (BASE.library(files, "settle"), bank, "learned"), player.library(files)


def one(match, court, models, bank, row, case, policy):
    (_, begin, state), point, cue, meta, _ = case
    at, trial = meta["start"], meta["trial"]
    target = np.array(meta["r"]["choice"]["f"])
    obs, actions = point["obs"], point["actions"]
    home = np.array(obs[0][3][:5])
    ordinary = match.prior.replay(bank, target, meta["r"]["revision"], home, court.limits)
    n = match.check_start(point, meta, cue)
    assert n > 4
    recorded = np.asarray(actions[at:cue+n])[:, :5]
    initial = (models[0][0], home, obs[at][3], actions[at-1], court.limits, trial["guess"], "settle")
    if policy is None:
        moves = {str(i): ("carry", change) for i, change in enumerate(arm.proposals())}
        stock = "0"
    else:
        moves = dict(stock=("carry", np.zeros(3)), **{r: (r, policy) for r in arm.ROLES})
        stock = "stock"
    mapping, seen, results = {}, {}, {}
    for label, (role, change) in moves.items():
        movement = Preparation(*initial)
        assert not movement.idle and not movement.tall
        if change.any():
            movement.schedule(role, row["schedule"][role], change)
        pre = np.array([movement.prepare(o[0], o[1]) for o in obs[at:cue]])
        # A first packet coincident with cue enters the original cue controller directly.
        expected = row["first"] if row["first"] < cue-at else None
        assert movement.credit == row["payment"] and movement.first == expected, row["index"]
        key = (pre.tobytes(), movement.older.ref.tobytes() if movement.older else None)
        mapping[label] = seen.setdefault(key, label)
        if mapping[label] != label:
            continue
        saved, reason, q = court.advance(begin, state, pre)
        if reason:
            assert label != stock
            results[label] = dict(reason=reason, grades=[])
            continue
        np.testing.assert_allclose(saved["ref"][:5], movement.ref, rtol=0., atol=1.e-8)
        drive = Drive(models, movement, q[-1], q[-2], target, ordinary, obs[cue:cue+9])
        res = court.run(saved, {"a": drive})["a"]
        grade = res["grades"][0]
        if label == stock:
            assert (grade["hit"], grade["win"]) == (row["touch"], row["win"]), row["index"]
            assert drive.actor.branch == trial["branch"]
            steps = min(n, len(res["q"]))
            expected = recorded[:len(pre)+steps]
            np.testing.assert_allclose(np.vstack([pre, res["tape"][:steps]]), expected, rtol=0., atol=1.e-8)
            np.testing.assert_allclose(np.vstack([q[:-1], res["q"][:steps]]),
                                       [o[2][:5] for o in obs[at:cue+steps]], rtol=0., atol=1.e-7)
            row.update(consumed=len(expected), issued=len(recorded))
        guard = patch.guard(court, saved, res)
        if policy is None:
            results[label] = dict(reason=guard["reason"], grades=[g["win"] for g in res["grades"]])
        else:
            results[label] = dict(**res, pre=pre.tolist(), poses=np.asarray(q).tolist(),
                                  branch=drive.actor.branch, reason=guard["reason"])
    if policy is None:
        return dict(index=row["index"], results={k: results[v] for k, v in mapping.items()})
    return dict(index=row["index"], results=results, mapping=mapping, consumed=row["consumed"],
                issued=row["issued"])


def compare(match, court, files, panel, policy):
    records = checked(ROOT/f"history-{panel}.json", files)["rows"]
    index = {tuple(r["index"]): r for r in records}
    models = load(files)
    bank = (*patch.base.bank(), None)
    files.update(Path(m.__file__) for m in (match, match.history, match.witness, match.prior,
                  match.prior.ordinary, match.prior.source))
    rows, skipped = [], []
    for case in archive.cases(match, SOURCE[panel], panel, files):
        _, p, t, m, _ = case
        if not m["j"]:
            continue
        row = index.pop((m["i"], m["p"], m["j"]))
        trial = m["trial"]
        movement = Preparation(models[0][0], p["obs"][0][3], p["obs"][m["start"]][3],
                               p["actions"][m["start"]-1], court.limits, trial["guess"], "settle")
        assert (movement.idle, movement.early_high) == ("branch" not in trial, trial["high"])
        if movement.idle or movement.tall:
            skipped.append(row["index"])
            continue
        result = one(match, court, models, bank, row, case, policy)
        rows.append(result)
        if len(rows) <= 3 or len(rows)%5 == 0:
            print(panel, len(rows), result["index"], len(result["results"]), round(match.env.cpu(), 2),
                  flush=True)
    assert not index
    return rows, skipped


def select(rows, exclude=None):
    scores = np.zeros(len(arm.proposals()))
    for r in rows:
        if r["index"][0] == exclude:
            continue
        for i, item in enumerate(r["results"].values()):
            if item["reason"]:
                scores[i] = -np.inf
                continue
            stock = r["results"]["0"]["grades"]
            g = item["grades"]
            scores[i] += 4*g[0]+2*all(g)+sum(g)
            scores[i] -= 5*((stock[0] and not g[0])+(all(stock) and not all(g)))
    return int(np.lexsort((np.arange(len(scores)), np.linalg.norm(arm.proposals(), axis=1), -scores))[0])


def summary(rows):
    chosen = select(rows)
    def entry(r, k):
        g = r["results"][str(k)]
        return [int(g["grades"][0]), int(all(g["grades"]))] if not g["reason"] else [0, 0]
    hold = [select(rows, r["index"][0]) for r in rows]
    stats = {str(i): dict(scores=np.sum([entry(r, i) for r in rows], axis=0).tolist(),
             faults=sum(bool(r["results"][str(i)]["reason"]) for r in rows))
             for i in range(len(arm.proposals()))}
    cross = np.sum([entry(r, i) for r, i in zip(rows, hold, strict=True)], axis=0)
    return dict(chosen=chosen, direction=arm.proposals()[chosen].tolist(), each=stats,
                without=cross.tolist(), held=hold)


def run(panel):
    from . import rival_symmetry_match as match
    sys.setrecursionlimit(7800)
    files = set()
    policy = None
    if panel == "practice":
        path = PRACTICE
        panel = "earlier"
    else:
        chosen = checked(LOCK, files)
        assert chosen["chosen"]
        policy = np.array(chosen["direction"])
        if panel == "carry":
            checked(FINAL, files)
        path = ROOT/f"{panel}.json.gz"
    assert not path.exists()
    with match.native(files) as court:
        rows, skipped = compare(match, court, files, panel, policy)
        match.store(path, files, rows=rows, skipped=skipped, checks=court.checks)
    if policy is None:
        acquired = summary(rows)
        save(LOCK, dict(**acquired, pins=pins([PRACTICE, Path(__file__), SPEC, Path(arm.__file__)])))
        print(acquired)


if __name__ == "__main__":
    run(sys.argv[1])
