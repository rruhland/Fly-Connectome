"""Learn which camera/body differences predict a change in the required joint correction."""
from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from . import tt487_teacher_residual as base
from . import tt491_motor_filter as previous
from .tt4_transfer_trial import _hash, _read, _write

ROOT = Path("artifacts/tt492_learned_distance")
PLAN = ROOT / "protocol.json"
MODEL = ROOT / "projection.npy"


def protocol():
    ROOT.mkdir(exist_ok=True)
    if PLAN.exists():
        data = _read(PLAN)
        if any(_hash(Path(f)) != h for f, h in data["pins"].items()):
            raise ValueError("Changed data, opponent, evaluation or experiment")
        return data
    source = previous.seal()
    if list(previous.ROOT.glob("held-*.json.gz")):
        raise ValueError("TT491 opened these physical assessment starts")
    files = [Path(__file__), base.PLAN, base.ROOT/"residual.npz", previous.PLAN,
             Path(base.local.partner.__file__), previous.ROOT/"model.json"]
    files.extend(previous.ROOT/f"pred-{i:02d}.npz" for i in range(12))
    data = dict(pins={str(f):_hash(f) for f in files}, held=source["held"], shots=source["shots"],
                method="Change only the distance used to retrieve past public sensor/body examples. "
                "Estimate local correction slopes from training releases only. Use equal active samples per release. "
                "Credit sensitivity across five output joints, preserving half the original squared distance. "
                "Compare both actors' feasible commands on the same frames of excluded full teacher releases. "
                "Advance if mean release-wise active RMS improves by 2% and inactive RMS increases by at most .01. "
                "If so play both complete policies on all 16 unopened TT491 native starts. "
                "No teacher, referee, planning or privileged state at inference.",
                inspiration="https://arxiv.org/abs/2006.03550")
    _write(PLAN,data)
    return data


def matrix(keys, targets, releases):
    # Equal release contribution avoids letting the longest lesson decide the metric.
    tree = cKDTree(keys)
    slopes = []
    rng = np.random.default_rng(492)
    for r in np.unique(releases):
        valid = np.flatnonzero((releases == r) & (abs(targets).max(axis=1) > .015))
        centers = rng.choice(valid, min(320, len(valid)), replace=False)
        indices = tree.query(keys[centers], k=80, eps=.05)[1]
        local = []
        for ns in indices:
            x = keys[ns] - keys[ns].mean(axis=0)
            y = targets[ns] - targets[ns].mean(axis=0)
            gram = x.T @ x
            gram.flat[::len(gram)+1] += 80*.035
            jacobian = np.linalg.solve(gram, x.T @ y)
            local.append(jacobian @ jacobian.T)
        slopes.append(np.mean(local,axis=0))
    cov = np.mean(slopes, axis=0)
    dim = len(cov)
    metric = .5*np.eye(dim) + (.5*dim/np.trace(cov))*cov
    return np.linalg.cholesky(metric)


class Index:
    def __init__(self, keys, projection):
        self.projection = projection
        self.tree = cKDTree(keys @ projection)

    def query(self, key, **kw):
        return self.tree.query(key @ self.projection, **kw)


@lru_cache(maxsize=1)
def deployed():
    _, keys, targets = base.bank()
    return Index(keys, np.load(MODEL)), keys, targets


class Player(base.Player):
    def __init__(self, role):
        super().__init__("raw")
        self.correct = True
        self.tree, self.keys, self.targets = deployed()


def grade():
    protocol()
    base.source.motor.worker([3])
    _, _, stride, lo, hi = base.source.motor.WORLD[0][1]
    _, keys, targets = base.bank()
    counts = [r["clocks"] for r in _read(base.ROOT/"training.json")["rows"]]
    releases = np.repeat(np.arange(len(counts)), counts)
    rows = []
    for group in previous.FOLDS:
        train = ~np.isin(releases, group)
        actor = base.Player("raw")
        actor.keys, actor.targets = keys[train], targets[train]
        projection = matrix(actor.keys, actor.targets, releases[train])
        actor.tree = Index(actor.keys, projection)
        for i in group:
            select = keys[releases == i]
            with np.load(previous.ROOT/f"pred-{i:02d}.npz") as d:
                active = abs(d["true"]).max(axis=1) > .015
                entry = dict(release=i)
                for name, mask in (("active", active), ("inactive", ~active)):
                    ids = np.flatnonzero(mask)
                    ids = ids[np.linspace(0,len(ids)-1,min(600,len(ids)),dtype=int)]
                    pred = np.array([actor.adjustment(select[j]) for j in ids])
                    result = {}
                    for tag, delta in (("baseline", d["terms"][ids,:,0]), ("metric",pred)):
                        ref = d["ref"][ids]
                        target = np.clip(ref+d["offset"][ids]+delta,lo[:5],hi[:5])
                        command = np.clip((target-ref)/stride[:5],-.8,.8)
                        result[tag] = float(np.sqrt(np.mean((command-d["issued"][ids])**2)))
                    entry[name] = dict(n=len(ids), **result)
                rows.append(entry)
    rms = {phase:{role:float(np.mean([r[phase][role] for r in rows]))
                  for role in ("metric","baseline")} for phase in ("active","inactive")}
    advance = rms["active"]["metric"] <= .98*rms["active"]["baseline"] and rms["inactive"]["metric"] <= rms["inactive"]["baseline"]+.01
    np.save(MODEL, matrix(keys,targets,releases))
    _write(ROOT/"grade.json", dict(rows=rows,rms=rms,advance=advance,model_sha256=_hash(MODEL)))
    print(rms, advance, flush=True)


def play():
    from unittest.mock import patch
    from .tt483_score import tally
    plan = protocol()
    if not _read(ROOT/"grade.json")["advance"]:
        return
    base.source.motor.worker([3])
    for card in plan["held"]:
        for name, actor in (("residual",base.Player),("metric",Player)):
            f = ROOT/f"held-{card['id']}-{name}.json.gz"
            if f.exists():
                continue
            with patch.object(base.source,"far",base.local.partner), patch.object(base.local.court.actor,"Player",actor):
                r = base.local.court.native(card,plan["shots"][str(card["id"])],name)
            _write(f,dict(plan=_hash(PLAN),card=card,role=name,summary=r["summary"],events=r["record"]["events"],
                          placements=r["record"]["placements"],commands=r["record"]["actions"]))
            print(card["id"],name,r["summary"]["legal"],flush=True)
    _write(ROOT/"transfer.json",tally(ROOT,plan["held"],("residual","metric"),"held"))


if __name__ == "__main__":
    grade()
    play()
