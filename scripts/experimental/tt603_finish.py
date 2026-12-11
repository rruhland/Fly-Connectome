"""Can a pupil finish a physically assisted approach on a different release?"""
from pathlib import Path
from time import process_time
from unittest.mock import patch
import argparse

import numpy as np

from . import tt558_physical_collection as archive, tt571_actuated_course as A
from .tt4_transfer_trial import _read, _write, _hash
from .tt19_view_full_game import digest_json

ROOT = Path("artifacts/tt603_finish")
PLAN = ROOT/"protocol.json"
ROLES = ("drop", "all_paid", "zero_ties")
CUT = 10


def usable(z):
    return z.get("usable", z.get("matched", False)) and z["graded"] is not None


def design():
    ROOT.mkdir(exist_ok=True)
    cases = _read(archive.G.PLAN)["assignments"]
    selected = []
    for paid in (False, True):
        for width in ("compact", "lateral"):
            # Prioritize shorter roll-ins for cost, independently of assistance results.
            subset = [c for c in cases if c["width"] == width and c["paid"] == paid]
            selected.extend(sorted(subset, key=lambda c: (c["far_tick"], c["id"]))[:4])
    assert len({c['id'] for c in selected}) == 16
    held = {c['id'] for c in selected}
    files = [f for k in (553,558,559) for f in sorted(Path("artifacts").glob(f"tt{k}_*/*-half.json.gz"))]
    train = [str(f) for f in files if _read(f)["card"]["id"] not in held]
    paths = [Path(__file__), Path(A.__file__), archive.G.PLAN, *files]
    p = dict(held=selected, train=train, cut=CUT, roles=list(ROLES),
             pins={str(f.relative_to(Path.cwd()) if f.is_absolute() else f):_hash(f) for f in paths},
             goal="At +10 after the public cue, all-paid direct finish must beat dropping assistance "
                  "on current legal count without extra losses on already legal controls. Compare "
                  "erasing tied successful deltas. Development only. No opening or fresh claims.")
    if PLAN.exists() and _read(PLAN) != p:
        raise ValueError("Finish pilot already defined with different inputs")
    if not PLAN.exists():
        _write(PLAN, p)
    print(len(train), "sources, held", [c["id"] for c in selected])


def training(plan):
    rows = []
    for f in plan["train"]:
        z = _read(Path(f))
        if not usable(z) or not z["graded"]["legal"]:
            continue
        if z["card"]["id"] in {c["id"] for c in plan["held"]}:
            raise ValueError("Training overlaps assessment")
        tie = A.receipts.compare(z["original"], z["graded"]) == 0
        for row in z["public_issued"]:
            age = row["t"] - z["cut"]["t"]
            if age < CUT or row["x"][4] >= -.7:
                continue
            v = np.array(row["issued"][:5])-row["base"][:5]
            rows.append((age, row["feature"], v, tie))
    return [np.array(v) for v in zip(*rows, strict=True)]


class Finish:
    """Local linear joint feedback fit separately to each stroke phase."""
    def __init__(self, bank, zero_ties):
        self.age, self.x, delta, tie = bank
        self.y = np.where(tie[:,None], 0., delta) if zero_ties else delta

    def command(self, age, x, q, ref, stride, lo, hi, u, prev):
        if x is None or x[4] >= -.7:
            return u
        key = A.receipts.features(x,q,ref,u,prev)
        # Same clock within a five-tick decision. Discount other blocks and
        # distant states. A ridge penalty keeps very sparse extrapolations small.
        index = (self.age-age)%5 == 0
        diff = self.x[index]-key
        distance = np.mean(diff**2, axis=1) + ((self.age[index]-age)/10.)**2
        weight = np.exp(-distance/.55)
        design = np.column_stack([np.ones(len(diff)), diff])
        reg = np.diag(np.r_[.4, np.full(len(key), 3.)])
        weighted = design.T*weight
        delta = np.linalg.solve(weighted@design + reg, weighted@self.y[index])[0]
        out = u.copy()
        out[:5] = A.receipts.rails.limit_signed(u[:5]+delta, ref[:5], stride[:5],lo[:5],hi[:5])
        return out


class Handoff:
    """Replay only the fixed teaching prefix. All later control is causal."""
    def __init__(self, prefix, finish):
        self.prefix = prefix
        self.finish = finish
        self.t = 0

    def __call__(self, unused, *args):
        i = self.t
        self.t += 1
        if i < len(self.prefix):
            return np.asarray(self.prefix[i])
        if self.finish is None:
            return args[-2]
        return self.finish.command(i, *args)


def evaluate(c, bank, plan):
    z = _read(archive.output(c, "half"))
    if not usable(z):
        raise ValueError(f"Unusable coaching prefix on {c['id']}")
    a = z["cut"]["t"]
    prefix = z["actions"][a:a+CUT]
    if len(prefix) != CUT:
        raise ValueError("Short training prefix")
    k = dict(c, origin=c["source"], point=0, early=a, late=a+1, arrival=c["arrived"])
    # Original TT558 roll-ins use the TT503 phased controller.
    P = A.skill.P.Player
    with (patch.object(A, 'grade_record', lambda f,j: archive.G.point(f)),
          patch.object(A.skill.P, 'Player', lambda _:P('stock'))):
        s = A.snapshot(k)
    if s is None or s['cut']['prefix'] != digest_json(z['actions'][:a]):
        raise ValueError("Teaching prefix unavailable")
    if any(s['cut'][key] != z['cut'][key] for key in ('x','q','ref','u')):
        raise ValueError("Teaching cut mismatch")
    summary = dict(id=c["id"], width=c["width"], original=z["original"], coach=z["graded"],
                   prefix_cpu=s["prefix_s"], cut=a, roles={})
    for role in ROLES:
        model = None if role == "drop" else Finish(bank, role == "zero_ties")
        handoff = Handoff(prefix, model)
        with patch.object(A.skill, "direct", handoff):
            row = A.branch(k, "handoff", None, {"handoff":None}, s)
        if not row["scorable"] or row["actual_suffix"][:CUT] != prefix:
            raise ValueError(f"Unmatched handoff on {c['id']}")
        if A.receipts.prefix_digest(row['events'],a+CUT) != A.receipts.prefix_digest(z['events'],a+CUT):
            raise ValueError("Changed assisted events")
        shared = [v for v in z['public_issued'] if v['t']==a+CUT]
        obs = row['public_suffix'][CUT]
        if shared and any(shared[0][key]!=obs[key] for key in ('x','q','ref')):
            raise ValueError("Different body or vision at handoff")
        if role == "drop":
            check = obs
        elif any(check[key]!=obs[key] for key in ('x','q','ref')):
            raise ValueError("Different held input")
        summary['roles'][role] = dict(row["target"],cpu=row["cpu_s"],
            changed=sum(t["change"]>.025 for t in row["public_suffix"][CUT:]))
        row.update(protocol=_hash(PLAN),role=role,id=c["id"])
        _write(ROOT/f"{c['id']}-{role}.json.gz",row)
    return summary


def run(part):
    p = _read(PLAN)
    if any(_hash(Path(f)) != h for f,h in p["pins"].items()):
        raise ValueError("Source changed")
    bank = training(p)
    A.S.C.worker([2+part])
    for c in p["held"][part::2]:
        with patch.object(A.S.M.C.core, 'draw', A.DRAW), A.S.C.NEAR.local.partner.enabled([]):
            path = ROOT/f"{c['id']}.json"
            if path.exists():
                if _read(path)['protocol'] != _hash(PLAN):
                    raise ValueError("Stale record")
                continue
            start = process_time()
            r = evaluate(c, bank, p)
            r.update(protocol=_hash(PLAN),cpu=process_time()-start)
            _write(path, r)
            print(r["id"],r["original"]["legal"],r["coach"]["legal"],
                  [t["legal"] for t in r["roles"].values()],round(r["cpu"],2),flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage",choices=("design","run"))
    cli.add_argument("--part", type=int, choices=[0,1],default=0)
    args = cli.parse_args()
    design() if args.stage=="design" else run(args.part)
