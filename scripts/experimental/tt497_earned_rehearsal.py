"""Correct recurring teacher-prediction errors while rehearsing physically earned joint responses."""
from argparse import ArgumentParser
from functools import lru_cache
from pathlib import Path
from unittest.mock import patch

import numpy as np

from . import tt487_teacher_residual as base, tt491_motor_filter as excluded
from .tt19_view_full_game import digest_json
from .tt4_transfer_trial import _hash, _read, _write

ROOT = Path("artifacts/tt497_earned_rehearsal")
PLAN = ROOT/"protocol.json"
MODEL = ROOT/"leaves.npz"


def seal():
    ROOT.mkdir(exist_ok=True)
    if PLAN.exists():
        p = _read(PLAN)
        if any(_hash(Path(f)) != h for f,h in p["pins"].items()):
            raise ValueError("Changed input to TT497")
        return p
    allocation = base.source.direct.lesson.prior.seal(ROOT/"allocation.json",Path(__file__),4971204,2,1000)
    held = [c for width in ("compact","lateral") for c in
            [r for r in allocation["assessment"] if r["exposure"] == width][:6]]
    old = Path("artifacts/tt488_shadow_dagger")
    anchors = sorted(old.glob("fresh-point-*-initial-*.json.gz"))
    if len(list(old.glob("fresh-??-initial.json.gz"))) != 12:
        raise ValueError("Need every initial TT488 evaluation stream")
    earlier = excluded.seal()
    pins = [Path(__file__),Path(__file__).with_name("tt497_fit_trees.py"),ROOT/"allocation.json",
            base.PLAN,base.ROOT/"residual.npz",Path(base.local.partner.__file__),
            *anchors,*[excluded.ROOT/f"pred-{i:02d}.npz" for i in range(12)]]
    lesson_ids = {_read(f)["card"]["id"] for f in anchors}
    if lesson_ids.intersection(c["id"] for c in held):
        raise ValueError("Rehearsal overlaps held game")
    p = dict(held=held,shots=allocation["shots"],anchors=list(map(str,anchors)),demos=earlier["demos"],
             pins={str(f):_hash(f) for f in pins}, roles=["residual","errors","rehearsed"],
             method="Learn a bounded additive target change from the errors of TT487 on teacher releases "
             "excluded from its fitted correction. Fit one nonlinear public-feature partition. Then insert actual "
             "public observations leading to incumbent legal rewards as zero-change examples in these same leaves. "
             "The unprotected and protected models share every split. Rehearsal total weight equals the source "
             "fit weight. No native contact time or privileged physical signal enters either fit. All methods play "
             "all twelve registered independent ordinary points against TT478. Preserve signed controls and report "
             "all losses and missing feeds. Initial TT488 assessment becomes rehearsal data only. This is "
             "simulation-based instruction plus credit from the original learner's own prior play.",
             reference="https://arxiv.org/abs/1811.11682")
    _write(PLAN,p)
    return p


def prepare():
    p = seal()
    _, keys, _ = base.bank()
    examples, changes, weights = [], [], []
    offset = 0
    for i in range(12):
        with np.load(excluded.ROOT/f"pred-{i:02d}.npz") as d:
            pred = d["terms"][:,:,0]
            target = d["true"]
            n = len(pred)
            # Sample passive and active states; the true label is not an input to the learner.
            rng = np.random.default_rng(497+i)
            use = (np.maximum(abs(pred).max(axis=1),abs(target).max(axis=1)) > .012) | (rng.random(n)<.12)
            examples.append(np.c_[keys[offset:offset+n][use],pred[use]])
            changes.append((target-pred)[use])
            weights.append(np.ones(sum(use))/sum(use))
            offset += n
    if offset != len(keys):
        raise ValueError("Teacher keys and excluded target clocks differ")
    rehearsed = []
    n_paid = 0
    for filename in p["anchors"]:
        point = _read(Path(filename))
        if point["unissued_queries"] or any(r["expert_actuated"] for r in point["public"]):
            raise ValueError("Anchor contains assisted actions")
        # Use official earned reward times and recent inward public views only.
        # A first legal service and any opposing points never supply rehearsal.
        score_times = [e["time"] for e in point["events"] if e["kind"]=="legal_return" and e["side"]==1][1:]
        if len(score_times) != point["summary"]["legal"]:
            raise ValueError("Reward ledger disagrees")
        n_paid += len(score_times)
        agent = base.Player("residual")
        rows = point["public"]
        prior = 0
        paid = np.zeros(len(rows),dtype=bool)
        for t in score_times:
            stop = min(len(paid),int(np.ceil(t*60)))
            paid[max(prior,stop-88):stop] = True
            prior = stop
        for t,row in enumerate(rows):
            x = None if row["x"] is None else np.asarray(row["x"])
            q,ref = np.array(row["q"]),np.array(row["ref"])
            b = agent.observed.base(x,q)
            key = agent.observed.key(x,q,ref,b)
            if paid[t] and x is not None and x[4]<-.9:
                rehearsed.append(np.r_[key,agent.adjustment(key)])
    if n_paid != 47 or not rehearsed:
        raise ValueError("Unexpected initial policy rehearsal cohort")
    np.savez_compressed(ROOT/"examples.npz",X=np.concatenate(examples).astype(np.float32),
                        Y=np.concatenate(changes).astype(np.float32),W=np.concatenate(weights),
                        A=np.asarray(rehearsed,dtype=np.float32))
    _write(ROOT/"rehearsal.json",dict(earned=n_paid,eligible_inward_clocks=len(rehearsed),
                                      teacher_clocks_used=sum(map(len,examples)),source_games=len(p["anchors"])))


@lru_cache(maxsize=1)
def model():
    with np.load(MODEL) as z:
        return dict(z)


class RehearsalPlayer(base.Player):
    def __init__(self, role):
        super().__init__("residual")
        self.parameters = model()
        self.role = role

    def adjustment(self, key):
        incumbent = super().adjustment(key)
        z = self.parameters
        x = np.r_[key,incumbent]
        nodes = z["roots"].copy()
        for _ in range(int(z["depth"])):
            live = z["left"][nodes]>=0
            if not np.any(live):
                break
            current = nodes[live]
            nodes[live] = np.where(x[z["feature"][current]] <= z["threshold"][current],
                                   z["left"][current],z["right"][current])
        if np.any(z["left"][nodes]>=0):
            raise ValueError("Lookup stopped above a leaf")
        return incumbent + np.clip(z[self.role][nodes].mean(axis=0),-.16,.16)


def reference():
    c = next(v for v in base.seal()["held"] if v["id"]==10151)
    original = _read(base.ROOT/"held-10151-residual.json.gz")
    r = run(c,base.seal()["shots"]["10151"],"residual")["record"]
    if not all(digest_json(original[a])==digest_json(r[b]) for a,b in
               (("commands","actions"),("events","events"),("placements","placements"))):
        raise ValueError("Known 12-return reference failed")
    return int(original["summary"]["legal"])


def run(card,shot,role):
    actor = base.Player if role=="residual" else RehearsalPlayer
    with patch.object(base.source,"far",base.local.partner),patch.object(base.local.court.actor,"Player",actor):
        return base.local.court.native(card,shot,role)


def play():
    from .tt483_score import tally
    p = seal()
    base.source.motor.worker([3])
    before = reference()
    for c in p["held"]:
        for role in p["roles"]:
            f = ROOT/f"held-{c['id']}-{role}.json.gz"
            if f.exists():
                continue
            tape = run(c,p["shots"][str(c["id"])],role)
            _write(f,dict(plan=_hash(PLAN),model=_hash(MODEL),card=c,role=role,summary=tape["summary"],
                          events=tape["record"]["events"],placements=tape["record"]["placements"],commands=tape["record"]["actions"]))
            print(c["id"],role,tape["summary"]["legal"],flush=True)
    after = reference()
    _write(ROOT/"transfer.json",dict(reference_before=before,reference_after=after,
                                     **tally(ROOT,p["held"],p["roles"],"held")))


if __name__=="__main__":
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("mode",choices=("prepare","play"))
    globals()[parser.parse_args().mode]()
