"""Chronological practice from full points with a public, local, direct motor memory."""
from argparse import ArgumentParser
from pathlib import Path
from time import process_time
from unittest.mock import patch

import numpy as np

from . import tt571_consolidation as game, tt587_motor_discovery as motor
from . import tt596_optical_motor_search as source
from .tt4_transfer_trial import _read, _write, _hash
from .tt19_view_full_game import digest_json
from .tt_rally_credit import rally_outcomes

ROOT = Path("artifacts/tt600_local_practice")
PLAN = ROOT / "protocol.json"
ROLES = ("directional", "blind", "tt553")
A = game.A
DRAW = A.DRAW


def choose(cells, cue, role, ticket, calibration):
    """A missing ticket means frozen retrieval. A query never writes memory."""
    distances = [float(np.mean(((np.asarray(cue)-c["center"])/calibration["scale"])**2))
                 for c in cells]
    best = min(distances, default=None)
    i = distances.index(best) if best is not None and best <= calibration["bandwidth"] else len(cells)
    c = cells[i] if i < len(cells) else {}
    def pick(mode, law=None):
        return dict(mode=mode, law=law, cue=cue, cell=i, distance2=best)
    if role == "tt553":
        return pick("stock")
    if c.get("paid") and (ticket is not None or len(c["paid"]) >= 2):
        return pick("recall" if len(c["paid"]) >= 2 else "confirm", c["incumbent"])
    if ticket is None:
        return pick("unsupported")
    if role == "directional":
        if c.get("reverse") is not None:
            return pick("reverse", (-np.asarray(c["reverse"])).tolist())
        if c.get("quality", 0) > 0 and c["attempts"] % 4 == 2:
            law = motor.unit_rows(np.asarray(c["promising"]) + .7*np.asarray(ticket))
            return pick("refine", (.68*law).tolist())
    return pick("explore", ticket)


def update(cells, decision, reward, answered, quality):
    if reward is None or decision["law"] is None:
        return
    i, law, cue = (decision[k] for k in ("cell","law","cue"))
    if i == len(cells):
        cells.append(dict(center=cue, attempts=0, paid=[], misses=0, answered=0))
    c = cells[i]
    c["attempts"] += 1
    c["reverse"] = None
    if reward:
        c.update(incumbent=law, misses=0, answered=c["answered"]+int(answered))
        if cue not in c["paid"]:
            c["paid"].append(cue)
    else:
        if quality > c.get("quality", 0):
            c.update(quality=quality, promising=law)
        if c["paid"]:
            c["misses"] += 1
            if c["misses"] >= (2 if len(c["paid"]) >= 2 else 1):
                c.update(paid=[], misses=0, answered=0)
        elif decision["mode"] in ("explore","refine"):
            c["reverse"] = law


class Actor(game.Policy):
    def __init__(self, cells, role, ticket, calibration):
        super().__init__(None)
        self.clock = A.phase_player()
        self.inputs = cells, role, ticket, calibration
        self.samples = []
        self.law = None

    def command(self,x,q,ref,stride,lo,hi):
        u = self.base.command(x,q,ref,stride,lo,hi)
        start = process_time()
        self.clock.command(x,q,ref,stride,lo,hi)
        prev = q if self.past is None else self.past
        if not self.windows and x is not None and x[4] < -.85 and self.clock.prior.age == 0:
            cue = motor.memory.public_state(dict(x=x,q=q,ref=ref,prev=prev)).tolist()
            cells,role,ticket,calibration = self.inputs
            d = choose(cells, cue, role, ticket, calibration)
            self.windows.append(dict(t=self.tick, **d))
            if d["law"] is not None:
                self.law = motor.Feedback(d["law"])
        if self.windows:
            if self.tick-self.windows[0]["t"] >= 36 or (x is not None and x[4] > .65):
                self.law = None
            if x is not None:
                self.samples.append(dict(t=self.tick, x=x.tolist()))
        v = u if self.law is None else self.law(None,x,q,ref,stride,lo,hi,u,prev)
        self.past = q.copy()
        self.tick += 1
        self.changed += int(max(abs(u-v)) >= .025)
        self.extra_cpu += process_time()-start
        return v


def pins():
    return {str(f):_hash(f) for f in (Path(__file__).resolve().relative_to(Path.cwd()),
            source.PLAN, source.FIT, motor.optical.ROOT/"held-camera.json",
            Path(motor.__file__).resolve().relative_to(Path.cwd()))}


def design():
    if PLAN.exists():
        raise FileExistsError(PLAN)
    rng = np.random.default_rng(60012112)
    cases = {c["id"]:c for c in _read(source.PLAN)["cases"]}
    parents = {}
    for label,key in zip("AB",(12369,14639)):
        c = cases[key]
        p = _read(Path(c["origin"]))["points"][c["point"]]
        parents[label] = dict(card=p["card"], shot=p["shot"], target=list(DRAW(p["card"],0)))
    schedule = []
    # Preserve the physical feed. Only the first requested reply and subsequent lottery change.
    for stage,labels in (("learnA","A"*16),("holdA","A"*4),("learnB","B"*16),
                         ("mixed","AB"*6)):
        for label in labels:
            change = rng.uniform(-1.,1.,4)*[.018,.004,.003,.016]
            target = np.asarray(parents[label]["target"])+change
            schedule.append(dict(stage=stage, family=label, target=target.tolist(),
                                 reply_seed=int(rng.integers(2**30)),
                                 ticket=motor.proposals(rng,2)[0] if stage.startswith("learn") else None))
    schedule.extend([dict(s,stage="againA") for s in schedule if s["stage"]=="holdA"])
    fit = _read(source.FIT)
    optical = _read(motor.optical.ROOT/"held-camera.json")
    calibration = dict(scale=fit["scale"],bandwidth=fit["bandwidth"],
                       center=optical["center"],precision=np.linalg.inv(optical["covariance"]).tolist())
    _write(PLAN,dict(parents=parents, schedule=schedule, calibration=calibration, pins=pins(),
                     gate="Directional law materially changes commands and pays on two distinct cues in the same cell during learnA. Keep every assignment. Only confirmed laws on frozen probes.",
                     scope="Selected first receives only. Full points, no practice from held probes or later balls."))


def sample_exit(events, observations):
    # Ignore the unearned near-side serve that precedes the first public offer.
    if not observations:
        return []
    start = observations[0]["t"]/60
    end = min((e["time"] for e in events if e["time"]>=start and
               (e["kind"]=="point" or (e["kind"]=="legal_return" and e["side"]==1))), default=0)
    return [v for v in observations if v["t"]/60 < end]


def play_one(s, parent, role, cells, calibration):
    def draw(card,leg):
        return tuple(s["target"]) if leg==0 else DRAW(card,leg)
    actor = Actor(cells,role,s["ticket"],calibration)
    card = dict(parent["card"],reply_seed=s["reply_seed"])
    with patch.object(A.S.C.plan,"DRAW",draw), patch.object(A,"DRAW",draw):
        p = game.episode(card,parent["shot"],0,0,actor)
    before = digest_json(cells)
    scores = rally_outcomes(p["events"])
    samples = sample_exit(p["events"],actor.samples)
    flight = A.observed_departure(samples)
    quality = 0.
    if flight is not None:
        error = np.subtract(flight,calibration["center"])
        quality = float(1/(1+np.sqrt(max(0.,error@calibration["precision"]@error))))
    if scores and s["ticket"] is not None and p["windows"] and p["changed"]:
        update(cells,p["windows"][0],scores[0]["reward"],scores[0]["powered"],quality)
    return dict(point=p, score=scores[0] if scores else None, samples=samples, quality=quality,
                before=before, after=cells)


def path(role,i):
    return ROOT/f"{role}-{i:02d}.json.gz"


def gate():
    paid = {}
    for i in range(16):
        r = _read(path("directional",i))
        p = r["point"]
        if r["score"] and r["score"]["legal"] and p["changed"]:
            d = p["windows"][0]
            paid.setdefault(digest_json([d["cell"],d["law"]]),set()).add(digest_json(d["cue"]))
    return max(map(len,paid.values()), default=0) >= 2


def run(role,core,advance):
    plan = _read(PLAN)
    if plan["pins"] != pins() or (advance and not gate()):
        raise ValueError("Protocol mismatch or acquisition gate closed")
    A.S.C.worker([core])
    cells = []
    for i,s in enumerate(plan["schedule"]):
        if i>=16 and not advance:
            break
        dest = path(role,i)
        if dest.exists():
            r = _read(dest)
            if (r["protocol"],r["before"],r["role"],r["index"]) != (_hash(PLAN),digest_json(cells),role,i):
                raise ValueError("Practice lineage mismatch")
            cells = r["after"]
        else:
            r = play_one(s,plan["parents"][s["family"]],role,cells,plan["calibration"])
            _write(dest,dict(role=role,index=i,protocol=_hash(PLAN),**r))
        p = r["point"]
        print(i,s["stage"],role,[(d["t"],d["mode"],d["cell"]) for d in p["windows"]],
              p["changed"],r["score"] and r["score"]["reward"],p["closing_count"],p["reason"],
              round(p["point_cpu_s"],2),flush=True)


if __name__=="__main__":
    ap = ArgumentParser()
    ap.add_argument("mode", choices=("design",*ROLES))
    ap.add_argument("--core",type=int,default=0)
    ap.add_argument("--advance",action="store_true")
    args = ap.parse_args()
    if args.mode=="design":
        design()
    else:
        run(args.mode,args.core,args.advance)
