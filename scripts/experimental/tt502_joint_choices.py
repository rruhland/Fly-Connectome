"""Earn a choice between distinct current joint corrections instead of averaging them."""
from argparse import ArgumentParser
from copy import deepcopy
from pathlib import Path
from time import process_time
from unittest.mock import patch

import numpy as np

from . import tt487_teacher_residual as base
from .tt405_physical_batch import Snapshot
from .tt258_matched_receives import arrival
from .tt4_transfer_trial import _hash, _read, _write
from .tt19_view_full_game import digest_json
from .tt_rally_credit import rally_outcomes


ROOT = Path("artifacts/tt502_joint_choices")
PLAN = ROOT / "protocol.json"
COURSE = ROOT / "practice.json"
MODEL = ROOT / "selector.json"
ANCHOR = 10151
MODES = ("original", "major", "other", "mean")
DEPTH = -.90
CAP = 116


def enrolled(tape):
    """One legal and one failed received ball at most per archived direct game."""
    offers = tape["placements"]["delivered"]
    n, pub = len(tape["actions"]), tape["public"]
    proposed = []
    for j, d in enumerate(offers):
        begin = int(d["near_bounce"]["step"])
        end = min(n, int(offers[j+1]["near_bounce"]["step"])) if j+1 < len(offers) else n
        t = next((t for t in range(begin, end) if cue(pub[t]["x"])), None)
        if t is not None:
            proposed.append(dict(index=j+1, tick=t, prior=bool(d["near_landed"]),
                                 arrival=arrival(tape["events"], d)))
    paid = [r for r in proposed if r["prior"]]
    fault = [r for r in proposed if not r["prior"]]
    control = paid[min(len(paid)-1, 1)] if paid else None
    return ([control] if control else []) + fault[:1]


def seal():
    if PLAN.exists():
        p = _read(PLAN)
        if any(_hash(Path(f)) != h for f, h in p["pins"].items()):
            raise ValueError("Changed TT502 code, opponent, or source checkpoint")
        return p
    ROOT.mkdir(parents=True, exist_ok=True)
    init = base.seal()
    a = base.source.direct.lesson.prior.seal(
        ROOT / "allocation.json", Path(__file__), 5021204, 8, 1000
    )
    paths = sorted(Path("artifacts/tt488_shadow_dagger").glob("fresh-point-*-initial-*.json.gz"))
    if len(paths) < 12:
        raise ValueError("Require all published TT488 initial direct points")
    sessions = []
    for f in paths:
        g = _read(f)
        if g["unissued_queries"] or any(v["expert_actuated"] for v in g["public"]):
            raise ValueError("Not a pure original direct-policy tape")
        cases = enrolled(g)
        if cases:
            sessions.append(dict(id=g["card"]["id"], source=str(f), cases=cases))
    held = [c for width in ("compact", "lateral") for c in
            [c for c in a["assessment"] if c["exposure"] == width][:4]]
    if set(r["id"] for r in sessions) & set(c["id"] for c in held):
        raise ValueError("Practice and held points overlap")
    pins = [Path(__file__), base.PLAN, base.ROOT / "residual.npz", ROOT / "allocation.json",
            base.ROOT / f"held-{ANCHOR}-residual.json.gz", Path(base.local.partner.__file__),
            *paths]
    p = dict(pins={str(f): _hash(f) for f in pins}, practice=sessions, held=held,
             shots={str(c["id"]): a["shots"][str(c["id"])] for c in held},
             method="Preserve the trained TT487 current-state affine command. Split nearby feasible "
             "public-state joint outputs into two coherent signed components, then add a centered "
             "component displacement rather than overwriting the field. Pick an empirically earned "
             "component at public receipt time or abstain. Follow its live direction continuously, "
             "not an action sequence. Four physical branches (stock, each mode, their equal live "
             "command midpoint) share each practice plant/optical prefix. All official awards count, "
             "including winners. Held policy never branches, queries a teacher, or restores a checkpoint. "
             "If any component saves two distinct stock failures and the initially chosen selector "
             "supports a net gain without paid loss in whole-release omission, run paired full held games. "
             "Unauthorized/censored shots never earn motor labels.",
             seed=5021204, base_method=init["method"])
    _write(PLAN, p)
    return p


def cue(x):
    return x is not None and x[4] < -.9 and x[1] < DEPTH


def bound(u, ref, stride, lo, hi):
    return np.clip(u, np.maximum(-.8, (lo-ref)/stride), np.minimum(.8, (hi-ref)/stride))


def feature(key):
    # Existing TT487 feature scales. Drop the output target; retain current
    # stereo state and actual body pose, movement and lag only.
    return np.r_[key[:6], .55*key[7:12], .65*key[12:17], .55*key[17:22]]


def split(actor, key, raw, u, ref, stride, lo, hi):
    d, ids = actor.tree.query(key, k=60, eps=.05)
    w = np.maximum(d, .05)**-2
    w /= w.sum()
    f, s, lower, upper = [z[:5] for z in (ref, stride, lo, hi)]
    z = bound((raw[:5]+actor.targets[ids]-f)/s, f, s, lower, upper)
    raw_u = bound((raw[:5]-f)/s, f, s, lower, upper)
    sample = z-raw_u
    center = w @ sample
    spread = sample - center
    values, axes = np.linalg.eigh(spread.T @ (w[:, None]*spread))
    if values[-1] < .024:
        return None
    coord = spread @ axes[:, -1]
    centers = spread[[np.argmin(coord), np.argmax(coord)]].copy()
    mass = np.empty(2)
    for _ in range(4):
        group = np.argmin(np.sum((spread[:, None]-centers[None, :])**2, axis=2), axis=1)
        if min(np.bincount(group, minlength=2)) < 8:
            return None
        for j in range(2):
            use = group == j
            mass[j] = w[use].sum()
            centers[j] = w[use] @ spread[use] / mass[j]
    if min(mass) < .20:
        return None
    means = centers + center
    if not np.any((means[0]*means[1] < -.012) & (np.min(abs(means), axis=0) > .09)):
        return None
    a = bound(u[:5] + .80*centers, f, s, lower, upper)
    if np.linalg.norm(a[0]-a[1]) < .25:
        return None
    order = np.argsort(-mass, kind="stable")
    return a[order]


class Selector:
    def __init__(self, rows):
        self.X = np.array([r["feature"] for r in rows])
        self.Y = np.array([[r["result"][k]["legal"] for k in MODES[:3]] for r in rows], float)

    def choose(self, x):
        if not len(self.X):
            return "original"
        d = np.linalg.norm(self.X-x, axis=1)
        i = np.argsort(d)[:min(7, len(d))]
        if d[i[0]] > 1.8:
            return "original"
        w = np.exp(-.5*(d[i]/max(.65, np.median(d[i])))**2)
        w /= w.sum()
        delta = self.Y[i, 1:] - self.Y[i, :1]
        # A previously earned legal shot is costlier to lose than an unknown
        # alternative is to skip. The original action is always available.
        score = w @ (np.maximum(delta,0.) - 1.75*np.maximum(-delta,0.))
        j = int(np.argmax(score))
        return MODES[j+1] if score[j] >= .12 and np.sum(delta[:, j] > 0) >= 2 else "original"


class Player(base.Player):
    def __init__(self, role, selector=None):
        super().__init__("residual")
        self.role, self.selector = role, selector
        self.waiting, self.style, self.direction = False, None, None
        self.choices, self.altered = [], 0
        self.cue_feature = None

    def offer(self):
        self.waiting, self.style, self.direction = True, None, None

    def done(self):
        self.waiting, self.style, self.direction = False, None, None

    def command(self, x, q, ref, stride, lo, hi):
        start = process_time()
        raw = self.observed.base(x,q).copy()
        key = self.observed.key(x,q,ref,raw)
        target = raw.copy()
        target[:5] += self.adjustment(key)
        u = np.clip((np.clip(target,lo,hi)-ref)/stride,-.8,.8)
        if self.waiting and self.style is None and cue(x):
            self.cue_feature = feature(key)
            self.style = self.role if self.selector is None else self.selector.choose(self.cue_feature)
            self.choices.append(self.style)
        if self.style in MODES[1:] and x is not None and x[4] < -.9:
            options = split(self, key, raw, u, ref, stride, lo, hi)
            if options is not None:
                z = options.mean(0)
                if self.style != "mean":
                    contrast = options - z
                    j = int(self.style == "other") if self.direction is None else int(np.argmax(contrast @ self.direction))
                    z = options[j]
                    direction = contrast[j] / np.linalg.norm(contrast[j])
                    self.direction = direction if self.direction is None else .5*(direction+self.direction)
                self.altered += int(np.max(abs(u[:5]-z)) > .01)
                u[:5] = z
        self.cpu += process_time() - start
        self.calls += 1
        return u


def reconstruct(g, cases):
    a, (cam, rig, stride, lo, hi) = base.source.motor.WORLD[0]
    MP = base.source.MP
    card = g["card"]
    ready = np.asarray(_read(base.source.PLAN)["ready"])
    actor = base.Player("residual")
    a.launch(g["shot"], card=card)
    a.partner.reset(seed=card["seed"])
    eye = MP.Vision(rig, a.control_dt, raw=True)
    eye.eye = MP.LearnedOptics(eye.eye, base.source.G.COURSE.OPTIC)
    ref = ready.copy()
    pending = {r["tick"]:r for r in cases}
    shots = {}
    with patch.object(base.source.motor.C.core,"draw",base.source.motor.draw), base.local.partner.enabled([]):
        for t, src in enumerate(g["public"]):
            q = a.joints.copy()
            x = MP.observed(eye,t,cam.capture() if t%2==0 else None,q)
            if (not np.array_equal(q,src["q"]) or not np.array_equal(ref,src["ref"]) or
                    (x is None) != (src["x"] is None) or
                    (x is not None and not np.array_equal(x,src["x"]))):
                raise ValueError(f"Archived direct prefix changed at {card['id']}/{t}")
            if t in pending:
                st = dict(t=t,x=x.copy(),q=q,ref=ref.copy(),case=pending[t],
                          obs=deepcopy(actor.observed))
                shots[t] = Snapshot(a,eye,rig,st)
            if t == max(pending):
                break
            u = actor.command(x,q,ref,stride,lo,hi)
            if not np.array_equal(u,g["actions"][t]):
                raise ValueError(f"Archived signed control changed at {card['id']}/{t}")
            a.exchange(u,MP.FAR_COMMAND)
            ref = np.clip(ref+u*stride,lo,hi)
    if len(shots)!=len(pending):
        raise ValueError("Not all originally attained cuts were reached")
    return shots


def suffix(snap, mode):
    a, (cam, rig, stride, lo, hi) = base.source.motor.WORLD[0]
    MP = base.source.MP
    eye, s = snap.restore(a,rig)
    p = Player(mode)
    p.observed = deepcopy(s["obs"])
    p.offer()
    ref = s["ref"].copy()
    start = len(a.events)
    ulog = []
    resolved = False
    with patch.object(base.source.motor.C.core,"draw",base.source.motor.draw), base.local.partner.enabled([]):
        for t in range(s["t"],s["t"]+CAP):
            if t == s["t"]:
                x,q = s["x"],s["q"]
            else:
                q = a.joints.copy()
                x = MP.observed(eye,t,cam.capture() if t%2==0 else None,q)
            u = p.command(x,q,ref,stride,lo,hi)
            ulog.append(u.tolist())
            ref = np.clip(ref+u*stride,lo,hi)
            _,_,done,capped,info = a.exchange(u,MP.FAR_COMMAND)
            for e in info["events"]:
                if e["kind"] == "legal_return" and e["side"] == 1:
                    p.done()
            credit = rally_outcomes(a.events)
            r = credit[s["case"]["index"]-1]
            if r["powered"] or done or capped:
                resolved = bool(r["powered"] or done or r["reward"] is not None)
                break
    offers = a.point_placements()["delivered"]
    o = offers[s["case"]["index"]-1]
    if arrival(a.events,o) != s["case"]["arrival"]:
        raise ValueError("Two actions received different physical balls")
    if not resolved and r["legal"]:
        # Legal reward does not depend on whether a subsequent far reply was
        # yet observed at the hardware budget.
        resolved = True
    return dict(legal=r["legal"], powered=r["powered"], winner=r["won_on_return"],
                resolved=resolved, touch=o["near_contact"] is not None, altered=p.altered,
                events=a.events[start:], actions=ulog), p.cue_feature


def practice(core):
    plan = seal()
    base.source.motor.worker([core])
    p = _read(COURSE) if COURSE.exists() else dict(plan=_hash(PLAN), rows=[])
    if p["plan"]!=_hash(PLAN):
        raise ValueError("Different practice course")
    completed = {r["id"] for r in p["rows"]}
    for g in plan["practice"]:
        if g["id"] in completed:
            continue
        tape = _read(Path(g["source"]))
        cuts = reconstruct(tape,g["cases"])
        for c in g["cases"]:
            results = {}
            features = []
            for mode in MODES:
                result,f = suffix(cuts[c["tick"]],mode)
                results[mode] = result
                features.append(f)
            if not all(np.array_equal(features[0],f) for f in features):
                raise ValueError("Different cue for physical alternatives")
            z = results["original"]
            if not z["resolved"] or z["legal"]!=c["prior"] or any(
                    u!=v for u,v in zip(z["actions"],tape["actions"][c["tick"]:])):
                raise ValueError(f"TT487 no-change branch did not reissue at {g['id']}/{c['index']}")
            p["rows"].append(dict(id=g["id"], case=c, feature=features[0].tolist(), result=results))
            print("practice", g["id"], c["index"], [int(results[k]["legal"]) for k in MODES],
                  [results[k]["altered"] for k in MODES], flush=True)
        _write(COURSE,p)


def fit():
    p = seal()
    archive = _read(COURSE)
    if len(archive["rows"]) != sum(len(x["cases"]) for x in p["practice"]):
        raise ValueError("Practice incomplete")
    rows = [r for r in archive["rows"] if all(r["result"][m]["resolved"] for m in MODES)]
    rescue, other_was_bad, midpoint_fault = set(), 0, 0
    loo = []
    for r in rows:
        a,b,c,d = [r["result"][m]["legal"] for m in MODES]
        if not a and (b or c):
            rescue.add(r["id"])
        other_was_bad += a and not (b and c)
        midpoint_fault += b and c and not d
        choose = Selector([z for z in rows if z["id"]!=r["id"]]).choose(r["feature"])
        loo.append(dict(id=r["id"], index=r["case"]["index"], choice=choose,
                        original=a, legal=r["result"][choose]["legal"]))
    gain = sum(r["legal"] and not r["original"] for r in loo)
    loss = sum(r["original"] and not r["legal"] for r in loo)
    advance = len(rescue)>=2 and gain>0 and loss==0
    # Only the small causal cue and three actual official outcomes need be kept at run time.
    model_rows = [{k:r[k] for k in ("id","feature")} |
                  {"result":{m:{"legal":r["result"][m]["legal"]} for m in MODES[:3]}}
                  for r in rows]
    _write(MODEL,dict(course=_hash(COURSE), rows=model_rows, lo_release=loo,
                      rescue_releases=sorted(rescue), paid_with_bad_component=other_was_bad,
                      both_paid_mean_fault=midpoint_fault, gain=gain, lost=loss, advance=advance))
    print("resolved",len(rows),"rescues",sorted(rescue),"LOO",gain,loss,"advance",advance,flush=True)


def full(c, shot, mode, selector=None):
    court = base.source.motor.WORLD[0][0]
    exchange = court.exchange
    live = []
    def player(_):
        p = Player(mode,selector)
        live.append(p)
        return p
    def observed(*a,**k):
        ret = exchange(*a,**k)
        for e in ret[-1]["events"]:
            if e["kind"] == "legal_return":
                (live[0].offer if e["side"]==-1 else live[0].done)()
        return ret
    with (patch.object(court,"exchange",observed),
          patch.object(base.local.court.actor,"Player",player),
          patch.object(base.source,"far",base.local.partner)):
        row = base.local.court.native(c,shot,mode)
    r = row["record"]
    if not np.array_equal(r["public_demonstration"][0]["q"],_read(base.source.PLAN)["ready"]):
        raise ValueError("Native launch has incorrect measured ready state")
    return dict(card=c,role=mode,plan=_hash(PLAN),summary=row["summary"],commands=r["actions"],
                events=r["events"],placements=r["placements"],choices=live[0].choices,
                altered=live[0].altered)


def sentinel(stage):
    p = base.seal()
    c = next(c for c in p["held"] if c["id"] == ANCHOR)
    real = full(c,p["shots"][str(ANCHOR)],"original")
    old = _read(base.ROOT / f"held-{ANCHOR}-residual.json.gz")
    checks = {k:digest_json(real[k])==digest_json(old[k]) for k in ("commands","events","placements")}
    if not all(checks.values()):
        raise ValueError("Known TT487 signed point no longer reproduces")
    _write(ROOT/f"sentinel-{stage}.json",dict(id=ANCHOR, parity=checks, legal=real["summary"]["legal"]))


def play(core):
    from .tt483_score import tally
    plan=seal()
    model = _read(MODEL)
    if model["course"]!=_hash(COURSE) or not model["advance"]:
        return
    base.source.motor.worker([core])
    sentinel("before")
    for c in plan["held"]:
        for mode in ("original","chosen"):
            f = ROOT / f"held-{c['id']}-{mode}.json.gz"
            if not f.exists():
                row = full(c,plan["shots"][str(c["id"])],mode,Selector(model["rows"]) if mode=="chosen" else None)
                _write(f,row)
                print("held",c["id"],mode,row["summary"]["legal"],row["choices"],flush=True)
    sentinel("after")
    _write(ROOT/"results.json",tally(ROOT,plan["held"],("original","chosen"),"held"))


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("mode",choices=("seal","practice","fit","play"))
    p.add_argument("--core",type=int,default=3)
    a=p.parse_args()
    globals()[a.mode]() if a.mode in ("seal","fit") else globals()[a.mode](a.core)
