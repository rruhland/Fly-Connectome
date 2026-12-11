"""Matched training of a direct joint controller with independent body and time components."""
from argparse import ArgumentParser
from itertools import product
from pathlib import Path
from time import process_time
from unittest.mock import patch

import numpy as np

from . import tt609_segment_transfer as prior, tt610_fast_practice as screen
from .tt4_transfer_trial import _read, _write, _hash
from .tt19_view_full_game import digest_json

ROOT = Path("artifacts/tt611_component_credit")
PLAN = ROOT/"protocol.json"
FIT = ROOT/"fit.json"
A = screen.A
P = prior.pupil
# An orthogonal half of the four binary interventions. Each belongs to a complementary pair.
MASKS = tuple("".join(v) for v in product("01",repeat=4) if v.count("1")%2==0)


class Stroke(P.Stroke):
    def __init__(self,memory,mask):
        super().__init__(memory,True)
        self.gates = np.array([int(x) for x in mask],dtype=bool).reshape(2,2)

    def __call__(self, unused,x,q,ref,stride,lo,hi,u,prev):
        clock = self.clock
        mix = super().__call__(unused,x,q,ref,stride,lo,hi,u,prev)
        if clock>=20:
            return u
        proximal,wrist = self.gates[int(clock>=10)]
        out = u.copy()
        if proximal:
            out[:3] = mix[:3]
        if wrist:
            out[3:5] = mix[3:5]
        return out


class Credit:
    """Reward main effects and measured component interactions, with ties favoring less change."""
    def __init__(self):
        self.gains = np.zeros(len(MASKS),dtype=int)
        self.losses = np.zeros(len(MASKS),dtype=int)

    def update(self,rewards):
        y = np.asarray(rewards)
        if y.shape!=(len(MASKS),) or not np.isin(y,[0,1]).all():
            raise ValueError("All matched alternatives must be resolved")
        self.gains += (y>y[0])
        self.losses += (y<y[0])

    def preference(self):
        # Contrast reward when each component is active against its inactive cases.
        scores = self.gains-self.losses
        main = np.array([[1 if bit=="1" else -1 for bit in m] for m in MASKS]).T@scores
        return scores,main

    def choice(self):
        scores,main = self.preference()
        # Majority evidence on individual components breaks ties between equally
        # successful joint combinations. Preserve stock on a tie with stock.
        if scores.max()<=0:
            return MASKS[0]
        return max(MASKS,key=lambda m:(scores[MASKS.index(m)],-self.losses[MASKS.index(m)],
                   sum(s for b,s in zip(m,main) if b=="1"),-m.count("1")))

    def state(self):
        scores,main = self.preference()
        return dict(mask=self.choice(),gains=self.gains.tolist(),losses=self.losses.tolist(),
                    scores=scores.tolist(),component_contrast=main.tolist())


def held(used):
    paths = [*Path("artifacts/tt584_population_motor").glob("exam-fresh-??-stock.json.gz"),
             *Path("artifacts/tt588_earn_once").glob("fresh-??-stock.json.gz")]
    pool = []
    for f in sorted(paths):
        for c in prior.archive.records(f,"tt553"):
            if c["leg"] and not {c["id"],c["parent_id"]}&used:
                pool.append(c)
    selected = []
    for success in (False,True):
        for width in ("compact","lateral"):
            candidates = sorted((c for c in pool if (c["archived"]=="paid")==success and c["width"]==width),
                                key=lambda c:(c["leg"],digest_json([611,c["id"]])))
            block = []
            for c in candidates:
                if not {c["id"],c["parent_id"]}&used:
                    block.append(c)
                    used.update([c["id"],c["parent_id"]])
                if len(block)==4:
                    break
            assert len(block)==4
            selected.extend(block)
    return selected


def design():
    ROOT.mkdir(exist_ok=True)
    cases = prior.check()["cases"]
    rng = np.random.default_rng(611352)
    order = rng.permutation(len(cases))
    practice = [cases[i] for i in order]
    shuffles = [[0,*(1+rng.permutation(len(MASKS)-1)).tolist()] for _ in practice]
    old = P.check()
    used = set(old["sources"]) | {c["id"] for c in old["cases"]}
    used.update(r[key] for r in cases for key in ("id","parent_id"))
    assessment = held(used)
    paths = [Path(__file__),prior.PLAN,Path(screen.__file__),P.MODEL]
    paths.extend(prior.ROOT/f'{c["id"]}-blend.json.gz' for c in practice)
    paths.extend(Path(c["origin"]) for c in assessment)
    p = dict(masks=MASKS,practice=practice,assessment=assessment,shuffles=shuffles,
             pins={str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in paths},
             method="Four feedback components, three proximal and two wrist joints during first and second ten ticks. "
                    "1 mixes TT607 equally with current TT553, 0 keeps TT553. Eight orthogonal configurations, "
                    "including stock and the full mix from existing native trials. Practice using six new interventions "
                    "per arrival. Recompute the before-update choice on every assigned observation. Shuffled control "
                    "preserves stock and permutes nonstock movement labels within each trial.",
             gate="Advance only for >=3 net training gains with <=2 lost of 24 prior successes. "
                  "On 16 disjoint later historical arrivals require at least 3 saves and <=1 loss, plus "
                  "strictly more legal returns than frozen full mix and the matched shuffled control. "
                  "Treat as development, no fresh qualification or deployed online claim.")
    if PLAN.exists() and _read(PLAN)!=_readable(p):
        raise ValueError("Different allocation")
    _write(PLAN,p)


def _readable(p):
    return dict(p,masks=list(p["masks"]))


def check():
    p = _read(PLAN)
    prior.check()
    assert all(_hash(Path(f))==v for f,v in p["pins"].items())
    return p


def memory():
    with np.load(P.MODEL) as data:
        return P.Memory(data["x"],data["y"])


def path(i):
    return ROOT/f"train-{i:02}.json.gz"


def run(part):
    p = check()
    model = memory()
    A.S.C.worker([part])
    for i,c in enumerate(p["practice"]):
        if i%3!=part:
            continue
        f = path(i)
        if f.exists():
            assert _read(f)["protocol"]==_hash(PLAN)
            continue
        stock = prior.baseline(c)
        mix = _read(prior.ROOT/f'{c["id"]}-blend.json.gz')
        assert mix["cut"]==stock["cut"] and mix["target"]["incoming"]==c["arrival"]
        trials = {}
        start = process_time()
        with patch.object(A.S.M.C.core,"draw",A.DRAW),A.S.C.NEAR.local.partner.enabled([]):
            s = A.snapshot(c)
            assert s["cut"]==stock["cut"]
            for m in MASKS:
                if m in (MASKS[0],MASKS[-1]) and i>=3:
                    z = stock if m==MASKS[0] else mix
                    trials[m] = dict(legal=int(z["target"]["legal"]),archive=digest_json(z["actual_suffix"]))
                    continue
                actor = Stroke(model,m)
                y = screen.short_grade(c,s,actor)
                if y["legal"] is None:
                    raise ValueError("Unresolved target")
                if m in (MASKS[0],MASKS[-1]):
                    z = stock if m==MASKS[0] else mix
                    assert y["legal"]==z["target"]["legal"]
                    hit = z["placements"]["delivered"][c["leg"]]["near_contact"]
                    if hit:
                        n = hit["step"]-s["cut"]["t"]
                        assert y["commands"][:n]==z["actual_suffix"][:n]
                trials[m] = y
        _write(f,dict(protocol=_hash(PLAN),id=c["id"],trials=trials,cpu=process_time()-start))
        print(i,c["id"],"".join(str(int(trials[m]["legal"])) for m in MASKS),round(process_time()-start,2),flush=True)


def fit():
    p = check()
    policy,blind = Credit(),Credit()
    rows = []
    for i,c in enumerate(p["practice"]):
        z = _read(path(i))
        assert z["protocol"]==_hash(PLAN) and z["id"]==c["id"]
        y = [int(z["trials"][m]["legal"]) for m in MASKS]
        a,b = policy.choice(),blind.choice()
        policy.update(y)
        blind.update([y[j] for j in p["shuffles"][i]])
        rows.append(dict(id=c["id"],rewards=y,before=a,shuffled_before=b,legal=y[MASKS.index(a)],
                         shuffled_legal=y[MASKS.index(b)],after=policy.state(),shuffled_after=blind.state(),cpu=z["cpu"]))
    m = MASKS.index(policy.choice())
    advance = bool(policy.gains[m]-policy.losses[m]>=3 and policy.losses[m]<=2)
    summary = dict(policy=policy.state(),shuffled=blind.state(),advance=advance,
                   pre_update=sum(r["legal"] for r in rows),shuffled_pre_update=sum(r["shuffled_legal"] for r in rows),
                   cpu=sum(r["cpu"] for r in rows))
    _write(FIT,dict(protocol=_hash(PLAN),rows=rows,**summary))
    print(summary)


if __name__=="__main__":
    ap = ArgumentParser()
    ap.add_argument("stage",choices=("design","run","fit"))
    ap.add_argument("--part",type=int,choices=range(3),default=0)
    args = ap.parse_args()
    if args.stage=="run":
        run(args.part)
    else:
        {"design":design,"fit":fit}[args.stage]()
