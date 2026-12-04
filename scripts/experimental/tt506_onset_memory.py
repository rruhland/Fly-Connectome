"""Use attained public response since TT503's most recent opportunity."""
from argparse import ArgumentParser
from functools import lru_cache
from pathlib import Path
from time import process_time

import numpy as np
from scipy.spatial import cKDTree

from . import tt503_factored_servo as stock
from .tt4_transfer_trial import _hash, _read, _write
from .tt19_view_full_game import digest_json

ROOT = Path("artifacts/tt506_onset_memory")
PLAN = ROOT / "protocol.json"
MEMORY = ROOT / "memory.npz"
SEED = 5061204
WIDTHS = ("compact", "lateral")
FOLDS = ((0,4,8), (1,5,9), (2,6,10), (3,7,11))
N, DIM = 12, 32


def seal():
    ROOT.mkdir(parents=True, exist_ok=True)
    if PLAN.exists():
        p = _read(PLAN)
        if any(_hash(Path(f)) != h for f,h in p["pins"].items()):
            raise ValueError("Changed registered driver, benchmark, or demonstration")
        return p
    original = stock.seal()
    scores = _read(stock.ROOT / "results.json")["roles"]
    before, after = (scores[m]["scores"] for m in ("residual","phased"))
    keep = []
    for width in WIDTHS:
        idx = [i for i,c in enumerate(original["assessment"]) if c["exposure"]==width]
        newly = next(i for i in idx if before[i]==0 and after[i]>0)
        common = sorted((i for i in idx if before[i]>0 and after[i]>0), key=lambda i:(after[i],i))
        keep.extend(dict(index=i, kind=kind) for i,kind in
                    ((newly,"new_coverage"),(common[len(common)//2],"middle"),(common[-1],"peak")))
    g = stock.base.source.G
    pool, raw = stock.incumbent.match.measured()
    _,_,seeds,deny,limits,_ = pool.reference.candidate_pool()
    manifests = set(g.manifests(before=1000))
    for folder in ROOT.parent.glob("tt[45][0-9][0-9]_*"):
        if folder == ROOT:
            continue
        for pattern in ("*plan.json","**/protocol.json","*allocation.json","*starts.json",
                        "**/streak-*.json.gz","**/stream-*.json.gz","fresh-??-initial.json.gz"):
            manifests.update(folder.glob(pattern))
    for f in sorted(manifests):
        for r in g.fresh.records(_read(f)):
            i = r.get("id",r.get("release"))
            if isinstance(i,int):
                deny.add(i)
            seeds.update(r[k] for k in ("seed","reply_seed") if isinstance(r.get(k),int))
    def finger(i):
        return digest_json({k:v for k,v in pool.rotate(raw[i]).items() if k!="id"})
    seen = {finger(i) for i in deny if i in raw}
    remaining = sorted(i for i in pool.eligible(raw,deny,limits) if i%16==12)
    rng = np.random.default_rng(SEED)
    rng.shuffle(remaining)
    ids = []
    for i in remaining:
        fp = finger(i)
        if fp not in seen:
            ids.append(i)
            seen.add(fp)
            if len(ids)==64:
                break
    if len(ids)<N+16:
        raise ValueError("Not enough unseen opening and continuation launches")
    def draw():
        while (seed:=int(rng.integers(1,2**30))) in seeds:
            pass
        seeds.add(seed)
        return seed
    cards = [dict(pool.card(i,"full",j,draw()),index=j,opening="random",profile="reach",
                  exposure=WIDTHS[j%2],reply_seed=draw()) for j,i in enumerate(ids[:N])]
    files = [Path(__file__),Path(__file__).with_name("tt506_onset_assessment.py"),
             Path(__file__).with_name("tt506_onset_grade.py"),
             stock.PLAN, stock.WEIGHTS, stock.ROOT/"results.json", stock.ROOT/"decomposition.json",
             stock.base.ROOT/"residual.npz", stock.base.ROOT/"held-10151-residual.json.gz",
             Path(stock.__file__), Path(stock.base.local.partner.__file__),
             *[Path(f) for f in original["demos"]]]
    for j in {r["index"] for r in keep} | {4}:
        files.extend(stock.ROOT/f"streak-{j:02d}-{role}.json.gz" for role in ("residual","phased"))
    p = dict(pins={str(f):_hash(f) for f in files},seed=SEED,assessment=cards,retention=keep,
             shots={str(c["id"]):pool.rotate(raw[c["id"]]) for c in cards},
             continuation_ids=ids[N:], demos=original["demos"], folds=FOLDS,
             method="Exact TT503 learned base and phase cadence. Preserve phase0 and outside-choice "
             "commands bit-for-bit on identical public inputs. At ages1–4 condition local neighbors "
             "on stereo/encoder/reference at the onset and actual attained drift. The same current-state "
             "affine solve emits only a present correction from TT503's unchanged targets. Never "
             "generate or queue future goals. Compare TT487, TT503 and memory on twelve unopened TT478 "
             "starting streams with prospective win-carry. Re-test six specified older TT503 streams "
             "for protection. Audit phase0 and later commands on the same live public arm percepts.")
    _write(PLAN,p)
    return p


class Onset:
    """A remembered public observation and actuator reference, not a target."""

    def __init__(self):
        self.anchor = None

    def output(self, age, x, q, ref):
        if age==0:
            assert x is not None
            self.anchor = np.r_[x,q[:5],ref[:5]]
        elif age<0:
            self.anchor = None
        if age<1 or x is None or self.anchor is None:
            return None
        z = self.anchor
        aq, ar = z[6:11], z[11:16]
        lag0, vel0 = ar-aq, z[3:6]
        move = x[:3]-z[:3]-(age/60.)*vel0
        memory = .38*np.r_[z[:6]/[.16,.15,.09,.85,1.2,1.2], aq/.35, lag0/.22,
                           (q[:5]-aq)/.10, ((ref[:5]-q[:5])-lag0)/.12,
                           move/[.065,.090,.060], (x[3:6]-vel0)/[1.2,1.5,1.8]]
        assert memory.shape==(DIM,)
        return memory


def fit():
    p = seal()
    terms, ready, ages, counts = [],[],[],[]
    for path in p["demos"]:
        record = _read(Path(path))["record"]
        tape = record["public_demonstration"]
        clock, anchor = stock.CheapControls(), Onset()
        actual = []
        for r in tape:
            q, ref, raw = (np.asarray(r[k]) for k in ("q","ref","base_ref"))
            x = None if r["x"] is None else np.asarray(r["x"])
            _, age, _ = clock.observe(x,q,raw)
            a = anchor.output(age,x,q,ref)
            terms.append(np.zeros(DIM) if a is None else a)
            ready.append(a is not None)
            ages.append(age)
            if age==0:
                actual.append(r["t"])
        if actual != [r["tick"] for r in record["searches"]]:
            raise ValueError("Public opportunity does not reproduce actual training schedule")
        counts.append(len(tape))
    with np.load(stock.WEIGHTS) as z:
        if not np.array_equal(ages,z["ages"]):
            raise ValueError("Published TT503 phase was reconstructed differently")
    np.savez_compressed(MEMORY,terms=np.asarray(terms,np.float32),ready=np.asarray(ready),
                        age=np.asarray(ages,np.int8),counts=counts)
    _write(ROOT/"fit.json",dict(plan=_hash(PLAN),memory=_hash(MEMORY),clocks=len(terms),
           onset=int(sum(age==0 for age in ages)),with_actual_drift=int(sum(ready))))


@lru_cache(maxsize=1)
def data():
    info = _read(ROOT/"fit.json")
    if info["plan"]!=_hash(PLAN) or info["memory"]!=_hash(MEMORY):
        raise ValueError("Changed public memory samples")
    _, keys, _ = stock.base.bank()
    with np.load(MEMORY) as z:
        ready, age, terms, counts = (z[k] for k in ("ready","age","terms","counts"))
    with np.load(stock.WEIGHTS) as z:
        targets = z["targets"].astype(float)
    if len(keys)!=len(ready) or len(keys)!=len(targets):
        raise ValueError("Mismatched observation/target banks")
    return keys,targets,ready,age,terms,np.repeat(np.arange(len(counts)),counts)


def heads(keys, targets, ready, ages, terms, valid):
    out = {}
    for age in range(1,5):
        take = valid & ready & (ages==age)
        k = keys[take]
        out[age] = (cKDTree(np.c_[k,terms[take]]),k,targets[take])
    return out


@lru_cache(maxsize=1)
def bank():
    keys,targets,ready,ages,terms,_ = data()
    return heads(keys,targets,ready,ages,terms,np.ones(len(keys),bool))


def prediction(head, key, memory):
    """Select examples with memory, solve exactly the same current-key feedback."""
    tree, keys, targets = head
    d, near = tree.query(np.r_[key,memory], k=60, eps=.05)
    target = targets[near]
    if not np.any(target):
        return np.zeros(5)
    if d[0]<1e-5:
        return target[0]
    offset = keys[near]-key
    w = 1./np.maximum(d,.05)**2
    w /= w.sum()
    centre, mean = w@offset, w@target
    body = offset-centre
    m = body.T@(w[:,None]*body)
    m.flat[::len(m)+1] += .035
    slope = np.linalg.solve(m,body.T@(w[:,None]*(target-mean)))
    return np.clip(mean-centre@slope,target.min(0),target.max(0))


class Player(stock.Player):
    def __init__(self, role):
        super().__init__("phased")
        self.memory = Onset()
        self.context = bank()

    def command(self,x,q,ref,stride,lo,hi):
        began = process_time()
        raw = self.observed.base(x,q)
        key = self.observed.key(x,q,ref,raw)
        target, age, _ = self.prior.observe(x,q,raw)
        condition = self.memory.output(age,x,q,ref)
        if age>=0:
            if condition is None:
                self.tree,self.keys,self.targets = self.heads[age]
                target[:5] += self.adjustment(key)
            else:
                target[:5] += prediction(self.context[age],key,condition)
        out = np.clip((np.clip(target,lo,hi)-ref)/stride,-.8,.8)
        self.calls += 1
        self.cpu += process_time()-began
        return out


if __name__=="__main__":
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("mode",choices=("seal","fit"))
    a=parser.parse_args()
    globals()[a.mode]()
