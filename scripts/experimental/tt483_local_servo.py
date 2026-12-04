"""Learn local direct-joint feedback from demonstrated camera/body transitions."""
from argparse import ArgumentParser
from functools import lru_cache
from pathlib import Path
from time import process_time
from unittest.mock import patch

import numpy as np
from scipy.spatial import cKDTree

from . import tt476_teacher_capacity as source, tt478_short_footwork as partner
from . import tt480_coaching_course as court
from .tt4_transfer_trial import _read, _write, _hash

ROOT = Path("artifacts/tt483_local_servo")
PLAN = ROOT/"protocol.json"
TRAIN = (1, 8, 9, 2)


class Sensor:
    def __init__(self):
        self.q = None
        self.last = np.zeros(6)
        self.age = 20

    def observe(self, x, q, ref):
        q = np.asarray(q)[:5]
        dq = q-self.q if self.q is not None else np.zeros(5)
        self.q = q.copy()
        if x is not None and np.isfinite(x).all():
            self.last = np.asarray(x)
            self.age = 0
        else:
            self.age += 1
        optic = self.last if self.age < 10 else np.zeros(6)
        return np.r_[optic / [.16, .15, .09, .85, 1.2, 1.2], min(self.age, 10)/2.,
                     q / .35, dq / .04, (np.asarray(ref)[:5]-q) / .22]


def seal():
    ROOT.mkdir(exist_ok=True)
    if PLAN.exists():
        doc = _read(PLAN)
        if any(_hash(Path(f)) != h for f,h in doc["pins"].items()):
            raise ValueError("Changed policy, qualification or demonstration")
        return doc
    p = source.direct.lesson.prior.seal(ROOT/"allocation.json", Path(__file__), 4831204, 3, 483)
    cards = [c for w in ("compact","lateral") for c in [r for r in p["assessment"] if r["exposure"]==w][:6]]
    teacher = _read(source.PLAN)
    pins = [Path(__file__), Path(partner.__file__), ROOT/"allocation.json",
            Path("artifacts/tt478_short_footwork/qualification-results.json"),
            *[source.ROOT/"teacher"/f"{i:03d}.json.gz" for i in TRAIN]]
    doc = dict(pins={str(f):_hash(f) for f in pins}, assessment=cards, sources=[teacher["assessment"][i] for i in (1,9)],
               shots={**p["shots"], **teacher["shots"]}, training_indices=TRAIN,
               method="Twenty-four local instantaneous vision/body examples determine the current command plus "
               "feedback on servo reference displacement. Compare first demonstration and all four carried. "
               "TT478 throughout. Two taught starts and twelve disjoint assigned starts. No clock or path for execution.")
    _write(PLAN,doc)
    return doc


def fit():
    seal()
    keys,refs,actions=[],[],[]
    for n,i in enumerate(TRAIN):
        data=_read(source.ROOT/"teacher"/f"{i:03d}.json.gz")["record"]
        sensor=Sensor()
        for row,issued in zip(data["public_demonstration"],data["actions"],strict=True):
            if row["u"]!=issued:
                raise ValueError("Lesson differs from issued control")
            keys.append(sensor.observe(row["x"],row["q"],row["ref"]))
            refs.append(row["ref"][:5])
            actions.append(issued[:5])
        if n in (0,len(TRAIN)-1):
            tag="early" if n==0 else "carried"
            np.savez_compressed(ROOT/f"{tag}.npz", keys=keys, refs=refs, actions=actions)


@lru_cache(maxsize=2)
def memory(path):
    with np.load(path) as z:
        return cKDTree(z["keys"]),z["refs"],z["actions"]


class Player:
    def __init__(self,path):
        self.tree,self.refs,self.actions=memory(path)
        self.sensor=Sensor()
        self.cpu=0.
        self.calls=0

    def command(self,x,q,ref,stride,lo,hi):
        start=process_time()
        key=self.sensor.observe(x,q,ref)
        dist,index=self.tree.query(key,k=24,eps=.06)
        weights=1./np.maximum(dist,.001)**3
        weights/=weights.sum()
        rate=weights@self.actions[index] + .35*(weights@self.refs[index]-ref[:5])/stride[:5]
        self.cpu+=process_time()-start
        self.calls+=1
        return np.r_[np.clip(rate,-.8,.8),0.]


def play(core):
    plan=seal()
    source.motor.worker([core])
    for tag in ("sources","assessment"):
        for c in plan[tag]:
            for role in ("direct","early","carried"):
                dest=ROOT/f"{tag}-{c['id']}-{role}.json.gz"
                if dest.exists():
                    continue
                shot=plan["shots"][str(c["id"])]
                with patch.object(source,"far",partner):
                    if role=="direct":
                        row=source.run_one((c,shot,"direct"))
                    else:
                        with patch.object(court.actor,"Player",Player):
                            row=court.native(c,shot,ROOT/f"{role}.npz")
                _write(dest,dict(id=c["id"],role=role,scope=tag,plan=_hash(PLAN),
                                 summary=row["summary"],commands=row["record"]["actions"],
                                 events=row["record"]["events"],placements=row["record"]["placements"]))
                print(c["id"],role,row["summary"]["legal"],flush=True)


if __name__=="__main__":
    cli=ArgumentParser(description=__doc__)
    cli.add_argument("mode",choices=("fit","play"))
    cli.add_argument("--core",type=int,default=3)
    args=cli.parse_args()
    fit() if args.mode=="fit" else play(args.core)
