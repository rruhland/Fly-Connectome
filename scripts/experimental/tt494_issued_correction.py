"""Distill the difference the teacher actually made after joint target and slew limits."""
from functools import lru_cache
from pathlib import Path
from time import process_time
from unittest.mock import patch

import numpy as np
from scipy.spatial import cKDTree

from . import tt487_teacher_residual as base
from . import tt491_motor_filter as earlier
from .tt4_transfer_trial import _hash, _read, _write

ROOT = Path("artifacts/tt494_issued_correction")
PLAN = ROOT/"protocol.json"
TARGETS = ROOT/"issued-delta.npy"


def protocol():
    ROOT.mkdir(exist_ok=True)
    if PLAN.exists():
        p = _read(PLAN)
        if any(_hash(Path(s)) != h for s,h in p["pins"].items()):
            raise ValueError("Changed policy, experiment or evaluation")
        return p
    p = earlier.seal()
    metric = Path("artifacts/tt492_learned_distance")
    if _read(metric/"grade.json")["advance"] or list(earlier.ROOT.glob("held-*.json.gz")):
        raise ValueError("Shared assessment must be unopened")
    sources = [Path(__file__), earlier.PLAN, base.PLAN, base.ROOT/"residual.npz",
               metric/"grade.json", Path(base.local.partner.__file__)]
    sources += [earlier.ROOT/f"pred-{i:02d}.npz" for i in range(12)]
    result = dict(pins={str(s):_hash(s) for s in sources}, held=p["held"], shots=p["shots"],
                  method="Keep the original 27 public input features, tree, 60 neighbors, local affine solution, "
                  "DeepField body controller and signed actuator limits. Change only what the learner predicts. "
                  "Learn delta between actual issued teacher action and action the raw base would issue at EXACTLY "
                  "the same sensor/encoder/reference state. Report whole-release held comparisons against TT487. "
                  "Advance at >=1% lower active RMS or >=3% lower RMS on eight controls ending at paid teacher "
                  "contact, with inactive RMS up by at most .02. If advanced run all 16 unopened compact/lateral "
                  "complete ordinary points against the identical TT478 partner. Save all outcomes. "
                  "Contact is only used to stratify evaluation; it never enters training labels, features or control.")
    _write(PLAN,result)
    return result


def bound(command, ref, stride, lo, hi):
    return np.clip(command, np.maximum(-.8,(lo-ref)/stride), np.minimum(.8,(hi-ref)/stride))


@lru_cache(maxsize=1)
def deployment():
    tree, keys, _ = base.bank()
    return tree, keys, np.load(TARGETS)


class Player(base.Player):
    def __init__(self, role):
        super().__init__("raw")
        self.tree, self.keys, self.targets = deployment()

    def command(self, x, q, ref, stride, lo, hi):
        start = process_time()
        target = self.observed.base(x,q)
        key = self.observed.key(x,q,ref,target)
        command = bound((target-ref)/stride, ref, stride, lo, hi)
        command[:5] += self.adjustment(key)
        out = bound(command,ref,stride,lo,hi)
        self.cpu += process_time()-start
        self.calls += 1
        return out


def grade():
    protocol()
    base.source.motor.worker([3])
    _, _, stride, lo, hi = (v[:5] if isinstance(v,np.ndarray) else v for v in base.source.motor.WORLD[0][1])
    _, keys, _ = base.bank()
    files = []
    for i in range(12):
        with np.load(earlier.ROOT/f"pred-{i:02d}.npz") as data:
            files.append(dict(data))
    deltas = []
    for d in files:
        measured = bound(d["offset"]/stride,d["ref"],stride,lo,hi)
        deltas.append(d["issued"]-measured)
    # Persist targets in original tape order so runtime uses TT487's exact key bank.
    np.save(TARGETS, np.concatenate(deltas).astype(np.float32))
    targets = np.load(TARGETS)
    groups = np.repeat(np.arange(12),[len(d) for d in deltas])
    reports = []
    for group in earlier.FOLDS:
        train = ~np.isin(groups,group)
        actor = base.Player("raw")
        actor.keys = keys[train]
        actor.targets = targets[train]
        actor.tree = cKDTree(actor.keys)
        for i in group:
            release = keys[groups == i]
            d = files[i]
            src = _read(Path(earlier.seal()["demos"][i]))
            dt = src["summary"]["control_dt"]
            vicinity = np.zeros(len(release),dtype=bool)
            for leg in src["record"]["placements"]["delivered"]:
                if leg["near_contact"] and leg["near_landed"]:
                    contact = int(np.floor(leg["near_contact"]["time"]/dt+1e-7))
                    vicinity[max(0,contact-7):contact+1] = True
            active = abs(d["true"]).max(axis=1)>.015
            row = dict(release=i)
            for name,mask in (("active",active),("inactive",~active),("paid_contact",vicinity)):
                indices = np.flatnonzero(mask)
                if not len(indices):
                    row[name] = None
                    continue
                ids = indices[np.linspace(0,len(indices)-1,min(600,len(indices)),dtype=int)]
                ref = d["ref"][ids]
                baseline = bound((d["offset"][ids]+d["terms"][ids,:,0])/stride,ref,stride,lo,hi)
                out = bound(d["offset"][ids]/stride,ref,stride,lo,hi)+np.asarray([actor.adjustment(release[j]) for j in ids])
                changed = bound(out,ref,stride,lo,hi)
                row[name] = {k:float(np.mean((v-d["issued"][ids])**2)**.5) for k,v in (("old",baseline),("new",changed))}
                row[name]["clocks"] = len(ids)
            reports.append(row)
    rms = {phase:{role:float(np.mean([r[phase][role] for r in reports if r[phase]]))
                  for role in ("old","new")} for phase in ("active","inactive","paid_contact")}
    advance = (rms["active"]["new"] <= .99*rms["active"]["old"] or
               rms["paid_contact"]["new"] <= .97*rms["paid_contact"]["old"]) and rms["inactive"]["new"] <= rms["inactive"]["old"]+.02
    _write(ROOT/"grade.json",dict(rows=reports,rms=rms,advance=advance,model_sha256=_hash(TARGETS)))
    print(rms,advance,flush=True)


def play():
    from .tt483_score import tally
    p = protocol()
    if not _read(ROOT/"grade.json")["advance"]:
        return
    base.source.motor.worker([3])
    sentinel("before")
    for card in p["held"]:
        for role, actor in (("residual",base.Player),("issued",Player)):
            path = ROOT/f"held-{card['id']}-{role}.json.gz"
            if path.exists():
                continue
            with patch.object(base.source,"far",base.local.partner),patch.object(base.local.court.actor,"Player",actor):
                tape = base.local.court.native(card,p["shots"][str(card["id"])],role)
            _write(path,dict(plan=_hash(PLAN),card=card,role=role,summary=tape["summary"],events=tape["record"]["events"],
                             placements=tape["record"]["placements"],commands=tape["record"]["actions"]))
            print(card["id"],role,tape["summary"]["legal"],flush=True)
    sentinel("after")
    _write(ROOT/"transfer.json",tally(ROOT,p["held"],("residual","issued"),"held"))


def sentinel(stage):
    from .tt19_view_full_game import digest_json
    plan = base.seal()
    card = next(c for c in plan["held"] if c["id"] == 10151)
    old = _read(base.ROOT/"held-10151-residual.json.gz")
    with patch.object(base.source,"far",base.local.partner),patch.object(base.local.court.actor,"Player",base.Player):
        tape = base.local.court.native(card,plan["shots"]["10151"],"residual")
    parity = {name:digest_json(old[name])==digest_json(tape["record"][key])
              for name,key in (("events","events"),("commands","actions"),("placements","placements"))}
    if not all(parity.values()):
        raise RuntimeError(f"Reference physics/actor failed before accepting comparison: {parity}")
    _write(ROOT/f"sentinel-{stage}.json",dict(parity=parity,legal=tape["summary"]["legal"]))


if __name__ == "__main__":
    import subprocess
    import sys
    if sys.argv[1:] == ["--grade"]:
        grade()
    elif sys.argv[1:] == ["--play"]:
        play()
    elif len(sys.argv) == 1:
        # Grading constructs a native world for its actuator specification. Physical
        # evaluation needs a fresh process so teardown cannot reset its patched setup.
        for mode in ("--grade","--play"):
            subprocess.run([sys.executable,"-m",__spec__.name,mode],check=True)
    else:
        raise SystemExit("Expected --grade, --play or no arguments")
