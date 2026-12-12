"""Schedule TT708's independent fixed-drive games first, then replay each online timeline in order."""
from pathlib import Path
from time import process_time
import sys
import numpy as np

from . import tt709_identical_points as R
from .tt4_transfer_trial import _read,_write,_hash

M,T,A = R.M,R.T,R.A
PLAN = R.ROOT/"schedule.json"


def design():
    R.check()
    f = R.ROOT/"commission.json"
    assert _read(f)["advance"] and _read(f)["protocol"]==_hash(R.PLAN)
    assert not PLAN.exists()
    files = [Path(__file__),R.PLAN,M.PLAN,f]
    _write(PLAN,dict(pins={str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files},
        method="Keep TT708's protocol, completed games and original order for every learning arm. "
        "Distribute remaining drive-only starts among four cores. This arm has no updates and "
        "no dependence between games. Compare the other three arms to those physical points "
        "using TT709. Run the learner itself in native physics from point start on any mismatch. "
        "Commit only the learner's own chronological state. Recompute all decision and credit "
        "logs. Keep every earlier score. Archived timing of shared actions describes their "
        "native donor. Charge reconstruction time separately. Report all roles."))


def check():
    R.check()
    assert all(_hash(Path(k))==h for k,h in _read(PLAN)["pins"].items())
    return T.check()


def stream(i,deck,role,memory,model):
    dest = T.path(role,i)
    if dest.exists():
        z = _read(dest)
        assert z["protocol"]==_hash(T.PLAN) and z["role"]==role and z["start"]==memory.state()
        memory = type(memory)(role,z["end"])
    else:
        z = dict(protocol=_hash(T.PLAN),index=i,role=role,start=memory.state(),points=[],returns=0,complete=False)
    A.S.match.verify_stream(z,deck,i)
    donor = None
    if not z["complete"] and role!="drive":
        source = T.path("drive",i)
        donor = _read(source)
        assert donor["protocol"]==_hash(T.PLAN) and donor["role"]=="drive" and donor["complete"]
        A.S.match.verify_stream(donor,deck,i)
    while not z["complete"]:
        if z.get("censored"):
            raise ValueError("Unresolved timeout")
        j = len(z["points"])
        card,shot = A.S.match.serve(deck,i,j)
        reuse = None
        start = process_time()
        if donor and j<len(donor["points"]):
            reuse = R.rebuild(donor["points"][j],card,shot,j,z["returns"],model,memory)
        elapsed = process_time()-start
        if reuse is None:
            one = T.point(card,shot,j,z["returns"],model,memory)
        else:
            memory,one = reuse
            one["shared_sha256"] = _hash(source)
        one.update(schedule=_hash(PLAN),rebuild_cpu=elapsed)
        z["points"].append(one)
        z.update(end=memory.state())
        if one["reason"]=="timeout":
            z["censored"]=True
            _write(dest,z)
            raise ValueError("Unresolved native timeout")
        z.update(complete=one["reason"]=="arm_fault",returns=one["closing_count"])
        A.S.match.verify_stream(z,deck,i)
        _write(dest,z)
    print(role,i,z["returns"],sum("shared_sha256" in a for a in z["points"]),flush=True)
    return memory


def run(cmd):
    p = check()
    part = int(cmd) if cmd.isdigit() else None
    role = "drive" if part is not None else cmd
    assert role in M.ROLES and (part is not None or role!="drive")
    A.S.C.worker([part if part is not None else M.ROLES.index(role)])
    with np.load(M.BANK) as data:
        model = M.Model(data)
    mem = M.Memory(role)
    for i in range(24) if part is None else range(part,24,4):
        if role=="reset":
            mem = M.Memory(role)
        mem = stream(i,p["deck"],role,mem,model)


def audit():
    deck = check()["deck"]
    costs = {}
    with np.load(M.BANK) as data:
        model = M.Model(data)
    for role in M.ROLES:
        n,shared,native,avoided,checks,verified = 0,0,0.,0.,0.,0
        for i in range(24):
            z = _read(T.path(role,i))
            source = T.path("drive",i)
            donor = _read(source)
            assert z["complete"] and z["protocol"]==_hash(T.PLAN)
            mem = M.Memory(role,z["start"])
            n += len(z["points"])
            count = 0
            for j,v in enumerate(z["points"]):
                checks += v.get("rebuild_cpu",0.)
                if "schedule" in v:
                    assert v["schedule"]==_hash(PLAN)
                if "shared_sha256" in v:
                    assert v["shared_sha256"]==_hash(source)
                    card,shot = A.S.match.serve(deck,i,j)
                    result = R.rebuild(donor["points"][j],card,shot,j,count,model,mem)
                    assert result is not None
                    mem,pred = result
                    assert R.equivalent(pred,v)
                    shared += 1
                    avoided += v["point_cpu_s"]
                    verified += len(v["actions"])
                else:
                    native += v["point_cpu_s"]
                    for record in v["credit"]:
                        mem.update(record["eligibility"],record["legal"])
                count = v["closing_count"]
            assert mem.state()==z["end"]
        costs[role] = dict(points=n,reused=shared,native=native,rebuild=checks,avoided_estimate=avoided,
                           rechecked_controls=verified)
    print(costs)
    _write(R.ROOT/"costs.json",dict(protocol=_hash(PLAN),costs=costs))


if __name__=="__main__":
    cmd = sys.argv[1]
    with M.context():
        if cmd in ("design","audit"):
            globals()[cmd]()
        else:
            run(cmd)
