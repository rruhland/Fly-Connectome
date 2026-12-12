"""Learn where to wait while an opponent's next shot remains unknown."""
from pathlib import Path
from unittest.mock import patch
import sys
import numpy as np

from . import tt582_downstream_practice as N, tt678_followup_bank as B
from .tt258_matched_receives import arrival
from .tt4_transfer_trial import _read,_write,_hash
from .tt19_view_full_game import digest_json

ROOT = Path("artifacts/tt695_outbound_stance")
PLAN = ROOT/"protocol.json"
A = N.A
ROLES = ("multi","one")


def clocks(h):
    out = next(i for i,v in enumerate(h) if v["x"] and v["x"][4]>.9 and v["x"][1]>-.6)
    back = next(i for i,v in enumerate(h) if i>out and v["x"] and v["x"][4]<-.9)
    cue = next(i for i,v in enumerate(h) if i>=back and B.onset(v["x"]))
    return out,back,cue


def stance(refs):
    # Center of the smallest axis-aligned box containing each group's attained goals.
    middle = (np.max(refs,axis=1)+np.min(refs,axis=1))*.5
    return dict(multi=middle.mean(0).tolist(),one=refs[:,0].mean(0).tolist())


def design():
    ROOT.mkdir(exist_ok=True)
    if PLAN.exists():
        raise FileExistsError(PLAN)
    exclude = set(B.check()["exclude"])
    cases = [c for c in N.check()["cases"] if not exclude.intersection((c["parent_id"],c["id"]))]
    assert len(set(c["parent_id"] for c in cases))==len(cases)==18
    fit = [c for c in cases if c["phase"]=="fit"]
    held = [c for c in cases if c["phase"]=="held"]
    assert len(fit)==len(held)==9
    targets = []
    for c in fit:
        family = []
        for i in range(4):
            h = _read(N.file(c,"stock",i))["public_suffix"]
            out,back,cue = clocks(h)
            assert back+7<cue
            family.append(h[back+7]["ref"][:5])
        targets.append(family)
    files = [Path(__file__),Path(A.__file__),Path(N.__file__),N.PLAN,B.PLAN,
             Path("scripts/experimental/tt553_preference_fit.py"),
             *[N.file(c,"stock",i) for c in cases for i in range(4)]]
    _write(PLAN,dict(fit=[c["index"] for c in fit],held=held,stances=stance(np.array(targets)),
        pins={str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files},
        method="Use TT582 stock strokes outside TT643. Nine training games, each with four genuine "
               "TT478 replies. Record the arm reference seven clocks after observing each reversal. "
               "Learn one waiting posture as the average of each game's coordinate midrange across "
               "its possible replies. Compare using just the first reply per training game. When "
               "the outgoing ball passes y=-0.6, move to this posture at <=0.35 signed rate until "
               "the first measured inbound velocity below -0.9 m/s. Always run TT553 on every "
               "observation, returning full control to it at reversal. On nine other practice games "
               "with four TT478 futures each, require exact outgoing stroke and incoming fingerprint "
               "against the TT582 stock branch. Reissue unmodified draw zero per game for parity. "
               "Use live cameras and native physics, ending after the next legal landing or failure. "
               "Earlier work inspected the TT582 outcomes including aggregate baseline counts.",
        gate="Require gains on at least three separate held games, no paid stock losses and more "
             "legal than one-draw preparation. Otherwise stop this stance before full games. Measure "
             "motor authority at reversal and first TT503 cue. These are historical short trials."))


def check():
    p = _read(PLAN)
    assert all(_hash(Path(k))==v for k,v in p["pins"].items())
    return p


class Wait:
    def __init__(self,player,goal):
        self.player,self.goal = player,np.array(goal)
        self.phase = 0

    def command(self,x,q,ref,stride,lo,hi):
        base = self.player.command(x,q,ref,stride,lo,hi)
        if self.phase==0 and x is not None and x[4]>.9 and x[1]>-.6:
            self.phase = 1
        if self.phase==1 and x is not None and x[4]<-.9:
            self.phase = 2
        if self.phase!=1:
            return base
        return np.r_[np.clip((self.goal-ref[:5])/stride[:5],-.35,.35),base[5]]


def receipt(v,j):
    return arrival(v["events"],v["placements"]["delivered"][j])


def run(part):
    p = check()
    A.S.C.worker([part])
    for c in p["held"][part::4]:
        with patch.object(A.S.M.C.core,"draw",A.DRAW),A.S.C.NEAR.local.partner.enabled([]),patch.object(N,"HORIZON",1):
            s = A.snapshot(c)
            assert s is not None
            print(c["index"],"prefix",s["prefix_s"],flush=True)
            for i,seed in enumerate(c["futures"]):
                base = _read(N.file(c,"stock",i))
                for role in (("stock",*ROLES) if i==0 else ROLES):
                    path = ROOT/f'branch-{c["index"]:02}-{role}-{i}.json.gz'
                    if path.exists():
                        assert _read(path)["protocol"]==_hash(PLAN)
                        continue
                    source = s if role=="stock" else dict(s,pupil=Wait(s["pupil"],p["stances"][role]))
                    v = N.branch(c,"stock",seed,source)
                    N.verify(c,"stock",v,base)
                    assert not v["unresolved"] and receipt(v,c["leg"]+1)==receipt(base,c["leg"]+1)
                    if role=="stock":
                        n = len(v["actual_suffix"])
                        assert v["actual_suffix"]==base["actual_suffix"][:n]
                        assert v["events"]==base["events"][:len(v["events"])]
                    assert v["target"]["next_legal"] is not None
                    _write(path,dict(v,stance=role,protocol=_hash(PLAN),prefix=s["prefix_s"]))
                    print(c["index"],i,role,v["target"]["next_legal"],flush=True)


def report():
    p = check()
    rows,files = [],{}
    cpu,prefix = 0.,0.
    for c in p["held"]:
        for i in range(4):
            base = _read(N.file(c,"stock",i))
            offer = receipt(base,c["leg"]+1)
            row = dict(game=c["index"],offer=offer,base=base["target"]["next_legal"])
            orig = base["public_suffix"]
            clocks0 = clocks(orig)
            for role in (("stock",*ROLES) if i==0 else ROLES):
                path = ROOT/f'branch-{c["index"]:02}-{role}-{i}.json.gz'
                v = _read(path)
                assert v["protocol"]==_hash(PLAN) and receipt(v,c["leg"]+1)==offer
                files[path.name] = _hash(path)
                cpu += v["cpu_s"]
                if role=="stock":
                    prefix += v["prefix"]
                    continue
                view = v["public_suffix"]
                tt = clocks(view)
                diff = [float(np.linalg.norm(np.subtract(view[t]["q"][:5],orig[u]["q"][:5])))
                        for t,u in zip(tt,clocks0,strict=True)]
                assert diff[0]==0.
                row[role] = dict(legal=v["target"]["next_legal"],gap=diff[1:],clock_shift=np.subtract(tt,clocks0).tolist(),
                    prefix=digest_json(v["actual_suffix"][:tt[0]+1]))
            rows.append(row)
    assert len(rows)==36
    stats = {}
    for role in ROLES:
        games = sorted({r["game"] for r in rows if not r["base"] and r[role]["legal"]})
        stats[role] = dict(legal=sum(r[role]["legal"] for r in rows),gain_games=games,
            gains=sum(not r["base"] and r[role]["legal"] for r in rows),
            losses=sum(r["base"] and not r[role]["legal"] for r in rows),
            medians=np.median([r[role]["gap"] for r in rows],0).tolist(),
            by_game=[sum(r[role]["legal"] for r in rows if r["game"]==c["index"]) for c in p["held"]])
    a,b = stats.values()
    info = dict(stats=stats,advance=len(a["gain_games"])>=3 and not a["losses"] and a["legal"]>b["legal"],
        base=sum(r["base"] for r in rows),unique=len({r["offer"] for r in rows}),cpu=cpu,prefix=prefix)
    print(info)
    _write(ROOT/"summary.json",dict(info,files=files,protocol=_hash(PLAN),rows=rows))


if __name__=="__main__":
    if sys.argv[1]=="design":
        design()
    elif sys.argv[1]=="report":
        report()
    else:
        run(int(sys.argv[1]))
