"""How much of late teaching can a single direct memory read recover?"""
from argparse import ArgumentParser
from pathlib import Path
from unittest.mock import patch
import numpy as np
from scipy.spatial import cKDTree

from . import tt618_teaching_window as task, tt616_retained_shots as replay, tt38_joint_mpc as code
from .tt4_transfer_trial import _read, _write, _hash
from .tt19_view_full_game import digest_json

ROOT = Path("artifacts/tt619_late_memory")
PLAN = ROOT/"protocol.json"
BANK = ROOT/"motor.npz"
T = task.T
A = T.A
S = A.S
ROLES = ("nearest","second","third","mean")


class Library:
    def __init__(self,data):
        self.key = data["key"]
        self.ref = data["ref"]
        self.leg = data["leg"]
        self.n = int(data["n"])
        self.tree = cKDTree(self.key[:self.n])

    def read(self,x,q,ref):
        key = code.query(x,q,ref)
        d,i = self.tree.query(key,min(self.n,160))
        measured = np.maximum(0.,np.linalg.norm(self.key[self.n:]-key,axis=1)-.10)
        order = np.r_[i,np.arange(self.n,len(self.key))]
        ids = []
        seen = set()
        for j in order[np.argsort(np.r_[d,measured],kind="stable")]:
            if self.leg[j] in seen:
                continue
            seen.add(self.leg[j])
            ids.append(int(j))
            if len(ids)==3:
                break
        assert len(ids)==3
        return ids,self.ref[ids]


def design():
    ROOT.mkdir(exist_ok=True)
    if PLAN.exists():
        raise FileExistsError(PLAN)
    p = task.check()
    history = task.ROOT/"summary.json"
    assert _read(history)["results"]["late"]["passes"]
    with S.C.speed.fast_court():
        task.mentor.worker([0],"teacher")
        library = task.mentor.TEACHER.priors
        rows = list(library.rows)+list(library.online)
        label = {}
        np.savez_compressed(BANK,key=[x for x,_,_ in rows],ref=[r[:5,:5] for _,r,_ in rows],
                           leg=[label.setdefault(k,len(label)) for _,_,k in rows],n=len(library.rows))
        # Confirm agreement on the common opening packets. No trial or search here.
        with np.load(BANK) as data:
            direct = Library(data)
        overlap = []
        for i,c in enumerate(p["cases"]):
            packet = _read(task.ROOT/f"{i:02}-late.json.gz")["examples"][0]
            x,q,ref = (np.array(packet[k]) for k in ("x","q","ref"))
            ids,seq = direct.read(x,q,ref)
            old = library.priors(x,q,ref,7)
            n = min(len(old),3)
            np.testing.assert_array_equal(seq[:n],[k[0][:5,:5] for k in old[:n]])
            overlap.append(n)
    files = [Path(__file__),Path(replay.__file__),Path(replay.quick.__file__),Path(code.__file__),
             BANK,history,task.PLAN,*sorted(task.ROOT.glob("*-late.json.gz"))]
    out = dict(cases=p["cases"],pins={str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files},
               rows=len(rows),legs=len(label),first_matching_entries=overlap,
               method="Keep only the old joint library's public keys and first five references. At live tick +10 "
                      "retrieve three different earlier hit examples from the sensor/body packet. Track the first, "
                      "second, third, or equal reference average with joint limits. Keep warm pupil elsewhere. "
                      "Short grade all interventions and first reproduce original unassisted receipt. No simulation "
                      "or online selection between candidate outcomes. Selected TT618 historical teaching cases.",
               gate="For a single readout require 4/6 repairs and no loss among six earlier legal shots. "
                    "Only consider learning which entry to use if the union of the three individual entries "
                    "can repair at least four and protect all six. No reliance on a post-hoc union for performance.")
    _write(PLAN,out)
    print(len(rows),len(label),overlap,flush=True)


class Movement:
    def __init__(self,model,state,bank,role):
        self.pupil = replay.Readout(model,state)
        self.bank = bank
        self.role = role
        self.t = 0
        self.ids = None
        self.packet = None

    def __call__(self,unused,x,q,ref,stride,lo,hi,u,prev):
        v = self.pupil(None,x,q,ref,stride,lo,hi,u,prev)
        j = self.t-10
        self.t += 1
        if j==0 and x is not None:
            self.packet = dict(x=x.tolist(),q=q.tolist(),ref=ref.tolist())
            self.ids,seq = self.bank.read(x,q,ref)
            if self.role!="original":
                self.target = seq.mean(0) if self.role=="mean" else seq[ROLES.index(self.role)]
        if self.role!="original" and 0<=j<5 and self.ids is not None:
            v = v.copy()
            v[:5] = np.clip((np.clip(self.target[j],lo[:5],hi[:5])-ref[:5])/stride[:5],-.8,.8)
        return v


def check():
    p = _read(PLAN)
    assert all(_hash(Path(f))==h for f,h in p["pins"].items())
    task.check()
    return p


def run(part):
    p = check()
    S.C.worker([part])
    with np.load(BANK) as data,np.load(T.forecast.MODEL) as teacher:
        bank,model = Library(data),T.forecast.Forecast(teacher)
    for i in range(part,len(p["cases"]),3):
        f = ROOT/f"trial-{i:02}.json.gz"
        if f.exists():
            assert _read(f)["protocol"]==_hash(PLAN)
            continue
        c = p["cases"][i]
        z = _read(Path(c["origin"]))
        target = _read(task.ROOT/f"{i:02}-late.json.gz")
        onset = target["onset"]
        packet = target["examples"][0]
        with patch.object(S.M.C.core,"draw",A.DRAW),S.C.NEAR.local.partner.enabled([]):
            s = A.snapshot(c)
            assert s["cut"]["t"]==onset
            results = {}
            for r in ("original",*ROLES):
                action = Movement(model,z["start"],bank,r)
                v = replay.quick.short_grade(c,s,action)
                assert action.packet=={k:packet[k] for k in ("x","q","ref")}, (i,r)
                old = z["points"][0]
                assert v["commands"][:10]==old["actions"][onset:onset+10]
                if r=="original":
                    n = c["late"]-onset
                    assert v["commands"][:n]==old["actions"][onset:onset+n] and v["legal"]==c["paid"]
                results[r] = dict(v,ids=action.ids)
            _write(f,dict(protocol=_hash(PLAN),i=i,roles=results,prefix_s=s["prefix_s"],cut=s["cut"]))
            print(i,c["id"],[int(v["legal"]) for v in results.values()],flush=True)


if __name__=="__main__":
    ap = ArgumentParser()
    ap.add_argument("mode",choices=["design","0","1","2"])
    arg = ap.parse_args().mode
    design() if arg=="design" else run(int(arg))
