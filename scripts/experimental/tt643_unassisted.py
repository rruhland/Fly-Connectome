"""Recover public histories from uninterrupted TT553 games and validate the fast training grader."""
from argparse import ArgumentParser
from pathlib import Path
from time import process_time
from unittest.mock import patch
import numpy as np

from . import tt641_experience as E, tt634_preparation as comparison
from .tt4_transfer_trial import _read, _write, _hash
from .tt19_view_full_game import digest_json
from .tt_rally_credit import rally_outcomes

ROOT = Path("artifacts/tt643_unassisted")
PLAN = ROOT/"protocol.json"
A,S = comparison.A,comparison.S
fast = E.T.fast
WINDOW = fast.WARMUP
DELAY = fast.DELAY


def design():
    ROOT.mkdir(exist_ok=True)
    if PLAN.exists():
        raise FileExistsError(PLAN)
    E.check()
    pairs = comparison.check()
    cohorts = dict(practice=sorted(Path("artifacts/tt568_full_streaks").glob("fresh-*-tt553.json.gz")),
                   transfer=sorted(A.ROOT.glob("frozen-fresh-*-tt553.json.gz")))
    files = [Path(__file__),Path(E.__file__),Path(fast.__file__),Path(A.__file__),Path(A.skill.P.__file__),
             E.PLAN,E.ROOT/"summary.json",comparison.PLAN,comparison.ROOT/"summary.json",
             *sorted(comparison.ROOT.glob("trial-*.json.gz"))]
    games = []
    seen = set()
    for role,paths in cohorts.items():
        assert len(paths)==24
        cohort = set()
        for i,path in enumerate(paths):
            files.append(path)
            src = _read(path)
            assert src["complete"] and src["points"][-1]["reason"]=="arm_fault"
            cohort.update(pt["card"]["id"] for pt in src["points"])
            games.append(dict(i=i,role=role,path=str(path),parent=src["points"][0]["card"]["id"],
                              n=sum(len(pt["actions"]) for pt in src["points"])))
        assert not cohort & seen
        seen.update(cohort)
    assert len(pairs["cases"])==59
    _write(PLAN,dict(games=games,pins={str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files},
        method="Reissue all TT553 actions from 24 TT568 practice and 24 disjoint TT571 historical transfer "
               "streaks with the original public camera and current arm controller. Check signed commands and "
               "event streams. Retain 24 encoder and reference samples before the public cue plus ten and "
               "the next 21 controls as retrospective supervision. On the 59 prior TT634 practice comparisons "
               "score the actual commands from all three real direct finishes after stock preparation. No use of "
               "native state by the learner or nominal grader. Later fit only on practice.",
        gate="Require observations for >=95 percent of all 326 offers, balanced accuracy >=85 percent in both "
             "cohorts, and ordering the legal result ahead in >=80 percent of the TT634 within-arrival "
             "disagreements. This licenses only training from known command tapes, never live play certification."))


def check():
    p = _read(PLAN)
    assert all(_hash(Path(k))==v for k,v in p["pins"].items())
    E.check()
    return p


def replay(pt):
    a,(wide,rig,stride,lo,hi) = S.M.WORLD[0]
    a.launch(pt["shot"],card=pt["card"])
    a.partner.reset(seed=pt["card"]["seed"])
    eye = A.roi.observer(rig,a.control_dt,False,wide)
    player = A.skill.P.Player("learned")
    ref = np.array(_read(S.C.NEAR.source.PLAN)["ready"])
    obs = []
    for t,sent in enumerate(pt["actions"]):
        q = a.joints.copy()
        _,x,_,_,_ = eye.step(t,wide,q)
        u = player.command(x,q,ref,stride,lo,hi)
        assert u.tolist()==sent,(t,pt["card"]["id"])
        obs.append(dict(x=x.tolist() if x is not None else None,q=q.tolist(),ref=ref.tolist(),age=player.prior.age))
        _,_,done,cap,_ = a.exchange(u,S.MP.FAR_COMMAND)
        assert not cap and done==(t==len(pt["actions"])-1)
        ref = np.clip(ref+stride*u,lo,hi)
    assert digest_json(a.events)==digest_json(pt["events"])
    return obs


def extract(g,pt,j,obs):
    for k,(d,o) in enumerate(zip(pt["placements"]["delivered"],rally_outcomes(pt["events"]),strict=True)):
        assert o["reward"] is not None
        early = d["far_contact"]["step"]
        late = (d["near_contact"] or pt["terminal"])["step"]
        c = dict(parent=g["parent"],id=pt["card"]["id"],origin=g["path"],point=j,leg=k,early=early,late=late,
                 arrival=A.receipts.arrival(pt["events"],d),paid=bool(o["legal"]),width=pt["card"]["exposure"])
        t0 = next((t for t in range(early,late) if obs[t]["age"]==0 and obs[t]["x"] and obs[t]["x"][4]<-.85),None)
        t = t0+DELAY if t0 is not None else -1
        if t<WINDOW or t>=len(obs) or not obs[t]["x"] or obs[t]["x"][4]>=-.85:
            yield dict(case=c,onset=t0,eligible=False)
            continue
        yield dict(case=c,onset=t0,eligible=True,history=obs[t-WINDOW:t+22],
                   actions=pt["actions"][t:t+21],prefix=digest_json(pt["actions"][:t]))


def grade(grader,row,alt):
    _,(_,_,stride,lo,hi) = S.M.WORLD[0]
    ref = fast.load_state(grader,row["history"],WINDOW)
    commands = [row["actions"]]
    if alt is not None:
        assert alt["cut"]["t"]==row["onset"]
        for v in alt["results"]["stock"].values():
            assert v["observed"][:DELAY+1]==[r["x"] for r in row["history"][WINDOW-DELAY:WINDOW+1]]
            commands.append(v["commands"][DELAY:DELAY+21])
    goals = np.array([fast.nominal.goals(ref,np.array(v),stride,lo,hi) for v in commands])
    loss,ok,_,_,feedback = grader.trial(goals,long=True)
    assert np.isfinite(loss).all()
    return dict(loss=loss.tolist(),ok=ok.tolist(),feedback=feedback[0].tolist())


def path(g):
    return ROOT/f'{g["role"]}-{g["i"]:02}.json.gz'


def run(part):
    p = check()
    pairs = {c["arrival"]:i for i,c in enumerate(_read(comparison.PLAN)["cases"])}
    S.C.worker([part])
    jobs = sorted(p["games"],key=lambda g:-g["n"])
    with E.grade_environment() as grader:
        for g in jobs[part::4]:
            f = path(g)
            if f.exists():
                assert _read(f)["protocol"]==_hash(PLAN)
                continue
            start = process_time()
            src = _read(Path(g["path"]))
            rows = []
            for j,pt in enumerate(src["points"]):
                with patch.object(S.M.C.core,"draw",A.DRAW), S.C.NEAR.local.partner.enabled([]):
                    obs = replay(pt)
                rows.extend(extract(g,pt,j,obs))
            gameplay = process_time()-start
            assert len(rows)==src["returns"]+1
            for row in rows:
                if row["eligible"]:
                    pair = pairs.get(row["case"]["arrival"])
                    alt = _read(comparison.ROOT/f"trial-{pair:02}.json.gz") if pair is not None else None
                    row.update(pair=pair,grade=grade(grader,row,alt))
            _write(f,dict(g=g,protocol=_hash(PLAN),rows=rows,cpu=process_time()-start,replay=gameplay))
            print(g["role"],g["i"],len(rows),round(gameplay,1),flush=True)


if __name__=="__main__":
    ap = ArgumentParser()
    ap.add_argument("mode",choices=["design","0","1","2","3"])
    mode = ap.parse_args().mode
    design() if mode=="design" else run(int(mode))
